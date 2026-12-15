import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .coordinate import add_coordinate_gradient, coordinate, torch_coordinate
from .utils import (
    BLOCK_CONFIGS,
    block_offsets,
    grid,
    load_graph_gradient,
    per_graph,
    per_interaction,
    register_pos_backward,
)


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def restricted_quartic_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [3, E]
    mapping_batch_ptr,  # *i32/i64, [E], read if PBC
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    a_ptr,  # *fp32/fp64, [E]
    b_ptr,  # *fp32/fp64, [E]
    c_ptr,  # *fp32/fp64, [E]
    d_ptr,  # *fp32/fp64, [E]
    k_ptr,  # *fp32/fp64, [E]
    v_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ijk} = a\cos^4\theta + b\cos^3\theta + c\cos^2\theta
    + d\cos\theta + k/\sin^2\theta + V_0`, :math:`\theta` the raw angle
    (:func:`~.coordinate.raw_angle`); :math:`\cos\theta` and
    :math:`\sin\theta` are taken of :math:`\theta`, which keeps
    :math:`\sin^2\theta` accurate near 0 and :math:`\pi`."""
    offs, mask = block_offsets(E, BLOCK)
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    k_r = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v_0 = tl.load(v_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    theta = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        "raw_angle",
        PBC,
    )
    cos_t, sin_t = tl.cos(theta), tl.sin(theta)
    energy = (((a * cos_t + b) * cos_t + c) * cos_t + d) * cos_t
    energy += k_r / (sin_t * sin_t) + v_0
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_restricted_quartic", mutates_args={})
@ensure_contiguous
def flash_restricted_quartic(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    k: torch.Tensor,
    v_0: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    r"""Restricted bending energy per graph,
    :math:`E_g = \sum_{(i,j,k) \in g} a\cos^4\theta + b\cos^3\theta
    + c\cos^2\theta + d\cos\theta + k/\sin^2\theta + V_0`, with ``a``,
    ``b``, ``c``, ``d``, ``k``, ``v_0`` per-type tables ``[T, T, T]`` or
    per-angle values ``[E]``. ``cell``, ``pbc`` are those of
    :func:`~mlcg.nn.kernels.pbc.periodic_cells` (empty without a cell): the
    atoms of an interaction are taken at their periodic images nearest to
    its first atom."""
    if a.ndim != 1:
        a, b, c, d, k, v_0 = per_interaction(
            atom_types, index_mapping, a, b, c, d, k, v_0
        )
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(restricted_quartic_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        a,
        b,
        c,
        d,
        k,
        v_0,
        energy,
        E,
        PBC=cell.numel() > 0,
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_restricted_quartic.register_kernel("cpu")
def cpu_flash_restricted_quartic(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    a,
    b,
    c,
    d,
    k,
    v_0,
    num_graphs,
):
    r""":func:`flash_restricted_quartic` in torch,
    :math:`E_{ijk} = a\cos^4\theta + b\cos^3\theta + c\cos^2\theta
    + d\cos\theta + k/\sin^2\theta + V_0`."""
    if a.ndim != 1:
        a, b, c, d, k, v_0 = per_interaction(
            atom_types, index_mapping, a, b, c, d, k, v_0
        )
    theta = torch_coordinate(
        "raw_angle", pos, index_mapping, mapping_batch, cell, pbc
    )
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    energy = (((a * cos_t + b) * cos_t + c) * cos_t + d) * cos_t
    energy = energy + k / sin_t**2 + v_0
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(configs=BLOCK_CONFIGS, key=[], reset_to_zero=["grad_pos_ptr"])
@triton.jit
def restricted_quartic_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [3, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    a_ptr,  # *fp32/fp64, [E]
    b_ptr,  # *fp32/fp64, [E]
    c_ptr,  # *fp32/fp64, [E]
    d_ptr,  # *fp32/fp64, [E]
    k_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ijk}/\partial\mathbf{r}_a = (-\sin\theta\,
    (4a\cos^3\theta + 3b\cos^2\theta + 2c\cos\theta + d)
    - 2k\cos\theta/\sin^3\theta)\,\partial\theta/\partial\mathbf{r}_a` for
    :math:`a = i, j, k`."""
    offs, mask = block_offsets(E, BLOCK)
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    c = tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    k_r = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    theta = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        "raw_angle",
        PBC,
    )
    cos_t, sin_t = tl.cos(theta), tl.sin(theta)
    slope = -sin_t * (((4 * a * cos_t + 3 * b) * cos_t + 2 * c) * cos_t + d)
    slope -= 2 * k_r * cos_t / (sin_t * sin_t * sin_t)
    s = load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask)
    s = s * slope
    add_coordinate_gradient(
        grad_pos_ptr,
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        s,
        "raw_angle",
        PBC,
    )


@triton_op("mlcg_kernels::restricted_quartic_pos_bwd", mutates_args={})
@ensure_contiguous
def restricted_quartic_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    k: torch.Tensor,
    v_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_restricted_quartic` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if a.ndim != 1:
        a, b, c, d, k = per_interaction(
            atom_types, index_mapping, a, b, c, d, k
        )
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(restricted_quartic_pos_bwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        a,
        b,
        c,
        d,
        k,
        grad_y,
        grad_pos,
        E,
        PBC=cell.numel() > 0,
    )
    return grad_pos


register_pos_backward(
    flash_restricted_quartic,
    restricted_quartic_pos_bwd,
    cpu_flash_restricted_quartic,
)
