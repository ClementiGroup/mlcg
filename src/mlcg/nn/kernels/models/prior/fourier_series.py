r"""Fourier-series priors on one coordinate :math:`q`
(:func:`~.coordinate.coordinate`),
:math:`E = V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m q) + k_{2,m} \cos(m q)`:
the dihedral (:func:`flash_dihedral`, :math:`q = \phi` the torsion) and the
periodic angle (:func:`flash_periodic_angle`, :math:`q = \theta` the raw
angle). Both call :func:`flash_fourier` with their ``coordinate``."""

import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .coordinate import add_coordinate_gradient, coordinate, torch_coordinate
from .utils import (
    BLOCK_CONFIGS,
    block_offsets,
    fourier_coefficients,
    grid,
    load_graph_gradient,
    per_graph,
    per_interaction,
    register_pos_backward,
)


@triton.autotune(configs=BLOCK_CONFIGS, key=["COORDINATE"])
@triton.jit
def fourier_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [4, E] or [3, E]
    mapping_batch_ptr,  # *i32/i64, [E], read if PBC
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    k1_ptr,  # *fp32/fp64, [E, deg]
    k2_ptr,  # *fp32/fp64, [E, deg]
    v_0_ptr,  # *fp32/fp64, [E] or [E, n] (column 0)
    energy_ptr,  # *fp32, [E] (written)
    E,
    v_0_stride,
    deg: tl.constexpr,
    COORDINATE: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E = V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m q)
    + k_{2,m} \cos(m q)`; :math:`V_0` is column 0 of rows ``v_0_stride``
    apart."""
    offs, mask = block_offsets(E, BLOCK)
    v_0 = tl.load(v_0_ptr + offs * v_0_stride, mask=mask, other=0.0)
    v_0 = v_0.to(tl.float32)
    q = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        COORDINATE,
        PBC,
    )
    energy = tl.zeros([BLOCK], dtype=tl.float32)
    for mm in range(deg):
        m = mm + 1
        k1 = tl.load(k1_ptr + offs * deg + mm, mask=mask, other=0.0)
        k2 = tl.load(k2_ptr + offs * deg + mm, mask=mask, other=0.0)
        energy += k1.to(tl.float32) * tl.sin(m * q)
        energy += k2.to(tl.float32) * tl.cos(m * q)
    energy += v_0
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_fourier", mutates_args={})
@ensure_contiguous
def flash_fourier(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v_0: torch.Tensor,
    deg: int,
    num_graphs: int,
    coordinate: str = "torsion",
) -> torch.Tensor:
    r"""Fourier energy per graph,
    :math:`E_g = \sum_{e \in g} V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m q_e)
    + k_{2,m} \cos(m q_e)`, with ``coordinate`` ``"torsion"``
    (:math:`q = \phi_{ijkl}`, ``index_mapping`` ``[4, E]``) or
    ``"raw_angle"`` (:math:`q = \theta_{ijk}`, ``[3, E]``). ``k1``, ``k2``,
    ``v_0`` are per-type tables ``[deg, T, ..., T]``, ``[T, ..., T]``, or
    per-interaction values ``[E, deg]`` and ``v_0`` ``[E]`` or ``[E, n]``
    (its column 0). ``cell``, ``pbc`` are those of
    :func:`~mlcg.nn.kernels.pbc.periodic_cells` (empty without a cell): the
    atoms of an interaction are taken at their periodic images nearest to
    its first atom."""
    if k1.ndim != 2:
        (v_0,) = per_interaction(atom_types, index_mapping, v_0)
    k1, k2 = fourier_coefficients(atom_types, index_mapping, k1, k2, deg)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(fourier_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k1,
        k2,
        v_0,
        energy,
        E,
        v_0.stride(0),
        deg=deg,
        COORDINATE=coordinate,
        PBC=cell.numel() > 0,
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_fourier.register_kernel("cpu")
def cpu_flash_fourier(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    k1,
    k2,
    v_0,
    deg,
    num_graphs,
    coordinate="torsion",
):
    r""":func:`flash_fourier` in torch,
    :math:`E = V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m q)
    + k_{2,m} \cos(m q)`."""
    if k1.ndim != 2:
        (v_0,) = per_interaction(atom_types, index_mapping, v_0)
    k1, k2 = fourier_coefficients(atom_types, index_mapping, k1, k2, deg)
    m = torch.arange(1, k1.shape[1] + 1, dtype=pos.dtype, device=pos.device)
    q = torch_coordinate(
        coordinate, pos, index_mapping, mapping_batch, cell, pbc
    ).view(-1, 1)
    energy = (k1 * torch.sin(m * q) + k2 * torch.cos(m * q)).sum(1)
    energy = energy + v_0.reshape(len(energy), -1)[:, 0]
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(
    configs=BLOCK_CONFIGS, key=["COORDINATE"], reset_to_zero=["grad_pos_ptr"]
)
@triton.jit
def fourier_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [4, E] or [3, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    k1_ptr,  # *fp32/fp64, [E, deg]
    k2_ptr,  # *fp32/fp64, [E, deg]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    deg: tl.constexpr,
    COORDINATE: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E/\partial\mathbf{r}_a = \sum_{m=1}^{deg}
    m\,(k_{1,m}\cos(m q) - k_{2,m}\sin(m q))\,\partial q/\partial
    \mathbf{r}_a` for every atom :math:`a` of the coordinate."""
    offs, mask = block_offsets(E, BLOCK)
    q = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        COORDINATE,
        PBC,
    )
    slope = tl.zeros([BLOCK], dtype=tl.float32)
    for mm in range(deg):
        m = mm + 1
        k1 = tl.load(k1_ptr + offs * deg + mm, mask=mask, other=0.0)
        k2 = tl.load(k2_ptr + offs * deg + mm, mask=mask, other=0.0)
        slope += m * k1.to(tl.float32) * tl.cos(m * q)
        slope -= m * k2.to(tl.float32) * tl.sin(m * q)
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
        COORDINATE,
        PBC,
    )


@triton_op("mlcg_kernels::fourier_pos_bwd", mutates_args={})
@ensure_contiguous
def fourier_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v_0: torch.Tensor,
    grad_y: torch.Tensor,
    deg: int,
    num_graphs: int,
    coordinate: str = "torsion",
) -> torch.Tensor:
    r"""Gradient of :func:`flash_fourier` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    k1, k2 = fourier_coefficients(atom_types, index_mapping, k1, k2, deg)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(fourier_pos_bwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k1,
        k2,
        grad_y,
        grad_pos,
        E,
        deg=deg,
        COORDINATE=coordinate,
        PBC=cell.numel() > 0,
    )
    return grad_pos


register_pos_backward(flash_fourier, fourier_pos_bwd, cpu_flash_fourier)


def flash_dihedral(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    k1,
    k2,
    v_0,
    deg,
    num_graphs,
) -> torch.Tensor:
    r"""Dihedral energy per graph: :func:`flash_fourier` on the torsion
    :math:`\phi_{ijkl}` of ``index_mapping`` ``[4, E]``."""
    return flash_fourier(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k1,
        k2,
        v_0,
        deg,
        num_graphs,
        coordinate="torsion",
    )


def flash_periodic_angle(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    k1,
    k2,
    v_0,
    deg,
    num_graphs,
) -> torch.Tensor:
    r"""Periodic-angle energy per graph: :func:`flash_fourier` on the raw
    angle :math:`\theta_{ijk}` of ``index_mapping`` ``[3, E]``."""
    return flash_fourier(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k1,
        k2,
        v_0,
        deg,
        num_graphs,
        coordinate="raw_angle",
    )
