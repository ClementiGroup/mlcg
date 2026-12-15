r"""Polynomial priors, :math:`E = V_0 + \sum_{n=1}^{N} k_n (q - x_0)^n` on
one coordinate :math:`q` (:func:`~.coordinate.coordinate`): the quartic
bonds (:func:`flash_quartic_bonds`, :math:`q = r`), angles
(:func:`flash_quartic_angles`, :math:`q = \cos\theta`, :math:`x_0 = 0`) and
raw angles (:func:`flash_quartic_angles_raw`, :math:`q = \theta`,
:math:`x_0 = 0`). All call :func:`flash_polynomial` with their
``coordinate``."""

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


@triton.autotune(configs=BLOCK_CONFIGS, key=["COORDINATE", "N_DEGS"])
@triton.jit
def polynomial_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E] or [3, E]
    mapping_batch_ptr,  # *i32/i64, [E], read if PBC
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    ks_ptr,  # *fp32/fp64, [N_DEGS, E]
    x_0_ptr,  # *fp32/fp64, [E]
    v_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    N_DEGS: tl.constexpr,
    COORDINATE: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E = V_0 + \sum_{n=1}^{N} k_n (q - x_0)^n` (Horner)."""
    offs, mask = block_offsets(E, BLOCK)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v_0 = tl.load(v_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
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
    u = q - x_0
    energy = tl.zeros([BLOCK], dtype=tl.float32)
    for d in tl.static_range(N_DEGS):
        n = N_DEGS - d
        k_n = tl.load(ks_ptr + (n - 1) * E + offs, mask=mask, other=0.0)
        energy = (energy + k_n.to(tl.float32)) * u
    energy += v_0
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_polynomial", mutates_args={})
@ensure_contiguous
def flash_polynomial(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    ks: torch.Tensor,
    x_0: torch.Tensor,
    v_0: torch.Tensor,
    num_graphs: int,
    coordinate: str = "distance",
) -> torch.Tensor:
    r"""Polynomial energy per graph,
    :math:`E_g = \sum_{e \in g} V_{0,e} + \sum_{n=1}^{N} k_{n,e}
    (q_e - x_{0,e})^n`, with ``coordinate`` ``"distance"``
    (:math:`q = r_{ij}`), ``"cos_angle"`` (:math:`\cos\theta_{ijk}`) or
    ``"raw_angle"`` (:math:`\theta_{ijk}`). ``ks``, ``x_0``, ``v_0`` are
    per-type tables ``[N, T, ..., T]``, ``[T, ..., T]``, ``[T, ..., T]``
    or per-interaction values ``[N, E]``, ``[E]``, ``[E]``. ``cell``,
    ``pbc`` are those of :func:`~mlcg.nn.kernels.pbc.periodic_cells`
    (empty without a cell): the atoms of an interaction are taken at
    their periodic images nearest to its first atom."""
    if v_0.ndim != 1:
        ks, x_0, v_0 = per_interaction(atom_types, index_mapping, ks, x_0, v_0)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(polynomial_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        ks,
        x_0,
        v_0,
        energy,
        E,
        N_DEGS=ks.shape[0],
        COORDINATE=coordinate,
        PBC=cell.numel() > 0,
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_polynomial.register_kernel("cpu")
def cpu_flash_polynomial(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    ks,
    x_0,
    v_0,
    num_graphs,
    coordinate="distance",
):
    r""":func:`flash_polynomial` in torch,
    :math:`E = V_0 + \sum_{n=1}^{N} k_n (q - x_0)^n`."""
    if v_0.ndim != 1:
        ks, x_0, v_0 = per_interaction(atom_types, index_mapping, ks, x_0, v_0)
    q = torch_coordinate(
        coordinate, pos, index_mapping, mapping_batch, cell, pbc
    )
    u = q - x_0
    energy = torch.zeros_like(u)
    for k_n in ks.flip(0):
        energy = (energy + k_n) * u
    energy = energy + v_0
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(
    configs=BLOCK_CONFIGS,
    key=["COORDINATE", "N_DEGS"],
    reset_to_zero=["grad_pos_ptr"],
)
@triton.jit
def polynomial_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E] or [3, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    ks_ptr,  # *fp32/fp64, [N_DEGS, E]
    x_0_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    N_DEGS: tl.constexpr,
    COORDINATE: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E/\partial\mathbf{r}_a = \sum_{n=1}^{N} n k_n
    (q - x_0)^{n-1}\,\partial q/\partial\mathbf{r}_a` for every atom
    :math:`a` of the coordinate."""
    offs, mask = block_offsets(E, BLOCK)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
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
    u = q - x_0
    slope = tl.zeros([BLOCK], dtype=tl.float32)
    for d in tl.static_range(N_DEGS):
        n = N_DEGS - d
        k_n = tl.load(ks_ptr + (n - 1) * E + offs, mask=mask, other=0.0)
        slope = slope * u + n * k_n.to(tl.float32)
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


@triton_op("mlcg_kernels::polynomial_pos_bwd", mutates_args={})
@ensure_contiguous
def polynomial_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    ks: torch.Tensor,
    x_0: torch.Tensor,
    v_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    coordinate: str = "distance",
) -> torch.Tensor:
    r"""Gradient of :func:`flash_polynomial` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if v_0.ndim != 1:
        ks, x_0 = per_interaction(atom_types, index_mapping, ks, x_0)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(polynomial_pos_bwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        ks,
        x_0,
        grad_y,
        grad_pos,
        E,
        N_DEGS=ks.shape[0],
        COORDINATE=coordinate,
        PBC=cell.numel() > 0,
    )
    return grad_pos


register_pos_backward(
    flash_polynomial, polynomial_pos_bwd, cpu_flash_polynomial
)


def flash_quartic_bonds(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    ks,
    x_0,
    v_0,
    num_graphs,
) -> torch.Tensor:
    r"""Quartic bond energy per graph: :func:`flash_polynomial` on the
    distance :math:`r_{ij}` of ``index_mapping`` ``[2, E]``."""
    return flash_polynomial(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        ks,
        x_0,
        v_0,
        num_graphs,
        coordinate="distance",
    )


def flash_quartic_angles(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    ks,
    v_0,
    num_graphs,
) -> torch.Tensor:
    r"""Quartic angle energy per graph: :func:`flash_polynomial` on
    :math:`\cos\theta_{ijk}` of ``index_mapping`` ``[3, E]``, with
    :math:`x_0 = 0`."""
    return flash_polynomial(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        ks,
        torch.zeros_like(v_0),
        v_0,
        num_graphs,
        coordinate="cos_angle",
    )


def flash_quartic_angles_raw(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    ks,
    v_0,
    num_graphs,
) -> torch.Tensor:
    r"""Quartic raw-angle energy per graph: :func:`flash_polynomial` on
    :math:`\theta_{ijk}` of ``index_mapping`` ``[3, E]``, with
    :math:`x_0 = 0`."""
    return flash_polynomial(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        ks,
        torch.zeros_like(v_0),
        v_0,
        num_graphs,
        coordinate="raw_angle",
    )
