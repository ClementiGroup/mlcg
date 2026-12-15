from typing import Optional

import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...pbc import minimum_image, minimum_image_vectors
from ...utils import ensure_contiguous
from .....utils import sum_per_graph
from .coordinate import add_coordinate_gradient, coordinate, torch_coordinate
from .utils import (
    BLOCK_CONFIGS,
    block_offsets,
    grid,
    load_graph_gradient,
    per_interaction,
    register_pos_backward,
    shifted_force,
)


@triton.jit
def power_law(sigma, q):
    r""":math:`f(q) = (\sigma / q)^6`."""
    x = sigma / q
    x = x * x
    return x * x * x


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def repulsion_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    mapping_batch_ptr,  # *i32/i64, [E], read if PBC
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    sigma_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    eps: tl.constexpr,
    cutoff,
    CUTOFF: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ij} = f(q_{ij}) = (\sigma / q_{ij})^6` on the safe distance
    :math:`q = \sqrt{r^2 + \epsilon}` (:func:`~.coordinate.coordinate`), cut
    at ``cutoff`` with :func:`~.utils.shifted_force` if ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    sigma = tl.load(sigma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        "safe_distance",
        PBC,
        eps,
    )
    energy = power_law(sigma, q)
    if CUTOFF:
        f_c = power_law(sigma, cutoff)
        energy, _ = shifted_force(
            energy, -6 * energy / q, f_c, -6 * f_c / cutoff, q, cutoff
        )
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_repulsion", mutates_args={})
@ensure_contiguous
def flash_repulsion(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    sigma: torch.Tensor,
    num_graphs: int,
    eps: float = 1e-12,
    cutoff: Optional[float] = None,
) -> torch.Tensor:
    r"""Repulsion energy per graph,
    :math:`E_g = \sum_{(i,j) \in g} f(q_{ij})`,
    :math:`f(q) = (\sigma_{ij} / q)^6` on the safe distance
    :math:`q = \sqrt{r^2 + \epsilon}`, with ``sigma`` a per-type table
    ``[T, T]`` or per-pair values ``[E]``. With a ``cutoff`` :math:`r_c`,
    :math:`f(q) - f(r_c) - (q - r_c) f'(r_c)` for :math:`q < r_c` and 0
    beyond. ``cell``, ``pbc`` are those of
    :func:`~mlcg.nn.kernels.pbc.periodic_cells` (empty without a cell): the
    atoms of an interaction are taken at their periodic images nearest to
    its first atom."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(repulsion_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        sigma,
        energy,
        E,
        eps=eps,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
        PBC=cell.numel() > 0,
    )
    return sum_per_graph(energy, mapping_batch, num_graphs)


@flash_repulsion.register_kernel("cpu")
def cpu_flash_repulsion(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    sigma,
    num_graphs,
    eps=1e-12,
    cutoff=None,
):
    r""":func:`flash_repulsion` in torch, :math:`f(r) = (\sigma / r)^6`."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    r = torch_coordinate(
        "distance", pos, index_mapping, mapping_batch, cell, pbc
    )
    energy = (sigma / r) ** 6
    if cutoff is not None:
        f_c = (sigma / cutoff) ** 6
        energy = energy - f_c + (r - cutoff) * 6 * f_c / cutoff
        energy = torch.where(r < cutoff, energy, 0.0)
    return sum_per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(configs=BLOCK_CONFIGS, key=[], reset_to_zero=["grad_pos_ptr"])
@triton.jit
def repulsion_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    sigma_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    eps: tl.constexpr,
    cutoff,
    CUTOFF: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ij}/\partial\mathbf{r}_a = f'(q_{ij})\,\partial
    q_{ij}/\partial\mathbf{r}_a` for :math:`a = i, j`, with
    :math:`f'(q) = -6 f(q)/q`, minus :math:`f'(r_c)` inside the cutoff if
    ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    sigma = tl.load(sigma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        "safe_distance",
        PBC,
        eps,
    )
    f = power_law(sigma, q)
    slope = -6 * f / q
    if CUTOFF:
        f_c = power_law(sigma, cutoff)
        _, slope = shifted_force(f, slope, f_c, -6 * f_c / cutoff, q, cutoff)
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
        "safe_distance",
        PBC,
        eps,
    )


@triton_op("mlcg_kernels::repulsion_pos_bwd", mutates_args={})
@ensure_contiguous
def repulsion_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    sigma: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    eps: float = 1e-12,
    cutoff: Optional[float] = None,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_repulsion` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(repulsion_pos_bwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        sigma,
        grad_y,
        grad_pos,
        E,
        eps=eps,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
        PBC=cell.numel() > 0,
    )
    return grad_pos


register_pos_backward(flash_repulsion, repulsion_pos_bwd, cpu_flash_repulsion)


@triton.jit
def exponential(alpha, r_0, q):
    r""":math:`f(q) = (6/\alpha) \exp(\alpha (1 - q/r_0))`."""
    return 6 / alpha * tl.exp(alpha * (1 - q / r_0))


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def exp_repulsion_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    mapping_batch_ptr,  # *i32/i64, [E], read if PBC
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    alpha_ptr,  # *fp32/fp64, [E]
    r_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    cutoff,
    CUTOFF: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ij} = f(r_{ij}) = (6/\alpha) \exp(\alpha (1 - r_{ij}/r_0))`,
    cut at ``cutoff`` with :func:`~.utils.shifted_force` if ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r_0 = tl.load(r_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        "distance",
        PBC,
    )
    energy = exponential(alpha, r_0, q)
    if CUTOFF:
        f_c = exponential(alpha, r_0, cutoff)
        energy, _ = shifted_force(
            energy, -alpha / r_0 * energy, f_c, -alpha / r_0 * f_c, q, cutoff
        )
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_exp_repulsion", mutates_args={})
@ensure_contiguous
def flash_exp_repulsion(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    alpha: torch.Tensor,
    r_0: torch.Tensor,
    num_graphs: int,
    cutoff: Optional[float] = None,
) -> torch.Tensor:
    r"""Exponential repulsion energy per graph,
    :math:`E_g = \sum_{(i,j) \in g} f(r_{ij})`,
    :math:`f(r) = (6/\alpha_{ij}) \exp(\alpha_{ij} (1 - r/r_{0,ij}))`, with
    ``alpha``, ``r_0`` per-type tables ``[T, T]`` or per-pair values
    ``[E]``. With a ``cutoff`` :math:`r_c`,
    :math:`f(r) - f(r_c) - (r - r_c) f'(r_c)` for :math:`r < r_c` and 0
    beyond. ``cell``, ``pbc`` are those of
    :func:`~mlcg.nn.kernels.pbc.periodic_cells` (empty without a cell): the
    atoms of an interaction are taken at their periodic images nearest to
    its first atom."""
    if alpha.ndim != 1:
        alpha, r_0 = per_interaction(atom_types, index_mapping, alpha, r_0)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(exp_repulsion_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        alpha,
        r_0,
        energy,
        E,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
        PBC=cell.numel() > 0,
    )
    return sum_per_graph(energy, mapping_batch, num_graphs)


@flash_exp_repulsion.register_kernel("cpu")
def cpu_flash_exp_repulsion(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    alpha,
    r_0,
    num_graphs,
    cutoff=None,
):
    r""":func:`flash_exp_repulsion` in torch,
    :math:`f(r) = (6/\alpha) \exp(\alpha (1 - r/r_0))`."""
    if alpha.ndim != 1:
        alpha, r_0 = per_interaction(atom_types, index_mapping, alpha, r_0)
    r = torch_coordinate(
        "distance", pos, index_mapping, mapping_batch, cell, pbc
    )
    energy = 6 / alpha * torch.exp(alpha * (1 - r / r_0))
    if cutoff is not None:
        f_c = 6 / alpha * torch.exp(alpha * (1 - cutoff / r_0))
        energy = energy - f_c + (r - cutoff) * alpha / r_0 * f_c
        energy = torch.where(r < cutoff, energy, 0.0)
    return sum_per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(configs=BLOCK_CONFIGS, key=[], reset_to_zero=["grad_pos_ptr"])
@triton.jit
def exp_repulsion_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    alpha_ptr,  # *fp32/fp64, [E]
    r_0_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    cutoff,
    CUTOFF: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ij}/\partial\mathbf{r}_a = f'(r_{ij})\,\partial
    r_{ij}/\partial\mathbf{r}_a` for :math:`a = i, j`, with
    :math:`f'(r) = -(\alpha/r_0) f(r)`, minus :math:`f'(r_c)` inside the
    cutoff if ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r_0 = tl.load(r_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        "distance",
        PBC,
    )
    f = exponential(alpha, r_0, q)
    slope = -alpha / r_0 * f
    if CUTOFF:
        f_c = exponential(alpha, r_0, cutoff)
        _, slope = shifted_force(f, slope, f_c, -alpha / r_0 * f_c, q, cutoff)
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
        "distance",
        PBC,
    )


@triton_op("mlcg_kernels::exp_repulsion_pos_bwd", mutates_args={})
@ensure_contiguous
def exp_repulsion_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    alpha: torch.Tensor,
    r_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    cutoff: Optional[float] = None,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_exp_repulsion` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if alpha.ndim != 1:
        alpha, r_0 = per_interaction(atom_types, index_mapping, alpha, r_0)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(exp_repulsion_pos_bwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        alpha,
        r_0,
        grad_y,
        grad_pos,
        E,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
        PBC=cell.numel() > 0,
    )
    return grad_pos


register_pos_backward(
    flash_exp_repulsion, exp_repulsion_pos_bwd, cpu_flash_exp_repulsion
)


ROW_CONFIGS = [
    triton.Config({"BLOCK": 16}, num_warps=1),
    triton.Config({"BLOCK": 32}, num_warps=1),
    triton.Config({"BLOCK": 64}, num_warps=2),
    triton.Config({"BLOCK": 128}, num_warps=4),
]


@triton.jit
def fast_cutoff_pair(
    pos_ptr,
    atom_types_ptr,
    exclusion_table_ptr,
    batch_ptr,
    cell_ptr,
    pbc_ptr,
    a_ptr,
    b_ptr,
    i,
    j,
    mask,
    T,
    W,
    cutoff,
    EXP: tl.constexpr,
    PBC: tl.constexpr,
):
    r"""The pairs of bead :math:`i` with its neighbours :math:`j`: which of
    them are not in the exclusion table (row :math:`\min(i, j)` holds the
    excluded :math:`\max(i, j)`), their shifted-force energy and
    :math:`\partial E_{ij} / \partial\mathbf{r}_i`, on the minimum image if
    ``PBC``. The parameters are read at the types of :math:`(\min, \max)`,
    as the pair is listed once."""
    lo = tl.minimum(i, j)
    hi = tl.maximum(i, j)
    keep = mask
    for w in range(W):
        excluded = tl.load(
            exclusion_table_ptr + lo * W + w, mask=mask, other=-1
        )
        keep = keep & (excluded.to(tl.int64) != hi)
    dx = tl.load(pos_ptr + 3 * i) - tl.load(
        pos_ptr + 3 * j, mask=mask, other=0.0
    )
    dy = tl.load(pos_ptr + 3 * i + 1) - tl.load(
        pos_ptr + 3 * j + 1, mask=mask, other=0.0
    )
    dz = tl.load(pos_ptr + 3 * i + 2) - tl.load(
        pos_ptr + 3 * j + 2, mask=mask, other=0.0
    )
    dx, dy, dz = dx.to(tl.float32), dy.to(tl.float32), dz.to(tl.float32)
    if PBC:
        graph = tl.load(batch_ptr + i)
        dx, dy, dz = minimum_image(dx, dy, dz, cell_ptr, pbc_ptr, graph)
    q = tl.sqrt(dx * dx + dy * dy + dz * dz)
    types = tl.load(atom_types_ptr + lo, mask=mask, other=0) * T + tl.load(
        atom_types_ptr + hi, mask=mask, other=0
    )
    a = tl.load(a_ptr + types, mask=mask, other=1.0).to(tl.float32)
    if EXP:
        b = tl.load(b_ptr + types, mask=mask, other=1.0).to(tl.float32)
        f = exponential(a, b, q)
        f_c = exponential(a, b, cutoff)
        energy, slope = shifted_force(
            f, -a / b * f, f_c, -a / b * f_c, q, cutoff
        )
    else:
        f = power_law(a, q)
        f_c = power_law(a, cutoff)
        energy, slope = shifted_force(
            f, -6 * f / q, f_c, -6 * f_c / cutoff, q, cutoff
        )
    slope = slope / q
    return keep, energy, slope * dx, slope * dy, slope * dz


@triton.autotune(configs=ROW_CONFIGS, key=[])
@triton.jit
def fast_cutoff_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    atom_types_ptr,  # *i64, [N]
    row_ptr_ptr,  # *i32, [N + 1]
    col_ptr,  # *i32, [capacity]
    exclusion_table_ptr,  # *i32, [N, W]
    batch_ptr,  # *i64, [N]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    a_ptr,  # *fp32/fp64, [T, T]: sigma, or alpha if EXP
    b_ptr,  # *fp32/fp64, [T, T]: r_0 if EXP, else not read
    energy_ptr,  # *fp32, [N] (written)
    T,
    W,
    cutoff,
    EXP: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_i = \sum_{j > i} E_{ij}` over the row of bead :math:`i` in
    the CSR of a symmetric neighbour list, without the excluded pairs
    (:func:`fast_cutoff_pair`): each pair is counted once."""
    i = tl.program_id(0).to(tl.int64)
    start = tl.load(row_ptr_ptr + i)
    end = tl.load(row_ptr_ptr + i + 1)
    total = tl.zeros([BLOCK], dtype=tl.float32)
    for first in range(start, end, BLOCK):
        offs = first + tl.arange(0, BLOCK)
        mask = offs < end
        j = tl.load(col_ptr + offs, mask=mask, other=0).to(tl.int64)
        keep, energy, _, _, _ = fast_cutoff_pair(
            pos_ptr,
            atom_types_ptr,
            exclusion_table_ptr,
            batch_ptr,
            cell_ptr,
            pbc_ptr,
            a_ptr,
            b_ptr,
            i,
            j,
            mask & (j > i),
            T,
            W,
            cutoff,
            EXP,
            PBC,
        )
        total += tl.where(keep, energy, 0.0)
    tl.store(energy_ptr + i, tl.sum(total))


@triton.autotune(configs=ROW_CONFIGS, key=[])
@triton.jit
def fast_cutoff_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    atom_types_ptr,  # *i64, [N]
    row_ptr_ptr,  # *i32, [N + 1]
    col_ptr,  # *i32, [capacity]
    exclusion_table_ptr,  # *i32, [N, W]
    batch_ptr,  # *i64, [N]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    a_ptr,  # *fp32/fp64, [T, T]: sigma, or alpha if EXP
    b_ptr,  # *fp32/fp64, [T, T]: r_0 if EXP, else not read
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3] (written)
    T,
    W,
    cutoff,
    EXP: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E/\partial\mathbf{r}_i = \sum_j \partial E_{ij}
    /\partial\mathbf{r}_i` over the whole row of bead :math:`i` (the list
    is symmetric), gathered per bead: no atomic adds."""
    i = tl.program_id(0).to(tl.int64)
    start = tl.load(row_ptr_ptr + i)
    end = tl.load(row_ptr_ptr + i + 1)
    gx = tl.zeros([BLOCK], dtype=tl.float32)
    gy = tl.zeros([BLOCK], dtype=tl.float32)
    gz = tl.zeros([BLOCK], dtype=tl.float32)
    for first in range(start, end, BLOCK):
        offs = first + tl.arange(0, BLOCK)
        mask = offs < end
        j = tl.load(col_ptr + offs, mask=mask, other=0).to(tl.int64)
        keep, _, x, y, z = fast_cutoff_pair(
            pos_ptr,
            atom_types_ptr,
            exclusion_table_ptr,
            batch_ptr,
            cell_ptr,
            pbc_ptr,
            a_ptr,
            b_ptr,
            i,
            j,
            mask,
            T,
            W,
            cutoff,
            EXP,
            PBC,
        )
        gx += tl.where(keep, x, 0.0)
        gy += tl.where(keep, y, 0.0)
        gz += tl.where(keep, z, 0.0)
    s = tl.load(grad_y_ptr + tl.load(batch_ptr + i)).to(tl.float32)
    tl.store(grad_pos_ptr + 3 * i, s * tl.sum(gx))
    tl.store(grad_pos_ptr + 3 * i + 1, s * tl.sum(gy))
    tl.store(grad_pos_ptr + 3 * i + 2, s * tl.sum(gz))


@triton_op("mlcg_kernels::flash_fast_cutoff", mutates_args={})
@ensure_contiguous
def flash_fast_cutoff(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    row_ptr: torch.Tensor,
    col: torch.Tensor,
    exclusion_table: torch.Tensor,
    batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    num_graphs: int,
    cutoff: float,
    exp: bool = False,
) -> torch.Tensor:
    r"""Repulsion energy per graph on a shared neighbour list,
    :math:`E_g = \sum_{i < j} f(r_{ij}) - f(r_c) - (r_{ij} - r_c) f'(r_c)`,
    over the pairs of the destination CSR (``row_ptr``, ``col``, int32) of
    a symmetric neighbour list of radius ``cutoff`` :math:`r_c` that are
    not in ``exclusion_table`` (``[N, W]`` int32: row ``i`` holds the
    excluded ``j > i``, padded with -1). :math:`f` is the power law
    :math:`(\sigma_{ij} / r)^6` with ``a`` = ``sigma`` (``b`` not read), or,
    if ``exp``, :math:`(6/\alpha_{ij}) \exp(\alpha_{ij} (1 - r/r_{0,ij}))`
    with ``a`` = ``alpha``, ``b`` = ``r_0``: per-type tables ``[T, T]``.
    ``cell`` and ``pbc`` are those of
    :func:`~mlcg.nn.kernels.pbc.periodic_cells` (minimum image, empty
    without a cell)."""
    num_beads = pos.shape[0]
    energy = torch.empty(num_beads, device=pos.device, dtype=torch.float32)
    wrap_triton(fast_cutoff_fwd_kernel)[(num_beads,)](
        pos,
        atom_types,
        row_ptr,
        col,
        exclusion_table,
        batch,
        cell,
        pbc,
        a,
        b,
        energy,
        a.shape[0],
        exclusion_table.shape[1],
        cutoff,
        EXP=exp,
        PBC=cell.numel() > 0,
    )
    return sum_per_graph(energy, batch, num_graphs)


@triton_op("mlcg_kernels::fast_cutoff_pos_bwd", mutates_args={})
@ensure_contiguous
def fast_cutoff_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    row_ptr: torch.Tensor,
    col: torch.Tensor,
    exclusion_table: torch.Tensor,
    batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    cutoff: float,
    exp: bool = False,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_fast_cutoff` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    num_beads = pos.shape[0]
    grad_pos = torch.empty(num_beads, 3, device=pos.device, dtype=pos.dtype)
    wrap_triton(fast_cutoff_pos_bwd_kernel)[(num_beads,)](
        pos,
        atom_types,
        row_ptr,
        col,
        exclusion_table,
        batch,
        cell,
        pbc,
        a,
        b,
        grad_y,
        grad_pos,
        a.shape[0],
        exclusion_table.shape[1],
        cutoff,
        EXP=exp,
        PBC=cell.numel() > 0,
    )
    return grad_pos


def fast_cutoff_pairs(
    pos, atom_types, row_ptr, col, exclusion_table, batch, cell, pbc
):
    """The pairs ``i < j`` of the CSR of a symmetric neighbour list that
    are not in the exclusion table, as the leading arguments of the
    pair-list CPU kernels: each pair is two points of its own, its
    minimum-image vector and the origin (``pos [2 E, 3]``, with their
    types, ``index_mapping`` and ``mapping_batch``). One host sync: the
    number of edges."""
    num_edges = int(row_ptr[-1])
    i = torch.repeat_interleave(
        torch.arange(len(row_ptr) - 1, device=col.device),
        row_ptr.diff(),
        output_size=num_edges,
    )
    j = col[:num_edges].long()
    keep = (i < j) & (exclusion_table[i] != j[:, None]).all(dim=1)
    i, j = i[keep], j[keep]
    vectors = minimum_image_vectors(pos[i] - pos[j], cell, pbc, batch[i])
    first = torch.arange(len(i), device=col.device)
    return (
        torch.cat([vectors, torch.zeros_like(vectors)]),
        torch.cat([atom_types[i], atom_types[j]]),
        torch.stack([first, first + len(i)]),
        batch[i],
    )


@flash_fast_cutoff.register_kernel("cpu")
def cpu_flash_fast_cutoff(
    pos,
    atom_types,
    row_ptr,
    col,
    exclusion_table,
    batch,
    cell,
    pbc,
    a,
    b,
    num_graphs,
    cutoff,
    exp=False,
):
    """:func:`flash_fast_cutoff` in torch."""
    pairs = fast_cutoff_pairs(
        pos, atom_types, row_ptr, col, exclusion_table, batch, cell, pbc
    )
    # the pairs are already minimum images: no cell for the pair lists
    none = pos.new_empty(0)
    if exp:
        return cpu_flash_exp_repulsion(
            *pairs, none, none, a, b, num_graphs, cutoff=cutoff
        )
    return cpu_flash_repulsion(*pairs, none, none, a, num_graphs, cutoff=cutoff)


register_pos_backward(
    flash_fast_cutoff, fast_cutoff_pos_bwd, cpu_flash_fast_cutoff
)


def flash_fast_cutoff_repulsion(
    pos,
    atom_types,
    row_ptr,
    col,
    exclusion_table,
    batch,
    cell,
    pbc,
    sigma,
    num_graphs,
    cutoff,
) -> torch.Tensor:
    r"""Power-law repulsion energy per graph on a shared neighbour list:
    :func:`flash_fast_cutoff` with :math:`f(r) = (\sigma_{ij} / r)^6`."""
    return flash_fast_cutoff(
        pos,
        atom_types,
        row_ptr,
        col,
        exclusion_table,
        batch,
        cell,
        pbc,
        sigma,
        sigma,
        num_graphs,
        cutoff,
    )


def flash_fast_cutoff_exp_repulsion(
    pos,
    atom_types,
    row_ptr,
    col,
    exclusion_table,
    batch,
    cell,
    pbc,
    alpha,
    r_0,
    num_graphs,
    cutoff,
) -> torch.Tensor:
    r"""Exponential repulsion energy per graph on a shared neighbour list:
    :func:`flash_fast_cutoff` with
    :math:`f(r) = (6/\alpha_{ij}) \exp(\alpha_{ij} (1 - r/r_{0,ij}))`."""
    return flash_fast_cutoff(
        pos,
        atom_types,
        row_ptr,
        col,
        exclusion_table,
        batch,
        cell,
        pbc,
        alpha,
        r_0,
        num_graphs,
        cutoff,
        exp=True,
    )
