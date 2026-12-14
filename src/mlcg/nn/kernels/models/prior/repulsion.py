from typing import Optional

import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_distances
from .....utils import sum_per_graph
from .coordinate import add_coordinate_gradient, coordinate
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
    sigma_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    eps: tl.constexpr,
    cutoff,
    CUTOFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ij} = f(q_{ij}) = (\sigma / q_{ij})^6` on the safe distance
    :math:`q = \sqrt{r^2 + \epsilon}` (:func:`~.coordinate.coordinate`), cut
    at ``cutoff`` with :func:`~.utils.shifted_force` if ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    sigma = tl.load(sigma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(
        pos_ptr, index_mapping_ptr, offs, mask, E, "safe_distance", eps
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
    beyond."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(repulsion_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        sigma,
        energy,
        E,
        eps=eps,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
    )
    return sum_per_graph(energy, mapping_batch, num_graphs)


@flash_repulsion.register_kernel("cpu")
def cpu_flash_repulsion(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    sigma,
    num_graphs,
    eps=1e-12,
    cutoff=None,
):
    r""":func:`flash_repulsion` in torch, :math:`f(r) = (\sigma / r)^6`."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    r = compute_distances(pos, index_mapping)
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
    sigma_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    eps: tl.constexpr,
    cutoff,
    CUTOFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ij}/\partial\mathbf{r}_a = f'(q_{ij})\,\partial
    q_{ij}/\partial\mathbf{r}_a` for :math:`a = i, j`, with
    :math:`f'(q) = -6 f(q)/q`, minus :math:`f'(r_c)` inside the cutoff if
    ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    sigma = tl.load(sigma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(
        pos_ptr, index_mapping_ptr, offs, mask, E, "safe_distance", eps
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
        offs,
        mask,
        E,
        s,
        "safe_distance",
        eps,
    )


@triton_op("mlcg_kernels::repulsion_pos_bwd", mutates_args={})
@ensure_contiguous
def repulsion_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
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
        sigma,
        grad_y,
        grad_pos,
        E,
        eps=eps,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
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
    alpha_ptr,  # *fp32/fp64, [E]
    r_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    cutoff,
    CUTOFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ij} = f(r_{ij}) = (6/\alpha) \exp(\alpha (1 - r_{ij}/r_0))`,
    cut at ``cutoff`` with :func:`~.utils.shifted_force` if ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r_0 = tl.load(r_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(pos_ptr, index_mapping_ptr, offs, mask, E, "distance")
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
    beyond."""
    if alpha.ndim != 1:
        alpha, r_0 = per_interaction(atom_types, index_mapping, alpha, r_0)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(exp_repulsion_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        alpha,
        r_0,
        energy,
        E,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
    )
    return sum_per_graph(energy, mapping_batch, num_graphs)


@flash_exp_repulsion.register_kernel("cpu")
def cpu_flash_exp_repulsion(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    alpha,
    r_0,
    num_graphs,
    cutoff=None,
):
    r""":func:`flash_exp_repulsion` in torch,
    :math:`f(r) = (6/\alpha) \exp(\alpha (1 - r/r_0))`."""
    if alpha.ndim != 1:
        alpha, r_0 = per_interaction(atom_types, index_mapping, alpha, r_0)
    r = compute_distances(pos, index_mapping)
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
    alpha_ptr,  # *fp32/fp64, [E]
    r_0_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    cutoff,
    CUTOFF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ij}/\partial\mathbf{r}_a = f'(r_{ij})\,\partial
    r_{ij}/\partial\mathbf{r}_a` for :math:`a = i, j`, with
    :math:`f'(r) = -(\alpha/r_0) f(r)`, minus :math:`f'(r_c)` inside the
    cutoff if ``CUTOFF``."""
    offs, mask = block_offsets(E, BLOCK)
    alpha = tl.load(alpha_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r_0 = tl.load(r_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = coordinate(pos_ptr, index_mapping_ptr, offs, mask, E, "distance")
    f = exponential(alpha, r_0, q)
    slope = -alpha / r_0 * f
    if CUTOFF:
        f_c = exponential(alpha, r_0, cutoff)
        _, slope = shifted_force(f, slope, f_c, -alpha / r_0 * f_c, q, cutoff)
    s = load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask)
    s = s * slope
    add_coordinate_gradient(
        grad_pos_ptr, pos_ptr, index_mapping_ptr, offs, mask, E, s, "distance"
    )


@triton_op("mlcg_kernels::exp_repulsion_pos_bwd", mutates_args={})
@ensure_contiguous
def exp_repulsion_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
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
        alpha,
        r_0,
        grad_y,
        grad_pos,
        E,
        cutoff=0.0 if cutoff is None else cutoff,
        CUTOFF=cutoff is not None,
    )
    return grad_pos


register_pos_backward(
    flash_exp_repulsion, exp_repulsion_pos_bwd, cpu_flash_exp_repulsion
)
