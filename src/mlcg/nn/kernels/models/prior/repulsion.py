import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_distances
from .....utils import sum_per_graph
from .utils import (
    BLOCK_CONFIGS,
    add_gradient,
    block_offsets,
    grid,
    load_atom,
    load_graph_gradient,
    per_interaction,
    register_pos_backward,
)


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def repulsion_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    sigma_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ij} = \sigma^6 / (r_{ij}^2 + \epsilon)^3`."""
    offs, mask = block_offsets(E, BLOCK)
    _, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    _, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    sigma = tl.load(sigma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx, dy, dz = xi - xj, yi - yj, zi - zj
    r2 = dx * dx + dy * dy + dz * dz
    inv_r2 = 1.0 / (r2 + eps)
    sigma2 = sigma * sigma
    sigma6 = sigma2 * sigma2 * sigma2
    energy = sigma6 * inv_r2 * inv_r2 * inv_r2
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
) -> torch.Tensor:
    r"""Repulsion energy per graph,
    :math:`E_g = \sum_{(i,j) \in g} \sigma_{ij}^6 / (r_{ij}^2
    + \epsilon)^3`, with ``sigma`` a per-type table ``[T, T]`` or per-pair
    values ``[E]``."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(repulsion_fwd_kernel)[grid(E)](
        pos, index_mapping, sigma, energy, E, eps=eps
    )
    return sum_per_graph(energy, mapping_batch, num_graphs)


@flash_repulsion.register_kernel("cpu")
def cpu_flash_repulsion(
    pos, atom_types, index_mapping, mapping_batch, sigma, num_graphs, eps=1e-12
):
    r""":func:`flash_repulsion` in torch, :math:`E_{ij} = (\sigma / r)^6`."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    r = compute_distances(pos, index_mapping)
    energy = (sigma / r) ** 6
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
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ij}/\partial\mathbf{r}_i = f'(r_{ij})
    (\mathbf{r}_i - \mathbf{r}_j)/r_{ij} = -\partial E_{ij}/\partial
    \mathbf{r}_j`, :math:`f'(r) = -6\sigma^6 r / (r^2 + \epsilon)^4`."""
    offs, mask = block_offsets(E, BLOCK)
    i, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    j, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    sigma = tl.load(sigma_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx, dy, dz = xi - xj, yi - yj, zi - zj
    r2 = dx * dx + dy * dy + dz * dz
    r = tl.sqrt(r2)
    inv_r2 = 1.0 / (r2 + eps)
    sigma2 = sigma * sigma
    sigma6 = sigma2 * sigma2 * sigma2
    f = sigma6 * inv_r2 * inv_r2 * inv_r2
    slope = -6 * f * inv_r2 * r
    s = load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask)
    s = s * slope / tl.maximum(r, 1e-12)
    add_gradient(grad_pos_ptr, i, s * dx, s * dy, s * dz, mask)
    add_gradient(grad_pos_ptr, j, -s * dx, -s * dy, -s * dz, mask)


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
) -> torch.Tensor:
    r"""Gradient of :func:`flash_repulsion` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if sigma.ndim != 1:
        (sigma,) = per_interaction(atom_types, index_mapping, sigma)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(repulsion_pos_bwd_kernel)[grid(E)](
        pos, index_mapping, mapping_batch, sigma, grad_y, grad_pos, E, eps=eps
    )
    return grad_pos


register_pos_backward(flash_repulsion, repulsion_pos_bwd, cpu_flash_repulsion)
