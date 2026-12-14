import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_distances
from .utils import (
    BLOCK_CONFIGS,
    add_gradient,
    block_offsets,
    grid,
    load_atom,
    load_graph_gradient,
    per_graph,
    per_interaction,
    register_pos_backward,
)


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def harmonic_bonds_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    k_ptr,  # *fp32/fp64, [E]
    x_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ij} = k (r_{ij} - x_0)^2`."""
    offs, mask = block_offsets(E, BLOCK)
    _, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    _, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx, dy, dz = xi - xj, yi - yj, zi - zj
    r = tl.sqrt(dx * dx + dy * dy + dz * dz)
    energy = k * (r - x_0) * (r - x_0)
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_harmonic_bonds", mutates_args={})
@ensure_contiguous
def flash_harmonic_bonds(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    k: torch.Tensor,
    x_0: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    r"""Harmonic bond energy per graph,
    :math:`E_g = \sum_{(i,j) \in g} k_{ij} (r_{ij} - x_{0,ij})^2`, with
    ``k``, ``x_0`` per-type tables ``[T, T]`` or per-bond values ``[E]``."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(harmonic_bonds_fwd_kernel)[grid(E)](
        pos, index_mapping, k, x_0, energy, E
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_harmonic_bonds.register_kernel("cpu")
def cpu_flash_harmonic_bonds(
    pos, atom_types, index_mapping, mapping_batch, k, x_0, num_graphs
):
    r""":func:`flash_harmonic_bonds` in torch,
    :math:`E_{ij} = k (r_{ij} - x_0)^2`."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    r = compute_distances(pos, index_mapping)
    energy = k * (r - x_0) ** 2
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(configs=BLOCK_CONFIGS, key=[], reset_to_zero=["grad_pos_ptr"])
@triton.jit
def harmonic_bonds_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    k_ptr,  # *fp32/fp64, [E]
    x_0_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ij}/\partial\mathbf{r}_i = 2k(r_{ij} - x_0)
    (\mathbf{r}_i - \mathbf{r}_j)/r_{ij} = -\partial E_{ij}/\partial\mathbf{r}_j`.
    """
    offs, mask = block_offsets(E, BLOCK)
    i, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    j, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dx, dy, dz = xi - xj, yi - yj, zi - zj
    r = tl.sqrt(dx * dx + dy * dy + dz * dz)
    slope = 2 * k * (r - x_0)
    s = load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask)
    s = s * slope / tl.maximum(r, 1e-12)
    add_gradient(grad_pos_ptr, i, s * dx, s * dy, s * dz, mask)
    add_gradient(grad_pos_ptr, j, -s * dx, -s * dy, -s * dz, mask)


@triton_op("mlcg_kernels::harmonic_bonds_pos_bwd", mutates_args={})
@ensure_contiguous
def harmonic_bonds_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    k: torch.Tensor,
    x_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_harmonic_bonds` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(harmonic_bonds_pos_bwd_kernel)[grid(E)](
        pos, index_mapping, mapping_batch, k, x_0, grad_y, grad_pos, E
    )
    return grad_pos


register_pos_backward(
    flash_harmonic_bonds, harmonic_bonds_pos_bwd, cpu_flash_harmonic_bonds
)
