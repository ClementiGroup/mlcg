r"""Harmonic angle prior, :math:`E = k (\cos\theta - x_0)^2` on the angle
:math:`\theta_{ijk}` of three beads (:func:`~.utils.cos_angle`)."""

import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_angles_cos
from .utils import (
    BLOCK_CONFIGS,
    add_gradient,
    block_offsets,
    cos_angle,
    cos_angle_grad,
    grid,
    load_atom,
    load_graph_gradient,
    per_graph,
    per_interaction,
    register_pos_backward,
)


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def harmonic_angles_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [3, E]
    k_ptr,  # *fp32/fp64, [E]
    x_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    BLOCK: tl.constexpr,
):
    r""":math:`E_{ijk} = k (\cos\theta_{ijk} - x_0)^2`."""
    offs, mask = block_offsets(E, BLOCK)
    _, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    _, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    _, xk, yk, zk = load_atom(pos_ptr, index_mapping_ptr, 2, offs, mask, E)
    k_theta = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = cos_angle(xi, yi, zi, xj, yj, zj, xk, yk, zk)
    energy = k_theta * (q - x_0) * (q - x_0)
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_harmonic_angles", mutates_args={})
@ensure_contiguous
def flash_harmonic_angles(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    k: torch.Tensor,
    x_0: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    r"""Harmonic angle energy per graph,
    :math:`E_g = \sum_{(i,j,k) \in g} k_{ijk} (\cos\theta_{ijk}
    - x_{0,ijk})^2`, with ``k``, ``x_0`` per-type tables ``[T, T, T]`` or
    per-angle values ``[E]``."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(harmonic_angles_fwd_kernel)[grid(E)](
        pos, index_mapping, k, x_0, energy, E
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_harmonic_angles.register_kernel("cpu")
def cpu_flash_harmonic_angles(
    pos, atom_types, index_mapping, mapping_batch, k, x_0, num_graphs
):
    r""":func:`flash_harmonic_angles` in torch,
    :math:`E_{ijk} = k (\cos\theta - x_0)^2`."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    q = compute_angles_cos(pos, index_mapping)
    energy = k * (q - x_0) ** 2
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(configs=BLOCK_CONFIGS, key=[], reset_to_zero=["grad_pos_ptr"])
@triton.jit
def harmonic_angles_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [3, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    k_ptr,  # *fp32/fp64, [E]
    x_0_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E_{ijk}/\partial\mathbf{r}_a = 2k(\cos\theta - x_0)
    \,\partial\cos\theta/\partial\mathbf{r}_a` for :math:`a = i, j, k`."""
    offs, mask = block_offsets(E, BLOCK)
    i, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    j, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    k, xk, yk, zk = load_atom(pos_ptr, index_mapping_ptr, 2, offs, mask, E)
    k_theta = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q, gix, giy, giz, gkx, gky, gkz = cos_angle_grad(
        xi, yi, zi, xj, yj, zj, xk, yk, zk
    )
    slope = 2 * k_theta * (q - x_0)
    s = load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask)
    s = s * slope
    gix, giy, giz = s * gix, s * giy, s * giz
    gkx, gky, gkz = s * gkx, s * gky, s * gkz
    add_gradient(grad_pos_ptr, i, gix, giy, giz, mask)
    add_gradient(grad_pos_ptr, j, -gix - gkx, -giy - gky, -giz - gkz, mask)
    add_gradient(grad_pos_ptr, k, gkx, gky, gkz, mask)


@triton_op("mlcg_kernels::harmonic_angles_pos_bwd", mutates_args={})
@ensure_contiguous
def harmonic_angles_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    k: torch.Tensor,
    x_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_harmonic_angles` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(harmonic_angles_pos_bwd_kernel)[grid(E)](
        pos, index_mapping, mapping_batch, k, x_0, grad_y, grad_pos, E
    )
    return grad_pos


register_pos_backward(
    flash_harmonic_angles, harmonic_angles_pos_bwd, cpu_flash_harmonic_angles
)
