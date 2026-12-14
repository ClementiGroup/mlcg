r"""Dihedral prior, a Fourier series on the torsion :math:`\phi` of four
beads (:func:`~.utils.torsion`):
:math:`E = V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m \phi)
+ k_{2,m} \cos(m \phi)`."""

import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .....geometry import compute_torsions
from .utils import (
    BLOCK_CONFIGS,
    add_gradient,
    block_offsets,
    fourier_coefficients,
    grid,
    load_atom,
    load_graph_gradient,
    per_graph,
    per_interaction,
    register_pos_backward,
    torsion,
    torsion_grad,
)


@triton.autotune(configs=BLOCK_CONFIGS, key=[])
@triton.jit
def dihedral_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [4, E]
    k1_ptr,  # *fp32/fp64, [E, deg]
    k2_ptr,  # *fp32/fp64, [E, deg]
    v_0_ptr,  # *fp32/fp64, [E] or [E, n] (column 0)
    energy_ptr,  # *fp32, [E] (written)
    E,
    v_0_stride,
    deg: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E = V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m \phi)
    + k_{2,m} \cos(m \phi)` with :math:`\phi_{ijkl}` the torsion;
    :math:`V_0` is column 0 of rows ``v_0_stride`` apart."""
    offs, mask = block_offsets(E, BLOCK)
    _, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    _, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    _, xk, yk, zk = load_atom(pos_ptr, index_mapping_ptr, 2, offs, mask, E)
    _, xl, yl, zl = load_atom(pos_ptr, index_mapping_ptr, 3, offs, mask, E)
    v_0 = tl.load(v_0_ptr + offs * v_0_stride, mask=mask, other=0.0)
    v_0 = v_0.to(tl.float32)
    q = torsion(xi, yi, zi, xj, yj, zj, xk, yk, zk, xl, yl, zl)
    energy = tl.zeros([BLOCK], dtype=tl.float32)
    for mm in range(deg):
        m = mm + 1
        k1 = tl.load(k1_ptr + offs * deg + mm, mask=mask, other=0.0)
        k2 = tl.load(k2_ptr + offs * deg + mm, mask=mask, other=0.0)
        energy += k1.to(tl.float32) * tl.sin(m * q)
        energy += k2.to(tl.float32) * tl.cos(m * q)
    energy += v_0
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_dihedral", mutates_args={})
@ensure_contiguous
def flash_dihedral(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v_0: torch.Tensor,
    deg: int,
    num_graphs: int,
) -> torch.Tensor:
    r"""Fourier energy per graph of the dihedrals:
    :math:`E_g = \sum_{e \in g} V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m \phi_e)
    + k_{2,m} \cos(m \phi_e)` with :math:`\phi_{ijkl}` the torsion of
    ``index_mapping`` ``[4, E]``. ``k1``, ``k2``, ``v_0`` are per-type
    tables ``[deg, T, T, T, T]``, ``[T, T, T, T]``, or per-interaction
    values ``[E, deg]`` and ``v_0`` ``[E]`` or ``[E, n]`` (its column 0)."""
    if k1.ndim != 2:
        (v_0,) = per_interaction(atom_types, index_mapping, v_0)
    k1, k2 = fourier_coefficients(atom_types, index_mapping, k1, k2, deg)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(dihedral_fwd_kernel)[grid(E)](
        pos, index_mapping, k1, k2, v_0, energy, E, v_0.stride(0), deg=deg
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_dihedral.register_kernel("cpu")
def cpu_flash_dihedral(
    pos, atom_types, index_mapping, mapping_batch, k1, k2, v_0, deg, num_graphs
):
    r""":func:`flash_dihedral` in torch,
    :math:`E = V_0 + \sum_{m=1}^{deg} k_{1,m} \sin(m \phi)
    + k_{2,m} \cos(m \phi)`."""
    if k1.ndim != 2:
        (v_0,) = per_interaction(atom_types, index_mapping, v_0)
    k1, k2 = fourier_coefficients(atom_types, index_mapping, k1, k2, deg)
    m = torch.arange(1, k1.shape[1] + 1, dtype=pos.dtype, device=pos.device)
    q = compute_torsions(pos, index_mapping).view(-1, 1)
    energy = (k1 * torch.sin(m * q) + k2 * torch.cos(m * q)).sum(1)
    energy = energy + v_0.reshape(len(energy), -1)[:, 0]
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(configs=BLOCK_CONFIGS, key=[], reset_to_zero=["grad_pos_ptr"])
@triton.jit
def dihedral_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [4, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    k1_ptr,  # *fp32/fp64, [E, deg]
    k2_ptr,  # *fp32/fp64, [E, deg]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    deg: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E/\partial\mathbf{r}_a = \sum_{m=1}^{deg}
    m\,(k_{1,m}\cos(m \phi) - k_{2,m}\sin(m \phi))\,\partial \phi/\partial
    \mathbf{r}_a` for :math:`a = i, j, k, l`."""
    offs, mask = block_offsets(E, BLOCK)
    i, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    j, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    k, xk, yk, zk = load_atom(pos_ptr, index_mapping_ptr, 2, offs, mask, E)
    l, xl, yl, zl = load_atom(pos_ptr, index_mapping_ptr, 3, offs, mask, E)
    q, gix, giy, giz, gjx, gjy, gjz, gkx, gky, gkz, glx, gly, glz = (
        torsion_grad(xi, yi, zi, xj, yj, zj, xk, yk, zk, xl, yl, zl)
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
    add_gradient(grad_pos_ptr, i, s * gix, s * giy, s * giz, mask)
    add_gradient(grad_pos_ptr, j, s * gjx, s * gjy, s * gjz, mask)
    add_gradient(grad_pos_ptr, k, s * gkx, s * gky, s * gkz, mask)
    add_gradient(grad_pos_ptr, l, s * glx, s * gly, s * glz, mask)


@triton_op("mlcg_kernels::dihedral_pos_bwd", mutates_args={})
@ensure_contiguous
def dihedral_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    v_0: torch.Tensor,
    grad_y: torch.Tensor,
    deg: int,
    num_graphs: int,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_dihedral` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    k1, k2 = fourier_coefficients(atom_types, index_mapping, k1, k2, deg)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(dihedral_pos_bwd_kernel)[grid(E)](
        pos, index_mapping, mapping_batch, k1, k2, grad_y, grad_pos, E, deg=deg
    )
    return grad_pos


register_pos_backward(flash_dihedral, dihedral_pos_bwd, cpu_flash_dihedral)
