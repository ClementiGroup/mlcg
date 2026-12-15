r"""Harmonic priors, :math:`E = k (q - x_0)^2` on one coordinate :math:`q`
(:func:`~.coordinate.coordinate`): the bonds (:func:`flash_harmonic_bonds`,
:math:`q = r`), the angles (:func:`flash_harmonic_angles`,
:math:`q = \cos\theta`), the raw angles (:func:`flash_harmonic_angles_raw`,
:math:`q = \theta`) and the impropers (:func:`flash_harmonic_impropers`,
:math:`q = \phi`), the last two also shifted
(:func:`flash_shifted_harmonic_angles_raw`,
:func:`flash_shifted_harmonic_impropers`). All call :func:`flash_harmonic`
with their ``coordinate``."""

import torch
from ..._triton import tl, triton
from torch.library import triton_op, wrap_triton

from ...utils import ensure_contiguous
from .coordinate import add_coordinate_gradient, coordinate, torch_coordinate
from .utils import (
    BLOCK_CONFIGS,
    PI,
    block_offsets,
    grid,
    load_graph_gradient,
    per_graph,
    per_interaction,
    register_pos_backward,
)


@triton.jit
def harmonic_coordinate(
    pos_ptr,
    index_mapping_ptr,
    mapping_batch_ptr,
    cell_ptr,
    pbc_ptr,
    offs,
    mask,
    E,
    COORDINATE: tl.constexpr,
    SHIFTED: tl.constexpr,
    PBC: tl.constexpr,
):
    r""":math:`q` of :func:`~.coordinate.coordinate`; if ``SHIFTED``, the raw
    angle :math:`\theta - \pi` or the torsion
    :math:`\phi + 2\pi [\phi < 0] - \pi`."""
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
    if SHIFTED:
        if COORDINATE == "torsion":
            q = tl.where(q < 0, q + 2 * PI, q)
        q -= PI
    return q


@triton.autotune(configs=BLOCK_CONFIGS, key=["COORDINATE"])
@triton.jit
def harmonic_fwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E], [3, E] or [4, E]
    mapping_batch_ptr,  # *i32/i64, [E], read if PBC
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    k_ptr,  # *fp32/fp64, [E]
    x_0_ptr,  # *fp32/fp64, [E]
    energy_ptr,  # *fp32, [E] (written)
    E,
    COORDINATE: tl.constexpr,
    SHIFTED: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`E = k (q - x_0)^2`, :math:`q` of
    :func:`harmonic_coordinate`."""
    offs, mask = block_offsets(E, BLOCK)
    k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = harmonic_coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        COORDINATE,
        SHIFTED,
        PBC,
    )
    energy = k * (q - x_0) * (q - x_0)
    tl.store(energy_ptr + offs, energy, mask=mask)


@triton_op("mlcg_kernels::flash_harmonic", mutates_args={})
@ensure_contiguous
def flash_harmonic(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    k: torch.Tensor,
    x_0: torch.Tensor,
    num_graphs: int,
    coordinate: str = "distance",
    shifted: bool = False,
) -> torch.Tensor:
    r"""Harmonic energy per graph,
    :math:`E_g = \sum_{e \in g} k_e (q_e - x_{0,e})^2`, with ``coordinate``
    ``"distance"`` (:math:`q = r_{ij}`), ``"cos_angle"``
    (:math:`\cos\theta_{ijk}`), ``"raw_angle"``
    (:math:`\theta_{ijk} \in [0, \pi]`) or ``"torsion"``
    (:math:`\phi_{ijkl} \in (-\pi, \pi]`). ``shifted`` turns the raw angle
    into :math:`\theta - \pi` and the torsion into
    :math:`\phi + 2\pi [\phi < 0] - \pi`. ``k``, ``x_0`` are per-type
    tables ``[T, ..., T]`` or per-interaction values ``[E]``. ``cell``,
    ``pbc`` are those of :func:`~mlcg.nn.kernels.pbc.periodic_cells`
    (empty without a cell): the atoms of an interaction are taken at
    their periodic images nearest to its first atom."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    E = index_mapping.shape[1]
    energy = torch.empty(E, device=pos.device, dtype=torch.float32)
    wrap_triton(harmonic_fwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        energy,
        E,
        COORDINATE=coordinate,
        SHIFTED=shifted,
        PBC=cell.numel() > 0,
    )
    return per_graph(energy, mapping_batch, num_graphs)


@flash_harmonic.register_kernel("cpu")
def cpu_flash_harmonic(
    pos,
    atom_types,
    index_mapping,
    mapping_batch,
    cell,
    pbc,
    k,
    x_0,
    num_graphs,
    coordinate="distance",
    shifted=False,
):
    r""":func:`flash_harmonic` in torch, :math:`E = k (q - x_0)^2`."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    q = torch_coordinate(
        coordinate, pos, index_mapping, mapping_batch, cell, pbc
    )
    if shifted:
        if coordinate == "torsion":
            q = torch.where(q < 0, q + 2 * torch.pi, q)
        q = q - torch.pi
    energy = k * (q - x_0) ** 2
    return per_graph(energy, mapping_batch, num_graphs)


@triton.autotune(
    configs=BLOCK_CONFIGS, key=["COORDINATE"], reset_to_zero=["grad_pos_ptr"]
)
@triton.jit
def harmonic_pos_bwd_kernel(
    pos_ptr,  # *fp32/fp64, [N, 3]
    index_mapping_ptr,  # *i32/i64, [2, E], [3, E] or [4, E]
    mapping_batch_ptr,  # *i32/i64, [E]
    cell_ptr,  # *fp32, [B, 9], read if PBC
    pbc_ptr,  # *fp32, [B, 3], read if PBC
    k_ptr,  # *fp32/fp64, [E]
    x_0_ptr,  # *fp32/fp64, [E]
    grad_y_ptr,  # *fp32/fp64, [B]
    grad_pos_ptr,  # *fp32/fp64, [N, 3]
    E,
    COORDINATE: tl.constexpr,
    SHIFTED: tl.constexpr,
    PBC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r""":math:`\partial E/\partial\mathbf{r}_a = 2k(q - x_0)\,\partial q/
    \partial\mathbf{r}_a` for every atom :math:`a` of the coordinate."""
    offs, mask = block_offsets(E, BLOCK)
    k = tl.load(k_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    x_0 = tl.load(x_0_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    q = harmonic_coordinate(
        pos_ptr,
        index_mapping_ptr,
        mapping_batch_ptr,
        cell_ptr,
        pbc_ptr,
        offs,
        mask,
        E,
        COORDINATE,
        SHIFTED,
        PBC,
    )
    s = load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask)
    s = s * 2 * k * (q - x_0)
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


@triton_op("mlcg_kernels::harmonic_pos_bwd", mutates_args={})
@ensure_contiguous
def harmonic_pos_bwd(
    pos: torch.Tensor,
    atom_types: torch.Tensor,
    index_mapping: torch.Tensor,
    mapping_batch: torch.Tensor,
    cell: torch.Tensor,
    pbc: torch.Tensor,
    k: torch.Tensor,
    x_0: torch.Tensor,
    grad_y: torch.Tensor,
    num_graphs: int,
    coordinate: str = "distance",
    shifted: bool = False,
) -> torch.Tensor:
    r"""Gradient of :func:`flash_harmonic` w.r.t. ``pos``,
    :math:`\sum_g \bar{E}_g \partial E_g/\partial\mathbf{r}` with
    :math:`\bar{E}_g` = ``grad_y``."""
    if k.ndim != 1:
        k, x_0 = per_interaction(atom_types, index_mapping, k, x_0)
    E = index_mapping.shape[1]
    grad_pos = torch.zeros_like(pos)
    wrap_triton(harmonic_pos_bwd_kernel)[grid(E)](
        pos,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        grad_y,
        grad_pos,
        E,
        COORDINATE=coordinate,
        SHIFTED=shifted,
        PBC=cell.numel() > 0,
    )
    return grad_pos


register_pos_backward(flash_harmonic, harmonic_pos_bwd, cpu_flash_harmonic)


def flash_harmonic_bonds(
    pos, atom_types, index_mapping, mapping_batch, cell, pbc, k, x_0, num_graphs
) -> torch.Tensor:
    r"""Harmonic bond energy per graph: :func:`flash_harmonic` on the
    distance :math:`r_{ij}` of ``index_mapping`` ``[2, E]``."""
    return flash_harmonic(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        num_graphs,
        coordinate="distance",
    )


def flash_harmonic_angles(
    pos, atom_types, index_mapping, mapping_batch, cell, pbc, k, x_0, num_graphs
) -> torch.Tensor:
    r"""Harmonic angle energy per graph: :func:`flash_harmonic` on
    :math:`\cos\theta_{ijk}` of ``index_mapping`` ``[3, E]``."""
    return flash_harmonic(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        num_graphs,
        coordinate="cos_angle",
    )


def flash_harmonic_angles_raw(
    pos, atom_types, index_mapping, mapping_batch, cell, pbc, k, x_0, num_graphs
) -> torch.Tensor:
    r"""Harmonic raw-angle energy per graph: :func:`flash_harmonic` on
    :math:`\theta_{ijk}` of ``index_mapping`` ``[3, E]``."""
    return flash_harmonic(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        num_graphs,
        coordinate="raw_angle",
    )


def flash_shifted_harmonic_angles_raw(
    pos, atom_types, index_mapping, mapping_batch, cell, pbc, k, x_0, num_graphs
) -> torch.Tensor:
    r"""Shifted harmonic raw-angle energy per graph: :func:`flash_harmonic`
    on :math:`\theta_{ijk} - \pi` of ``index_mapping`` ``[3, E]``."""
    return flash_harmonic(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        num_graphs,
        coordinate="raw_angle",
        shifted=True,
    )


def flash_harmonic_impropers(
    pos, atom_types, index_mapping, mapping_batch, cell, pbc, k, x_0, num_graphs
) -> torch.Tensor:
    r"""Harmonic improper energy per graph: :func:`flash_harmonic` on the
    torsion :math:`\phi_{ijkl}` of ``index_mapping`` ``[4, E]``."""
    return flash_harmonic(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        num_graphs,
        coordinate="torsion",
    )


def flash_shifted_harmonic_impropers(
    pos, atom_types, index_mapping, mapping_batch, cell, pbc, k, x_0, num_graphs
) -> torch.Tensor:
    r"""Shifted harmonic improper energy per graph: :func:`flash_harmonic`
    on :math:`\phi_{ijkl} + 2\pi [\phi_{ijkl} < 0] - \pi` of
    ``index_mapping`` ``[4, E]``."""
    return flash_harmonic(
        pos,
        atom_types,
        index_mapping,
        mapping_batch,
        cell,
        pbc,
        k,
        x_0,
        num_graphs,
        coordinate="torsion",
        shifted=True,
    )
