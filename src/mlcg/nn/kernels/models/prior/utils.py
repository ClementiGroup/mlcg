"""Pieces shared by the prior kernels and ops: block offsets, atom loads,
gradient scatters, the shifted-force cut, the per-type parameter gather,
the per-graph sum and the registration of a ``*_pos_bwd`` op as the
backward of its energy op. The coordinates are in ``coordinate.py``; each
prior's own energy stays in its file."""

import math

import torch
from ..._triton import tl, triton
from ...pbc import minimum_image

PI = tl.constexpr(math.pi)

BLOCK_CONFIGS = [
    triton.Config({"BLOCK": 64}, num_warps=2),
    triton.Config({"BLOCK": 128}, num_warps=4),
    triton.Config({"BLOCK": 256}, num_warps=4),
    triton.Config({"BLOCK": 512}, num_warps=8),
    triton.Config({"BLOCK": 1024}, num_warps=8),
]


def grid(num_interactions: int):
    """Launch grid: one program per ``BLOCK`` interactions."""
    return lambda meta: (triton.cdiv(num_interactions, meta["BLOCK"]),)


@triton.jit
def block_offsets(E, BLOCK: tl.constexpr):
    """Interactions of this program and the mask of those below ``E``."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    return offs, offs < E


@triton.jit
def load_atom(pos_ptr, index_mapping_ptr, row, offs, mask, E):
    r"""Index :math:`a` and position :math:`\mathbf{r}_a` of the atom in row
    ``row`` of ``index_mapping`` ``[order, E]``."""
    a = tl.load(index_mapping_ptr + row * E + offs, mask=mask, other=0)
    a = a.to(tl.int64)
    x = tl.load(pos_ptr + 3 * a, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(pos_ptr + 3 * a + 1, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(pos_ptr + 3 * a + 2, mask=mask, other=0.0).to(tl.float32)
    return a, x, y, z


@triton.jit
def interaction_graph(mapping_batch_ptr, offs, mask, PBC: tl.constexpr):
    """The graph of each interaction, read only if ``PBC``."""
    graph = 0
    if PBC:
        graph = tl.load(mapping_batch_ptr + offs, mask=mask, other=0)
    return graph


@triton.jit
def nearest_image(
    x, y, z, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC: tl.constexpr
):
    r"""If ``PBC``, the periodic image of :math:`\mathbf{r}` nearest to
    :math:`\mathbf{r}_i` (:func:`~mlcg.nn.kernels.pbc.minimum_image` in the
    cell of ``graph``), as the cell shifts of the standard priors."""
    if PBC:
        dx, dy, dz = minimum_image(
            x - xi, y - yi, z - zi, cell_ptr, pbc_ptr, graph
        )
        x, y, z = xi + dx, yi + dy, zi + dz
    return x, y, z


@triton.jit
def add_gradient(grad_pos_ptr, a, gx, gy, gz, mask):
    r""":math:`\nabla_{\mathbf{r}_a} \mathrel{+}= (g_x, g_y, g_z)`."""
    tl.atomic_add(grad_pos_ptr + 3 * a, gx, mask=mask)
    tl.atomic_add(grad_pos_ptr + 3 * a + 1, gy, mask=mask)
    tl.atomic_add(grad_pos_ptr + 3 * a + 2, gz, mask=mask)


@triton.jit
def load_graph_gradient(grad_y_ptr, mapping_batch_ptr, offs, mask):
    r"""Upstream gradient :math:`\partial L / \partial E_g` of the graph
    :math:`g` of each interaction."""
    b = tl.load(mapping_batch_ptr + offs, mask=mask, other=0)
    return tl.load(grad_y_ptr + b, mask=mask, other=0.0).to(tl.float32)


@triton.jit
def shifted_force(f, df, f_c, df_c, r, cutoff):
    r"""Shifted-force cut of a pair energy :math:`f(r)` at :math:`r_c`:
    :math:`E = f(r) - f(r_c) - (r - r_c) f'(r_c)` and
    :math:`dE/dr = f'(r) - f'(r_c)` for :math:`r < r_c`, both 0 beyond."""
    inside = r < cutoff
    energy = tl.where(inside, f - f_c - (r - cutoff) * df_c, 0.0)
    slope = tl.where(inside, df - df_c, 0.0)
    return energy, slope


def per_interaction(atom_types, index_mapping, *tables):
    r"""Each ``table[..., t_i, t_j, ...]`` at the bead types of every
    interaction of ``index_mapping``: ``[..., T, ..., T] -> [..., E]``."""
    types = tuple(atom_types[index_mapping].unbind())
    return [table[(Ellipsis, *types)].contiguous() for table in tables]


def fourier_coefficients(atom_types, index_mapping, k1, k2, deg):
    """``k1``, ``k2`` ``[E, deg]`` of a Fourier series from per-type tables
    ``[deg, T, ..., T]`` or per-interaction values ``[E, deg]``."""
    if k1.ndim == 2:
        return k1, k2
    k1, k2 = per_interaction(atom_types, index_mapping, k1[:deg], k2[:deg])
    return k1.t().contiguous(), k2.t().contiguous()


def per_graph(values, mapping_batch, num_graphs: int):
    r""":math:`E_g = \sum_{e \in g} E_e`."""
    return values.new_zeros(num_graphs).index_add_(0, mapping_batch, values)


def register_pos_backward(energy_op, pos_backward, cpu_energy):
    """Registers the gradient of ``energy_op`` w.r.t. ``pos``. An energy op
    takes its tensors first (``pos`` leading), then its options
    (``num_graphs``, ...); its backward op takes the same tensors, then
    ``grad_y``, then the same options. On CUDA the backward op runs;
    elsewhere autograd runs through ``cpu_energy``, outside the registered
    kernel, which records no graph."""

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*(x for x in inputs if torch.is_tensor(x)))
        ctx.options = [x for x in inputs if not torch.is_tensor(x)]

    def backward(ctx, grad_y):
        pos, *tensors = ctx.saved_tensors
        if pos.is_cuda:
            grad_pos = pos_backward(pos, *tensors, grad_y, *ctx.options)
        else:
            with torch.enable_grad():
                leaf = pos.detach().requires_grad_()
                energy = cpu_energy(leaf, *tensors, *ctx.options)
                (grad_pos,) = torch.autograd.grad(energy, leaf, grad_y)
        return (grad_pos,) + (None,) * (len(tensors) + len(ctx.options))

    energy_op.register_autograd(backward, setup_context=setup_context)
