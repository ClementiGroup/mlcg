"""Pieces shared by the prior kernels and ops: block offsets, atom loads,
gradient scatters, the coordinates used by several priors (cosine and raw
angle, torsion) with their gradients, the shifted-force cut, the per-type
parameter gather, the per-graph sum and the registration of a ``*_pos_bwd``
op as the backward of its energy op. Each prior's own energy stays in its
file."""

import math

import torch
from ..._triton import libdevice, tl, triton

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
def cos_angle(xi, yi, zi, xj, yj, zj, xk, yk, zk):
    r""":math:`\cos\theta = \mathbf{a}\cdot\mathbf{b} / (|\mathbf{a}||\mathbf{b}|)`
    with :math:`\mathbf{a} = \mathbf{r}_i - \mathbf{r}_j`,
    :math:`\mathbf{b} = \mathbf{r}_k - \mathbf{r}_j`."""
    ax, ay, az = xi - xj, yi - yj, zi - zj
    bx, by, bz = xk - xj, yk - yj, zk - zj
    a = tl.sqrt(ax * ax + ay * ay + az * az)
    b = tl.sqrt(bx * bx + by * by + bz * bz)
    return (ax * bx + ay * by + az * bz) / tl.maximum(a * b, 1e-12)


@triton.jit
def cos_angle_grad(xi, yi, zi, xj, yj, zj, xk, yk, zk):
    r""":math:`\cos\theta` (:func:`cos_angle`) and its gradients
    :math:`\partial\cos\theta/\partial\mathbf{r}_i = \mathbf{b}/(|\mathbf{a}||\mathbf{b}|) - \cos\theta\,\mathbf{a}/|\mathbf{a}|^2`
    and
    :math:`\partial\cos\theta/\partial\mathbf{r}_k = \mathbf{a}/(|\mathbf{a}||\mathbf{b}|) - \cos\theta\,\mathbf{b}/|\mathbf{b}|^2`;
    :math:`\partial\cos\theta/\partial\mathbf{r}_j` is minus their sum."""
    ax, ay, az = xi - xj, yi - yj, zi - zj
    bx, by, bz = xk - xj, yk - yj, zk - zj
    a2 = ax * ax + ay * ay + az * az
    b2 = bx * bx + by * by + bz * bz
    inv_ab = 1.0 / tl.maximum(tl.sqrt(a2) * tl.sqrt(b2), 1e-12)
    c = (ax * bx + ay * by + az * bz) * inv_ab
    ca = c / tl.maximum(a2, 1e-12)
    cb = c / tl.maximum(b2, 1e-12)
    return (
        c,
        bx * inv_ab - ca * ax,
        by * inv_ab - ca * ay,
        bz * inv_ab - ca * az,
        ax * inv_ab - cb * bx,
        ay * inv_ab - cb * by,
        az * inv_ab - cb * bz,
    )


@triton.jit
def cross(ax, ay, az, bx, by, bz):
    r""":math:`\mathbf{a} \times \mathbf{b}`."""
    return ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx


@triton.jit
def raw_angle(xi, yi, zi, xj, yj, zj, xk, yk, zk):
    r""":math:`\theta = \operatorname{atan2}(|\mathbf{a}\times\mathbf{b}|,
    \mathbf{a}\cdot\mathbf{b}) \in [0, \pi]` with
    :math:`\mathbf{a} = \mathbf{r}_i - \mathbf{r}_j`,
    :math:`\mathbf{b} = \mathbf{r}_k - \mathbf{r}_j`."""
    ax, ay, az = xi - xj, yi - yj, zi - zj
    bx, by, bz = xk - xj, yk - yj, zk - zj
    nx, ny, nz = cross(ax, ay, az, bx, by, bz)
    n = tl.sqrt(nx * nx + ny * ny + nz * nz)
    return libdevice.atan2(n, ax * bx + ay * by + az * bz)


@triton.jit
def raw_angle_grad(xi, yi, zi, xj, yj, zj, xk, yk, zk):
    r""":math:`\theta` (:func:`raw_angle`) and its gradients
    :math:`\partial\theta/\partial\mathbf{r}_a = -(\partial\cos\theta/
    \partial\mathbf{r}_a)/\sin\theta` for :math:`a = i, k`
    (:func:`cos_angle_grad`), with
    :math:`\sin\theta = |\mathbf{a}\times\mathbf{b}|/(|\mathbf{a}||\mathbf{b}|)`;
    :math:`\partial\theta/\partial\mathbf{r}_j` is minus their sum."""
    ax, ay, az = xi - xj, yi - yj, zi - zj
    bx, by, bz = xk - xj, yk - yj, zk - zj
    nx, ny, nz = cross(ax, ay, az, bx, by, bz)
    n = tl.sqrt(nx * nx + ny * ny + nz * nz)
    ab = tl.sqrt(ax * ax + ay * ay + az * az) * tl.sqrt(
        bx * bx + by * by + bz * bz
    )
    theta = libdevice.atan2(n, ax * bx + ay * by + az * bz)
    _, gix, giy, giz, gkx, gky, gkz = cos_angle_grad(
        xi, yi, zi, xj, yj, zj, xk, yk, zk
    )
    s = -tl.maximum(ab, 1e-12) / tl.maximum(n, 1e-12)
    return theta, s * gix, s * giy, s * giz, s * gkx, s * gky, s * gkz


@triton.jit
def _unit(x, y, z):
    r""":math:`\mathbf{r}/|\mathbf{r}|` and :math:`|\mathbf{r}|`."""
    norm = tl.maximum(tl.sqrt(x * x + y * y + z * z), 1e-12)
    return tl.div_rn(x, norm), tl.div_rn(y, norm), tl.div_rn(z, norm), norm


@triton.jit
def _backnorm(gbx, gby, gbz, bx, by, bz, r_len):
    r"""Gradient w.r.t. :math:`\mathbf{r}` of
    :math:`\mathbf{b} = \mathbf{r}/|\mathbf{r}|` given the gradient
    :math:`\mathbf{g}` w.r.t. :math:`\mathbf{b}`:
    :math:`(\mathbf{g} - (\mathbf{g}\cdot\mathbf{b})\,\mathbf{b})/|\mathbf{r}|`.
    """
    dot = gbx * bx + gby * by + gbz * bz
    grad_x = tl.div_rn(gbx - dot * bx, r_len)
    grad_y = tl.div_rn(gby - dot * by, r_len)
    grad_z = tl.div_rn(gbz - dot * bz, r_len)
    return grad_x, grad_y, grad_z


@triton.jit
def torsion(xi, yi, zi, xj, yj, zj, xk, yk, zk, xl, yl, zl):
    r""":math:`\phi = \operatorname{atan2}(-\mathbf{m}\cdot\mathbf{n}_2,
    \mathbf{n}_1\cdot\mathbf{n}_2)` with
    :math:`\mathbf{n}_1 = \hat{\mathbf{b}}_1\times\hat{\mathbf{b}}_2`,
    :math:`\mathbf{n}_2 = \hat{\mathbf{b}}_2\times\hat{\mathbf{b}}_3`,
    :math:`\mathbf{m} = \mathbf{n}_1\times\hat{\mathbf{b}}_2` for the bonds
    :math:`\mathbf{b}_1 = \mathbf{r}_j - \mathbf{r}_i`,
    :math:`\mathbf{b}_2 = \mathbf{r}_k - \mathbf{r}_j`,
    :math:`\mathbf{b}_3 = \mathbf{r}_l - \mathbf{r}_k`."""
    b1x, b1y, b1z, _ = _unit(xj - xi, yj - yi, zj - zi)
    b2x, b2y, b2z, _ = _unit(xk - xj, yk - yj, zk - zj)
    b3x, b3y, b3z, _ = _unit(xl - xk, yl - yk, zl - zk)
    n1x, n1y, n1z = cross(b1x, b1y, b1z, b2x, b2y, b2z)
    n2x, n2y, n2z = cross(b2x, b2y, b2z, b3x, b3y, b3z)
    mx, my, mz = cross(n1x, n1y, n1z, b2x, b2y, b2z)
    x = n1x * n2x + n1y * n2y + n1z * n2z
    y = mx * n2x + my * n2y + mz * n2z
    return libdevice.atan2(-y, x)


@triton.jit
def torsion_grad(xi, yi, zi, xj, yj, zj, xk, yk, zk, xl, yl, zl):
    r""":math:`\phi` (:func:`torsion`) and its gradients
    :math:`\partial\phi/\partial\mathbf{r}_a` for :math:`a = i, j, k, l`,
    backpropagated through the construction of :math:`\phi`."""
    b1x, b1y, b1z, r1 = _unit(xj - xi, yj - yi, zj - zi)
    b2x, b2y, b2z, r2 = _unit(xk - xj, yk - yj, zk - zj)
    b3x, b3y, b3z, r3 = _unit(xl - xk, yl - yk, zl - zk)
    n1x, n1y, n1z = cross(b1x, b1y, b1z, b2x, b2y, b2z)
    n2x, n2y, n2z = cross(b2x, b2y, b2z, b3x, b3y, b3z)
    mx, my, mz = cross(n1x, n1y, n1z, b2x, b2y, b2z)
    x = n1x * n2x + n1y * n2y + n1z * n2z
    y = mx * n2x + my * n2y + mz * n2z
    phi = libdevice.atan2(-y, x)
    d = tl.maximum(x * x + y * y, 1e-12)
    gx = tl.div_rn(y, d)
    gy = tl.div_rn(-x, d)
    # x = n1 . n2, y = m . n2, m = n1 x b2
    cx, cy, cz = cross(b2x, b2y, b2z, gy * n2x, gy * n2y, gy * n2z)
    gn1x, gn1y, gn1z = gx * n2x + cx, gx * n2y + cy, gx * n2z + cz
    gn2x, gn2y, gn2z = (
        gx * n1x + gy * mx,
        gx * n1y + gy * my,
        gx * n1z + gy * mz,
    )
    gb2x, gb2y, gb2z = cross(gy * n2x, gy * n2y, gy * n2z, n1x, n1y, n1z)
    # n1 = b1 x b2
    gb1x, gb1y, gb1z = cross(b2x, b2y, b2z, gn1x, gn1y, gn1z)
    cx, cy, cz = cross(gn1x, gn1y, gn1z, b1x, b1y, b1z)
    gb2x, gb2y, gb2z = gb2x + cx, gb2y + cy, gb2z + cz
    # n2 = b2 x b3
    cx, cy, cz = cross(b3x, b3y, b3z, gn2x, gn2y, gn2z)
    gb2x, gb2y, gb2z = gb2x + cx, gb2y + cy, gb2z + cz
    gb3x, gb3y, gb3z = cross(gn2x, gn2y, gn2z, b2x, b2y, b2z)
    # b_n = r_n / |r_n|, r1 = r_j - r_i, r2 = r_k - r_j, r3 = r_l - r_k
    g1x, g1y, g1z = _backnorm(gb1x, gb1y, gb1z, b1x, b1y, b1z, r1)
    g2x, g2y, g2z = _backnorm(gb2x, gb2y, gb2z, b2x, b2y, b2z, r2)
    g3x, g3y, g3z = _backnorm(gb3x, gb3y, gb3z, b3x, b3y, b3z, r3)
    return (
        phi,
        -g1x,
        -g1y,
        -g1z,
        g1x - g2x,
        g1y - g2y,
        g1z - g2z,
        g2x - g3x,
        g2y - g3y,
        g2z - g3z,
        g3x,
        g3y,
        g3z,
    )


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
