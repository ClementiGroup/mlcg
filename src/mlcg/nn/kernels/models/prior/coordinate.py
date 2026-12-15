r"""The internal coordinates :math:`q` the prior kernels are functions of,
selected by name: ``"distance"`` :math:`r_{ij}`, ``"safe_distance"``
:math:`\sqrt{r_{ij}^2 + \epsilon}`, ``"cos_angle"``
:math:`\cos\theta_{ijk}`, ``"raw_angle"`` :math:`\theta_{ijk}` and
``"torsion"`` :math:`\phi_{ijkl}`. A kernel takes the name as a
``tl.constexpr``, gets :math:`q` from :func:`coordinate` and scatters
:math:`s\,\partial q/\partial\mathbf{r}` with
:func:`add_coordinate_gradient`; ``COORDINATES`` holds the torch
functions of the same names."""

import torch

from ..._triton import libdevice, tl, triton
from .....geometry import (
    compute_angles_cos,
    compute_angles_raw,
    compute_distances,
    compute_torsions,
)
from ...pbc import minimum_image_vectors
from .utils import add_gradient, interaction_graph, load_atom, nearest_image

COORDINATES = {
    "distance": compute_distances,
    "cos_angle": compute_angles_cos,
    "raw_angle": compute_angles_raw,
    "torsion": compute_torsions,
}


def torch_coordinate(name, pos, index_mapping, mapping_batch, cell, pbc):
    """``COORDINATES[name]`` of each interaction, its atoms at the periodic
    images nearest to the first one (``cell``, ``pbc`` of
    :func:`~mlcg.nn.kernels.pbc.periodic_cells`, empty without a cell)."""
    if cell.numel() == 0:
        return COORDINATES[name](pos, index_mapping)
    first, *others = pos[index_mapping].unbind()
    shifts = [
        minimum_image_vectors(r - first, cell, pbc, mapping_batch) - (r - first)
        for r in others
    ]
    return COORDINATES[name](pos, index_mapping, torch.stack(shifts, dim=-1))


@triton.jit
def coordinate(
    pos_ptr,
    index_mapping_ptr,
    mapping_batch_ptr,
    cell_ptr,
    pbc_ptr,
    offs,
    mask,
    E,
    COORDINATE: tl.constexpr,
    PBC: tl.constexpr,
    eps=0.0,
):
    r"""The coordinate :math:`q` of each interaction, as ``COORDINATE``
    names it: ``"distance"`` :math:`r_{ij}` or ``"safe_distance"``
    :math:`\sqrt{r_{ij}^2 + \epsilon}` (``index_mapping`` ``[2, E]``),
    ``"cos_angle"`` :math:`\cos\theta_{ijk}` or ``"raw_angle"``
    :math:`\theta_{ijk}` (``[3, E]``), ``"torsion"`` :math:`\phi_{ijkl}`
    (``[4, E]``). If ``PBC``, the other atoms are taken at their periodic
    images nearest to :math:`i` (:func:`~.utils.nearest_image`)."""
    graph = interaction_graph(mapping_batch_ptr, offs, mask, PBC)
    _, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    _, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    xj, yj, zj = nearest_image(
        xj, yj, zj, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC
    )
    dx, dy, dz = xi - xj, yi - yj, zi - zj
    if COORDINATE == "distance":
        q = tl.sqrt(dx * dx + dy * dy + dz * dz)
    elif COORDINATE == "safe_distance":
        q = tl.sqrt(dx * dx + dy * dy + dz * dz + eps)
    else:
        _, xk, yk, zk = load_atom(pos_ptr, index_mapping_ptr, 2, offs, mask, E)
        xk, yk, zk = nearest_image(
            xk, yk, zk, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC
        )
        if COORDINATE == "cos_angle":
            q = cos_angle(xi, yi, zi, xj, yj, zj, xk, yk, zk)
        elif COORDINATE == "raw_angle":
            q = raw_angle(xi, yi, zi, xj, yj, zj, xk, yk, zk)
        else:
            _, xl, yl, zl = load_atom(
                pos_ptr, index_mapping_ptr, 3, offs, mask, E
            )
            xl, yl, zl = nearest_image(
                xl, yl, zl, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC
            )
            q = torsion(xi, yi, zi, xj, yj, zj, xk, yk, zk, xl, yl, zl)
    return q


@triton.jit
def add_coordinate_gradient(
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
    COORDINATE: tl.constexpr,
    PBC: tl.constexpr,
    eps=0.0,
):
    r""":math:`\nabla_{\mathbf{r}_a} \mathrel{+}= s\,\partial q/\partial
    \mathbf{r}_a` for every atom :math:`a` of the coordinate :math:`q`
    (:func:`coordinate`)."""
    graph = interaction_graph(mapping_batch_ptr, offs, mask, PBC)
    i, xi, yi, zi = load_atom(pos_ptr, index_mapping_ptr, 0, offs, mask, E)
    j, xj, yj, zj = load_atom(pos_ptr, index_mapping_ptr, 1, offs, mask, E)
    xj, yj, zj = nearest_image(
        xj, yj, zj, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC
    )
    dx, dy, dz = xi - xj, yi - yj, zi - zj
    if COORDINATE == "distance" or COORDINATE == "safe_distance":
        q = tl.sqrt(dx * dx + dy * dy + dz * dz + eps)
        s = s / tl.maximum(q, 1e-12)
        add_gradient(grad_pos_ptr, i, s * dx, s * dy, s * dz, mask)
        add_gradient(grad_pos_ptr, j, -s * dx, -s * dy, -s * dz, mask)
    else:
        k, xk, yk, zk = load_atom(pos_ptr, index_mapping_ptr, 2, offs, mask, E)
        xk, yk, zk = nearest_image(
            xk, yk, zk, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC
        )
        if COORDINATE == "torsion":
            l, xl, yl, zl = load_atom(
                pos_ptr, index_mapping_ptr, 3, offs, mask, E
            )
            xl, yl, zl = nearest_image(
                xl, yl, zl, xi, yi, zi, graph, cell_ptr, pbc_ptr, PBC
            )
            _, gix, giy, giz, gjx, gjy, gjz, gkx, gky, gkz, glx, gly, glz = (
                torsion_grad(xi, yi, zi, xj, yj, zj, xk, yk, zk, xl, yl, zl)
            )
            add_gradient(grad_pos_ptr, l, s * glx, s * gly, s * glz, mask)
        else:
            if COORDINATE == "cos_angle":
                _, gix, giy, giz, gkx, gky, gkz = cos_angle_grad(
                    xi, yi, zi, xj, yj, zj, xk, yk, zk
                )
            else:
                _, gix, giy, giz, gkx, gky, gkz = raw_angle_grad(
                    xi, yi, zi, xj, yj, zj, xk, yk, zk
                )
            gjx, gjy, gjz = -gix - gkx, -giy - gky, -giz - gkz
        add_gradient(grad_pos_ptr, i, s * gix, s * giy, s * giz, mask)
        add_gradient(grad_pos_ptr, j, s * gjx, s * gjy, s * gjz, mask)
        add_gradient(grad_pos_ptr, k, s * gkx, s * gky, s * gkz, mask)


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
