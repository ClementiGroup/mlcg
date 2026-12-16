"""
Device functions for the kernels that walk the row of a bead in the
destination CSR ``(row_ptr, col)`` of a neighbour list and recompute the
pair geometry from the positions: one program per bead ``i``, a loop over
blocks of its row::

    i = tl.program_id(0).to(tl.int64)
    start, end = row_bounds(row_ptr, i)
    for first in range(start, end, BLOCK):
        e = first + tl.arange(0, BLOCK)
        j, dx, dy, dz, d, in_row = neighbor_block(
            pos_ptr, col_ptr, batch_ptr, cell_ptr, pbc_ptr, i, e, end, PBC
        )
        # the kernel's own formula and cutoff on the pairs ``in_row``

The periodic cell is handled here, once
(:func:`~mlcg.nn.kernels.pbc.minimum_image`). On a *symmetric* list
(``j in N(i)`` iff ``i in N(j)``) a backward kernel gathers the gradient of
bead ``i`` over its own row: no atomic adds.
"""

from ._triton import tl, triton
from .pbc import minimum_image


@triton.jit
def row_bounds(row_ptr, i):
    """First and one-past-last edge of the row of bead ``i``, in the dtype
    of ``row_ptr``."""
    return tl.load(row_ptr + i), tl.load(row_ptr + i + 1)


@triton.jit
def neighbor_block(
    pos_ptr, col_ptr, batch_ptr, cell_ptr, pbc_ptr, i, e, end, PBC: tl.constexpr
):
    r"""The neighbours :math:`j` of bead :math:`i` at the edges ``e`` of its
    row ending at ``end``: :math:`\mathbf{r}_i - \mathbf{r}_j` in float32
    (minimum image in the cell of the graph of :math:`i` if ``PBC``,
    ``batch`` being read only then), its length :math:`d` and which edges
    are in the row."""
    in_row = e < end
    j = tl.load(col_ptr + e, mask=in_row, other=0).to(tl.int64)
    dx = tl.load(pos_ptr + 3 * i) - tl.load(
        pos_ptr + 3 * j, mask=in_row, other=0.0
    )
    dy = tl.load(pos_ptr + 3 * i + 1) - tl.load(
        pos_ptr + 3 * j + 1, mask=in_row, other=0.0
    )
    dz = tl.load(pos_ptr + 3 * i + 2) - tl.load(
        pos_ptr + 3 * j + 2, mask=in_row, other=0.0
    )
    dx, dy, dz = dx.to(tl.float32), dy.to(tl.float32), dz.to(tl.float32)
    if PBC:
        graph = tl.load(batch_ptr + i)
        dx, dy, dz = minimum_image(dx, dy, dz, cell_ptr, pbc_ptr, graph)
    return j, dx, dy, dz, tl.sqrt(dx * dx + dy * dy + dz * dz), in_row
