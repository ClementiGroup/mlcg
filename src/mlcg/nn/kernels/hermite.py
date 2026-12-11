"""
Uniform cubic Hermite tables of smooth vector functions of one scalar.

A table has shape ``[num_knots, 3, F]``: row ``k`` holds the value,
``spacing * derivative`` and the difference to the next value
``v_{k+1} - v_k`` at knot ``x_k = k * spacing``, so the segment
``[x_k, x_{k+1}]`` is the contiguous block ``table[k:k+2]``. The difference
is computed in float64 before the table is rounded to float32: taking it
from two float32 values would add ``eps * |v|`` to every interpolated slope,
an error that grows as ``1 / spacing``.
"""

import math
from typing import Callable, Optional, Sequence, Tuple

import torch
from ._triton import tl, triton

FIRST_NUM_KNOTS = 2048
MAX_NUM_KNOTS = 16384


def _aligned_num_knots(
    upper: float, num_knots: int, breakpoints: Sequence[float] = ()
) -> int:
    """The smallest knot count in ``[num_knots, 2 num_knots)`` whose uniform
    grid over ``[0, upper]`` puts every breakpoint within 0.1% of a spacing
    from a knot (the closest one found otherwise): no segment then
    straddles a point where the function is not smooth."""
    points = [b / upper for b in breakpoints if 0 < b < upper]

    def misalignment(knots):
        n = knots - 1
        return max((abs(x * n - round(x * n)) for x in points), default=0.0)

    candidates = range(num_knots, 2 * num_knots)
    good = [k for k in candidates if misalignment(k) <= 1e-3]
    return good[0] if good else min(candidates, key=misalignment)


def _hermite_table(
    fn: Callable, upper: float, num_knots: int, device
) -> torch.Tensor:
    """Tabulate ``fn: [n] -> [n, F]`` on ``num_knots`` uniform knots over
    ``[0, upper]``. ``fn`` is evaluated in float64 and differentiated with
    forward-mode AD; the table is returned in float32.

    ``torch.func.jvp(fn, (x,), (ones,))`` returns ``fn(x)`` and the Jacobian
    of ``fn`` times a vector of ones in one forward pass. ``fn`` acts point
    by point (row ``i`` of the output depends only on ``x_i``), so the
    Jacobian is diagonal in the points and this product is
    ``fn'_f(x_i)`` for every knot and feature at once. Reverse mode would
    need one backward pass per feature."""
    knots = torch.linspace(
        0.0, upper, num_knots, dtype=torch.float64, device=device
    )
    value, slope = torch.func.jvp(fn, (knots,), (torch.ones_like(knots),))
    spacing = upper / (num_knots - 1)
    step = torch.zeros_like(value)
    step[:-1] = value[1:] - value[:-1]
    table = torch.stack([value, spacing * slope, step], dim=1)
    return table.float().contiguous()


def _relative_error(fn: Callable, table: torch.Tensor, upper: float) -> float:
    """Largest error of the interpolated value and derivative at the
    segment midpoints (where it peaks), each channel relative to its own
    ``max |fn|`` and ``max |fn'|`` (a channel much smaller than the largest
    one counts too), floored at the float32 resolution of the largest
    channel's: a channel below it is zero in float32 (e.g. a saturated
    unit), and a constant one has no slope.

    At the midpoint ``t = 1/2`` of a segment the cubic Hermite basis
    functions are ``h00 = h01 = 1/2``, ``h10 = 1/8``, ``h11 = -1/8``, so the
    interpolated value is ``v0 + dv / 2 + (m0 - m1) / 8``. Their derivatives
    are ``h00' = -3/2``, ``h01' = 3/2``, ``h10' = h11' = -1/4``, so the
    interpolated derivative is ``(3 dv / 2 - (m0 + m1) / 4) / spacing``
    (the table stores the slopes ``m`` multiplied by ``spacing``). Both are
    compared with ``fn`` and ``fn'`` from :func:`torch.func.jvp` (see
    ``_hermite_table``)."""
    num_knots = table.shape[0]
    spacing = upper / (num_knots - 1)
    mid = torch.arange(num_knots - 1, dtype=torch.float64, device=table.device)
    mid = (mid + 0.5) * spacing
    value, slope = torch.func.jvp(fn, (mid,), (torch.ones_like(mid),))
    v0, m0, dv = (table[:-1, c].double() for c in range(3))
    m1 = table[1:, 1].double()
    approx_value = v0 + 0.5 * dv + 0.125 * (m0 - m1)
    approx_slope = (1.5 * dv - 0.25 * (m0 + m1)) / spacing
    return max(_relative(approx_value, value), _relative(approx_slope, slope))


def _relative(approx, exact):
    scale = exact.abs().amax(0)
    scale = scale.clamp_min(torch.finfo(torch.float32).eps * scale.max())
    return float(((approx - exact).abs().amax(0) / scale).max())


def tabulate(
    fn: Callable,
    upper: float,
    tolerance: float,
    device,
    num_knots: Optional[int] = None,
    breakpoints: Sequence[float] = (),
) -> Tuple[torch.Tensor, float]:
    """Table of ``fn: [n] -> [n, F]`` over ``[0, upper]``
    (``_hermite_table``) and its error (``_relative_error``).
    It uses ``num_knots`` knots, or, if ``None``, the smallest power of
    two meeting ``tolerance``: the next size is predicted from the O(h^4)
    error and then verified, from ``FIRST_NUM_KNOTS`` up to
    ``MAX_NUM_KNOTS``. Each count grows by up to 2x to put knots on
    ``breakpoints`` (``_aligned_num_knots``). Raises ``ValueError`` if
    the error exceeds ``tolerance`` (e.g. a function that is not smooth)."""

    def table_on(knots):
        knots = _aligned_num_knots(upper, knots, breakpoints)
        table = _hermite_table(fn, upper, knots, device)
        return table, _relative_error(fn, table, upper)

    knots = num_knots or FIRST_NUM_KNOTS
    with torch.no_grad():
        table, error = table_on(knots)
        while num_knots is None and error > tolerance and knots < MAX_NUM_KNOTS:
            predicted = knots * (error / tolerance) ** 0.25
            knots = min(MAX_NUM_KNOTS, 1 << math.ceil(math.log2(predicted)))
            previous = error
            table, error = table_on(knots)
            if error >= previous:  # at the float32 floor: more knots won't help
                break
    if error > tolerance:
        raise ValueError(
            f"Filter table error {error:.2e} exceeds {tolerance:.0e} "
            f"with {knots} knots"
        )
    return table, error


@triton.jit
def locate_knot(x, upper, num_knots):
    """Segment index and local coordinate ``t`` in [0, 1] of ``x`` in
    ``[0, upper]``."""
    s = x * (num_knots - 1) / upper
    k = tl.minimum(s.to(tl.int32), num_knots - 2)
    return k, s - k


@triton.jit
def load_hermite_segment(table_ptr, k, f, mask, F: tl.constexpr):
    """Value ``v0``, slopes ``m0, m1`` and value difference ``dv`` of
    segments ``k`` [BLOCK_E] at features ``f`` [BLOCK_F], as [BLOCK_E,
    BLOCK_F] tiles."""
    row = k.to(tl.int64)[:, None] * (3 * F) + f[None, :]
    v0 = tl.load(table_ptr + row, mask=mask, other=0.0)
    m0 = tl.load(table_ptr + row + F, mask=mask, other=0.0)
    dv = tl.load(table_ptr + row + 2 * F, mask=mask, other=0.0)
    m1 = tl.load(table_ptr + row + 4 * F, mask=mask, other=0.0)
    return v0, m0, dv, m1


@triton.jit
def hermite_value(t, v0, m0, dv, m1):
    t2 = t * t
    t3 = t2 * t
    w1 = 3.0 * t2 - 2.0 * t3
    return v0 + w1 * dv + (t3 - 2.0 * t2 + t) * m0 + (t3 - t2) * m1


@triton.jit
def hermite_slope(t, v0, m0, dv, m1):
    """``spacing * d/dx`` of :func:`hermite_value`."""
    t2 = t * t
    return (
        6.0 * (t - t2) * dv
        + (3.0 * t2 - 4.0 * t + 1.0) * m0
        + (3.0 * t2 - 2.0 * t) * m1
    )
