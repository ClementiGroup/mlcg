import pytest
import torch

from mlcg.nn.kernels.hermite import tabulate

UPPER = 5.0


def wide_and_small(d):
    """A channel 1000x smaller and 4x sharper than the other."""
    return torch.stack([torch.sin(d), 1e-3 * torch.sin(4 * d)], dim=-1)


def test_error_is_relative_to_each_channel():
    table, error = tabulate(wide_and_small, UPPER, 1.0, "cpu", 64)
    _, wide = tabulate(lambda d: torch.sin(d)[:, None], UPPER, 1.0, "cpu", 64)
    assert table.shape == (64, 3, 2) and table.dtype == torch.float32
    assert error > 100 * wide


def test_adaptive_knots_are_the_fewest_power_of_two():
    def sharp(d):
        return torch.sin(80 * d)[:, None]

    table, error = tabulate(sharp, UPPER, 1e-6, "cpu")
    knots = table.shape[0]
    assert knots > 2048 and knots & (knots - 1) == 0 and error <= 1e-6
    with pytest.raises(ValueError, match="Filter table error"):
        tabulate(sharp, UPPER, 1e-6, "cpu", knots // 2)


def test_knots_land_on_breakpoints():
    table, _ = tabulate(wide_and_small, UPPER, 1.0, "cpu", 64, [1.3])
    spacing = UPPER / (table.shape[0] - 1)
    assert abs(1.3 / spacing - round(1.3 / spacing)) < 1e-3


def test_non_smooth_function_raises():
    with pytest.raises(ValueError, match="Filter table error"):
        tabulate(lambda d: (d - 1.3).abs()[:, None], UPPER, 1e-5, "cpu")
