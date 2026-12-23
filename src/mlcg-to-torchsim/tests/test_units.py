"""MLCG simulation parameters as arguments of ``torch_sim.integrate``."""

import functools
import warnings
from typing import Any, Callable, Dict, List

import pytest
import torch
import torch_sim as ts
from torch_sim.integrators.nvt import nvt_langevin_init, nvt_langevin_step
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState
from torch_sim.units import MetalUnits

from mlcg_to_torchsim import integrate_arguments

N_SYSTEMS = 3
BETAS = [1.0, 1.6774, 4.0]


class ZeroModel(ModelInterface):
    """No energy and no forces: the integrator only has to run."""

    def __init__(self, device: str, dtype: torch.dtype):
        super().__init__()
        self._device = torch.device(device)
        self._dtype = dtype
        self._compute_stress = False
        self._compute_forces = True

    def forward(self, state: SimState, **kwargs):
        return {
            "energy": torch.zeros(
                state.n_systems, device=state.device, dtype=state.dtype
            ),
            "forces": torch.zeros_like(state.positions),
        }


def small_state(device: str, dtype: torch.dtype) -> SimState:
    """``N_SYSTEMS`` free systems of two atoms."""
    n_atoms = 2 * N_SYSTEMS
    return SimState(
        positions=torch.arange(
            3.0 * n_atoms, device=device, dtype=dtype
        ).reshape(n_atoms, 3),
        masses=torch.full((n_atoms,), 12.0, device=device, dtype=dtype),
        cell=torch.zeros((N_SYSTEMS, 3, 3), device=device, dtype=dtype),
        pbc=False,
        atomic_numbers=torch.ones(n_atoms, device=device, dtype=torch.int),
        system_idx=torch.arange(N_SYSTEMS, device=device).repeat_interleave(2),
    )


def recording(function: Callable, calls: List[Dict[str, Any]]) -> Callable:
    """``function``, with the same signature and annotations, noting the
    keyword arguments of every call in ``calls``."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        calls.append(kwargs)
        return function(*args, **kwargs)

    return wrapper


def assert_rounding_only(actual: torch.Tensor, expected, dtype: torch.dtype):
    """``actual`` is ``expected``, given in double precision, to within two
    units in the last place of ``dtype``."""
    assert actual.dtype == dtype
    expected = torch.as_tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(
        actual.detach().cpu(),
        expected.to(dtype).broadcast_to(actual.shape),
        rtol=2 * torch.finfo(dtype).eps,
        atol=0.0,
    )


# MetalUnits.time is 98.22695 and MetalUnits.temperature is 8.617330e-5 eV/K,
# so that by hand:
#   0.005 / 98.22695 = 5.090253e-5      1 / (1 * 8.617330e-5) = 11604.52
#   0.004 / 98.22695 = 4.072202e-5      11604.52 / 1.6774 = 6918.160
#   1.0 * 98.22695 = 98.22695           0.1 * 98.22695 = 9.822695
# and for the per-replica test, 11604.52 / 4 = 2901.131.
@pytest.mark.parametrize(
    ("dt", "beta", "friction", "timestep", "temperature", "gamma"),
    [
        (0.005, 1.0, 1.0, 5.090253e-5, 11604.52, 98.22695),
        (0.004, 1.6774, 0.1, 4.072202e-5, 6918.160, 9.822695),
    ],
)
def test_hand_calculation(dt, beta, friction, timestep, temperature, gamma):
    arguments = integrate_arguments(dt=dt, beta=beta, friction=friction)
    assert arguments.keys() == {"timestep", "temperature", "gamma"}
    assert arguments["timestep"] == pytest.approx(timestep, rel=1e-6)
    assert arguments["temperature"] == pytest.approx(temperature, rel=1e-6)
    assert arguments["gamma"] == pytest.approx(gamma, rel=1e-6)


def test_without_friction_there_is_no_gamma():
    arguments = integrate_arguments(dt=0.005, beta=1.0)
    assert arguments.keys() == {"timestep", "temperature"}


def test_factors_give_the_mlcg_quantities_back(dtype):
    """Multiplied by the factors of ``torch_sim.integrate``, in the precision
    of the state as it does, the arguments are ``dt``, ``1 / beta`` and
    ``friction`` again."""
    generator = torch.Generator().manual_seed(0)
    # log-uniform between 1e-4 and 1e2
    samples = 10 ** (
        6 * torch.rand((200, 3), generator=generator, dtype=torch.float64) - 4
    )
    for dt, beta, friction in samples.tolist():
        arguments = integrate_arguments(dt=dt, beta=beta, friction=friction)

        def applied(name, factor):
            return torch.as_tensor(arguments[name], dtype=dtype) * factor

        assert_rounding_only(applied("timestep", MetalUnits.time), dt, dtype)
        assert_rounding_only(
            applied("temperature", MetalUnits.temperature), 1 / beta, dtype
        )
        assert_rounding_only(
            applied("gamma", 1 / MetalUnits.time), friction, dtype
        )


@pytest.mark.parametrize("n_steps", [0, 1, N_SYSTEMS, 7])
@pytest.mark.parametrize("beta_form", [list, tuple, torch.tensor])
def test_per_replica_temperature_shape(n_steps, beta_form):
    arguments = integrate_arguments(
        dt=0.005, beta=beta_form(BETAS), friction=1.0, n_steps=n_steps
    )
    temperature = arguments["temperature"]
    # torch_sim.integrate wants one row even to run no step
    assert temperature.shape == (max(n_steps, 1), N_SYSTEMS)
    assert temperature.dtype == torch.float64
    by_hand = torch.tensor([11604.52, 6918.160, 2901.131], dtype=torch.float64)
    torch.testing.assert_close(
        temperature, by_hand.expand_as(temperature), rtol=1e-6, atol=0.0
    )
    assert isinstance(arguments["timestep"], float)
    assert isinstance(arguments["gamma"], float)


def test_per_replica_beta_without_n_steps_raises():
    with pytest.raises(ValueError, match="n_steps is required"):
        integrate_arguments(dt=0.005, beta=BETAS, friction=1.0)


@pytest.mark.parametrize(
    "invalid",
    [
        {"dt": 0.0},
        {"dt": float("nan")},
        {"beta": 0.0},
        {"beta": [1.0, -1.0, 2.0]},
        {"beta": float("inf")},
        {"beta": []},
        {"beta": [[1.0, 2.0, 3.0]]},
        {"friction": -1.0},
        {"beta": BETAS, "n_steps": -1},
    ],
    ids=str,
)
def test_invalid_values_raise(invalid):
    arguments = {"dt": 0.005, "beta": 1.0, "friction": 1.0, "n_steps": 5}
    with pytest.raises(ValueError):
        integrate_arguments(**{**arguments, **invalid})


@pytest.mark.parametrize("n_steps", [0, N_SYSTEMS, 7])
@pytest.mark.parametrize("beta", [1.6774, BETAS], ids=["shared", "per-replica"])
def test_integrate_steps_with_the_mlcg_quantities(device, dtype, beta, n_steps):
    """Through ``torch_sim.integrate`` itself: the Langevin step function is
    called with MLCG's ``dt``, ``1 / beta`` and ``friction``, and a
    temperature per replica is understood as such, without a warning, also
    when there are as many steps as systems."""
    dt, friction = 0.004, 0.1
    init_calls, step_calls = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ts.integrate(
            small_state(device, dtype),
            ZeroModel(device, dtype),
            integrator=(
                recording(nvt_langevin_init, init_calls),
                recording(nvt_langevin_step, step_calls),
            ),
            n_steps=n_steps,
            **integrate_arguments(
                dt=dt, beta=beta, friction=friction, n_steps=n_steps
            ),
        )

    kT = 1.0 / torch.as_tensor(beta, dtype=torch.float64)
    assert len(init_calls) == 1
    assert init_calls[0]["kT"].shape == kT.shape
    assert_rounding_only(init_calls[0]["kT"], kT, dtype)
    assert len(step_calls) == n_steps
    for call in step_calls:
        assert call["kT"].shape == kT.shape
        assert_rounding_only(call["kT"], kT, dtype)
        assert_rounding_only(call["dt"], dt, dtype)
        assert_rounding_only(call["gamma"], friction, dtype)
