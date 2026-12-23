# Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""Trajectories of torch-sim with an ``MLCGModel`` against plain MLCG (E2 to
E5, E9 and E10 of the plan), and the behaviour of the runners."""

from copy import deepcopy
from typing import Dict

import pytest
import torch
import torch_sim as ts
from torch_sim.recording import every, in_memory, per_atom, per_system, to_file

from mlcg.data._keys import (
    ENERGY_KEY,
    FORCE_KEY,
    MASS_KEY,
    POSITIONS_KEY,
    VELOCITY_KEY,
)
from mlcg.simulation.base import _Simulation
from mlcg_to_torchsim import (
    MLCGModel,
    atomic_data_to_state,
    integrate_arguments,
    run_langevin,
    run_nve,
)

DT, FRICTION, SEED = 0.005, 1.0, 7
# MLCG rounds `beta` to float32 even in a float64 run, which torch-sim does
# not: values that float32 holds exactly give both the same temperature
# (see `test_mlcg_rounds_beta`)
BETAS = {"shared": 1.25, "per-replica": [0.5, 0.75, 1.0, 1.6875, 4.0]}
QUANTITIES = ("positions", "velocities", "forces", "energy")


@pytest.fixture(params=BETAS)
def beta(request):
    """One temperature for all replicas, or one for each (E5)."""
    return BETAS[request.param]


def recorder():
    """Keeps every step of a run in memory."""
    return in_memory(
        every(
            1,
            per_atom(lambda state: state.positions, name="positions"),
            per_atom(lambda state: state.velocities, name="velocities"),
            per_atom(lambda state: state.forces, name="forces"),
            per_system(lambda state: state.energy, name="energy"),
        )
    )


def frames(log) -> Dict[str, torch.Tensor]:
    """The recorded steps in the layout of ``mlcg_langevin_steps``, without
    the initial state, which MLCG does not save."""
    result = {}
    for name in QUANTITIES:
        replicas = []
        for samples in log.results:
            steps, values = samples[name]
            assert list(steps) == list(range(len(steps)))
            replicas.append(torch.as_tensor(values)[1:].cpu())
        # [n_steps, n_atoms, 3] or [n_steps, 1] of each replica
        shape = (-1, 1) if name == "energy" else (len(replicas[0]), -1, 3)
        result[name] = torch.cat([r.reshape(shape) for r in replicas], dim=1)
    return result


def torchsim_steps(
    wrapper, configurations, *, beta, n_steps, dt=DT, friction=FRICTION
) -> Dict[str, torch.Tensor]:
    """Langevin dynamics with torch-sim's step function itself, which takes
    MLCG's parameters without a unit conversion."""
    kT = 1.0 / torch.as_tensor(beta, dtype=torch.float64)
    state = atomic_data_to_state(
        configurations, device=wrapper.device, dtype=wrapper.dtype
    )
    state.rng = SEED
    state = ts.nvt_langevin_init(state, wrapper, kT=kT)
    steps = {name: [] for name in QUANTITIES}
    for _ in range(n_steps):
        state = ts.nvt_langevin_step(
            state, wrapper, dt=dt, kT=kT, gamma=friction
        )
        for name in QUANTITIES:
            steps[name].append(getattr(state, name).cpu().clone())
    return {name: torch.stack(values) for name, values in steps.items()}


def assert_trajectories_close(actual, expected, **tolerance) -> None:
    for name in QUANTITIES:
        torch.testing.assert_close(
            actual[name],
            expected[name],
            **tolerance,
            msg=lambda text, name=name: f"{name}: {text}",
        )


def assert_moved(trajectory, configurations) -> None:
    """The run went somewhere, so that agreement means something."""
    start = torch.cat([data[POSITIONS_KEY] for data in configurations])
    moved = (trajectory["positions"][-1].double() - start).abs().max()
    assert moved > 0.05


def test_steps_match_mlcg(system, device, beta, mlcg_langevin_steps):
    """E2 and E5 in float64: every step of the trajectory is MLCG's."""
    model, configurations = system
    dtype, n_steps = torch.float64, 50
    expected = mlcg_langevin_steps(
        model,
        configurations,
        beta=beta,
        dt=DT,
        friction=FRICTION,
        n_steps=n_steps,
        seed=SEED,
        device=device,
        dtype=dtype,
    )
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, dtype=dtype
    )
    actual = torchsim_steps(
        wrapper, configurations, beta=beta, n_steps=n_steps
    )
    assert_moved(expected, configurations)
    assert_trajectories_close(actual, expected, rtol=1e-11, atol=1e-11)


def test_mlcg_rounds_beta(prior_system, mlcg_langevin_steps):
    """Why ``BETAS`` are what they are: for another ``beta`` the float64
    trajectory is MLCG's at the float32 value of it. If this fails MLCG
    keeps the precision, and any ``beta`` can be compared."""
    model, configurations = prior_system
    beta = 1.6774
    expected = mlcg_langevin_steps(
        model,
        configurations,
        beta=beta,
        dt=DT,
        friction=FRICTION,
        n_steps=20,
        seed=SEED,
        device="cpu",
        dtype=torch.float64,
    )
    wrapper = MLCGModel.from_configurations(
        model, configurations, dtype=torch.float64
    )
    rounded = torch.tensor(beta, dtype=torch.float32).item()
    actual = torchsim_steps(wrapper, configurations, beta=rounded, n_steps=20)
    assert_trajectories_close(actual, expected, rtol=1e-11, atol=1e-11)
    exact = torchsim_steps(wrapper, configurations, beta=beta, n_steps=20)
    difference = (exact["positions"] - expected["positions"]).abs().max()
    assert 1e-11 < difference < 1e-8


def test_steps_match_mlcg_in_single_precision(
    system, device, beta, mlcg_langevin_steps
):
    """E3 and E5 in float32."""
    model, configurations = system
    dtype, n_steps = torch.float32, 20
    expected = mlcg_langevin_steps(
        model,
        configurations,
        beta=beta,
        dt=DT,
        friction=FRICTION,
        n_steps=n_steps,
        seed=SEED,
        device=device,
        dtype=dtype,
    )
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, dtype=dtype
    )
    actual = torchsim_steps(
        wrapper, configurations, beta=beta, n_steps=n_steps
    )
    for name in ("positions", "velocities"):
        torch.testing.assert_close(
            actual[name], expected[name], rtol=0.0, atol=1e-5
        )


def test_run_langevin_matches_simulate(
    system, device, beta, mlcg_langevin_simulate
):
    """E2 and E4 with the two functions a user calls: ``run_langevin``
    and ``LangevinSimulation.simulate``. MLCG saves in float32."""
    model, configurations = system
    dtype, n_steps = torch.float64, 50
    expected = mlcg_langevin_simulate(
        model,
        configurations,
        beta=beta,
        dt=DT,
        friction=FRICTION,
        n_steps=n_steps,
        seed=SEED,
        device=device,
        dtype=dtype,
    )
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, dtype=dtype
    )
    log = recorder()
    run_langevin(
        wrapper,
        configurations,
        dt=DT,
        beta=beta,
        friction=FRICTION,
        n_steps=n_steps,
        seed=SEED,
        trajectory=log,
    )
    actual = {name: value.float() for name, value in frames(log).items()}
    assert_moved(expected, configurations)
    # one unit in the last place: a value may round to either neighbour
    assert_trajectories_close(actual, expected, rtol=2e-7, atol=1e-9)


def test_run_langevin_matches_the_step_function(
    prior_system, device, dtype, beta
):
    """E4: the unit conversion of ``torch_sim.integrate`` costs rounding
    only."""
    model, configurations = prior_system
    n_steps = 20 if dtype == torch.float32 else 50
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, dtype=dtype
    )
    expected = torchsim_steps(
        wrapper, configurations, beta=beta, n_steps=n_steps
    )
    log = recorder()
    final = run_langevin(
        wrapper,
        configurations,
        dt=DT,
        beta=beta,
        friction=FRICTION,
        n_steps=n_steps,
        seed=SEED,
        trajectory=log,
    )
    tolerance = 1e-9 if dtype == torch.float64 else 1e-5
    for name in ("positions", "velocities"):
        torch.testing.assert_close(
            frames(log)[name], expected[name], rtol=tolerance, atol=tolerance
        )
        torch.testing.assert_close(
            getattr(final, name).cpu(), frames(log)[name][-1], rtol=0, atol=0
        )


def velocity_verlet(model, configurations, *, dt, n_steps):
    """Velocity Verlet with the plain MLCG model, from velocities without
    centre-of-mass motion, in float64 on the CPU."""
    model = deepcopy(model).double()
    data = _Simulation.collate(deepcopy(configurations))
    masses = data[MASS_KEY][:, None]
    n_replicas = len(configurations)

    def forces_and_energy():
        data.out = {}
        out = model(data).out
        data[POSITIONS_KEY] = data[POSITIONS_KEY].detach()
        return out[FORCE_KEY].detach(), out[ENERGY_KEY].detach()

    velocities = data[VELOCITY_KEY].reshape(n_replicas, -1, 3)
    weights = masses.reshape(n_replicas, -1, 1)
    drift = (weights * velocities).sum(1, keepdim=True) / weights.sum(
        1, keepdim=True
    )
    velocities = (velocities - drift).reshape(-1, 3)
    forces, _ = forces_and_energy()
    steps = {name: [] for name in QUANTITIES}
    for _ in range(n_steps):
        velocities = velocities + 0.5 * dt * forces / masses
        data[POSITIONS_KEY] = data[POSITIONS_KEY] + dt * velocities
        forces, energy = forces_and_energy()
        velocities = velocities + 0.5 * dt * forces / masses
        for name, value in (
            ("positions", data[POSITIONS_KEY]),
            ("velocities", velocities),
            ("forces", forces),
            ("energy", energy),
        ):
            steps[name].append(value.clone())
    return {name: torch.stack(values) for name, values in steps.items()}


def nve_frames(system, device, *, dt, n_steps):
    model, configurations = system
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, dtype=torch.float64
    )
    log = recorder()
    run_nve(
        wrapper,
        configurations,
        dt=dt,
        beta=1.0,
        n_steps=n_steps,
        trajectory=log,
    )
    return frames(log)


def test_run_nve_is_velocity_verlet(system, device):
    """E9: the trajectory is that of a velocity Verlet written here."""
    n_steps = 50
    actual = nve_frames(system, device, dt=DT, n_steps=n_steps)
    expected = velocity_verlet(*system, dt=DT, n_steps=n_steps)
    assert_moved(expected, system[1])
    assert_trajectories_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_run_nve_conserves_the_energy(prior_system):
    """E9: the error of the total energy is the integrator's, so it falls
    with the square of the timestep; the potential energy alone changes much
    more."""
    masses = torch.cat([data[MASS_KEY] for data in prior_system[1]])
    n_replicas = len(prior_system[1])

    def run(dt, n_steps):
        steps = nve_frames(prior_system, "cpu", dt=dt, n_steps=n_steps)
        kinetic = 0.5 * masses[:, None] * steps["velocities"] ** 2
        kinetic = kinetic.reshape(n_steps, n_replicas, -1).sum(-1)
        total = steps["energy"] + kinetic
        return total.std(0).max(), steps["energy"].std(0).min()

    error, change = run(DT, 200)
    half_error, _ = run(DT / 2, 400)
    assert error < 0.02 * change
    assert 3.0 < error / half_error < 5.0


def test_sampled_momenta_have_the_temperature_of_beta(prior_system):
    """E10: without velocities the momenta are sampled at ``1 / beta`` of
    each replica, in MLCG's units."""
    model, configurations = prior_system
    for configuration in configurations:
        del configuration[VELOCITY_KEY]
    betas = BETAS["per-replica"]
    wrapper = MLCGModel.from_configurations(
        model, configurations, dtype=torch.float64
    )
    masses = torch.cat([data[MASS_KEY] for data in configurations])[:, None]
    samples = []
    for seed in range(100):
        state = run_langevin(
            wrapper,
            configurations,
            dt=DT,
            beta=betas,
            friction=FRICTION,
            n_steps=0,
            seed=seed,
        )
        samples.append(state.momenta**2 / masses)
    # 100 * 30 samples of kT for each replica: a standard error of 2.6 %
    kT = torch.stack(samples).reshape(100, len(betas), -1).mean((0, 2))
    torch.testing.assert_close(
        kT * torch.tensor(betas, dtype=torch.float64),
        torch.ones(len(betas), dtype=torch.float64),
        rtol=0.1,
        atol=0.0,
    )


def langevin(wrapper, configurations, n_steps, **kwargs):
    return run_langevin(
        wrapper,
        configurations,
        dt=DT,
        beta=1.0,
        friction=FRICTION,
        n_steps=n_steps,
        **kwargs,
    )


@pytest.fixture
def wrapper(prior_system):
    return MLCGModel.from_configurations(*prior_system, dtype=torch.float64)


def test_seed(prior_system, wrapper):
    """The seed decides the noise and the sampled momenta, and nothing of
    it is left on the state it was given."""
    configurations = prior_system[1]
    for configuration in configurations:
        del configuration[VELOCITY_KEY]
    state = atomic_data_to_state(configurations, dtype=torch.float64)
    state.rng = 1
    stream = state.rng.get_state()
    positions = state.positions.clone()

    first = langevin(wrapper, state, 5, seed=SEED)
    assert torch.equal(state.rng.get_state(), stream)
    assert torch.equal(state.positions, positions)
    again = langevin(wrapper, configurations, 5, seed=SEED)
    other = langevin(wrapper, configurations, 5, seed=SEED + 1)
    for name in ("positions", "momenta"):
        assert torch.equal(getattr(first, name), getattr(again, name))
        assert not torch.equal(getattr(first, name), getattr(other, name))


def test_two_runs_continue_as_one(prior_system, wrapper):
    configurations = prior_system[1]
    whole = langevin(wrapper, configurations, 20, seed=SEED)
    half = langevin(wrapper, configurations, 10, seed=SEED)
    resumed = langevin(wrapper, half, 10)
    assert torch.equal(resumed.positions, whole.positions)
    assert torch.equal(resumed.momenta, whole.momenta)


def test_state_of_another_precision_is_converted(prior_system, wrapper):
    state = atomic_data_to_state(prior_system[1], dtype=torch.float32)
    final = langevin(wrapper, state, 1, seed=SEED)
    assert final.dtype == torch.float64
    assert state.dtype == torch.float32


def test_state_of_another_system_leaves_the_files(
    prior_system, wrapper, tmp_path
):
    """A state the model does not fit is refused before the trajectory
    files of an earlier run are overwritten."""
    files = [tmp_path / f"{index}.h5" for index in range(4)]
    for file in files:
        file.write_bytes(b"an earlier run")
    trajectory = to_file(files, every(1, ts.recording.quantities.temperature))
    with pytest.raises(ValueError, match="expected 5 replicas"):
        langevin(wrapper, prior_system[1][:-1], 1, trajectory=trajectory)
    assert all(file.read_bytes() == b"an earlier run" for file in files)


def test_autobatching_is_refused(prior_system, wrapper):
    """The topology is fixed, so torch-sim must not split the replicas."""
    with pytest.raises(ValueError, match="Disable autobatching"):
        ts.integrate(
            atomic_data_to_state(prior_system[1], dtype=torch.float64),
            wrapper,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=1,
            autobatcher=True,
            **integrate_arguments(dt=DT, beta=1.0, friction=FRICTION),
        )
