from copy import deepcopy
import json
import tempfile
import torch
import numpy as np
import pytest

from mlcg.simulation.base import _Simulation
from mlcg.simulation.langevin import (
    LangevinBenchmark,
    LangevinSimulation,
    OverdampedSimulation,
)
from mlcg.simulation.parallel_tempering import PTSimulation
from mlcg.data.atomic_data import AtomicData
from mlcg.data._keys import (
    MASS_KEY,
    POSITIONS_KEY,
    VELOCITY_KEY,
    FORCE_KEY,
    ATOM_TYPE_KEY,
)
from mlcg.mol_utils import _get_initial_data, _ASE_prior_model

from mlcg.nn.schnet import StandardSchNet
from mlcg.nn.radial_basis import ExpNormalBasis
from mlcg.nn.cutoff import CosineCutoff
from mlcg.nn import GradientsOut, SumOut
from mlcg.nn.flash_models import enable_flash_kernels

torch_pi = torch.tensor(np.pi)


@pytest.fixture
def get_initial_data():
    return _get_initial_data()


@pytest.fixture
def ASE_prior_model():
    return _ASE_prior_model


### corruptors - lambdas that introduce a problem in the data list ###

# Puts the wrong mass on the fourth frame
wrong_mass_fn = lambda frame, mol: (
    (2 * torch.tensor(mol.get_masses()), MASS_KEY)
    if frame == 3
    else (torch.tensor(mol.get_masses()), MASS_KEY)
)

# Gives a structure with the wrong shape on the third frame
wrong_pos_fn = lambda frame, mol: (
    (torch.randn(7, 3), POSITIONS_KEY)
    if frame == 2
    else (torch.tensor(mol.get_positions()), POSITIONS_KEY)
)
# Gives the wrong atomic types on the second frame
wrong_atom_type_fn = lambda frame, mol: (
    (
        7 * torch.tensor(mol.get_atomic_numbers()),
        ATOM_TYPE_KEY,
    )
    if frame == 1
    else (torch.tensor(mol.get_atomic_numbers()), ATOM_TYPE_KEY)
)


@pytest.mark.parametrize(
    "ASE_prior_model, get_initial_data, corruptor, add_masses, expected_raise",
    [
        (
            # Should raise error: one frame has different masses
            ASE_prior_model,
            get_initial_data,
            wrong_mass_fn,
            True,
            ValueError,
        ),
        (
            # Should raise error: one frame has a different structure
            ASE_prior_model,
            get_initial_data,
            wrong_pos_fn,
            True,
            ValueError,
        ),
        (
            # Should raise error: one frame has a different atom types
            ASE_prior_model,
            get_initial_data,
            wrong_atom_type_fn,
            True,
            ValueError,
        ),
    ],
    indirect=["ASE_prior_model", "get_initial_data"],
)
def test_data_list_raises(
    ASE_prior_model, get_initial_data, corruptor, add_masses, expected_raise
):
    """Test to make sure certain warnings/errors are raised regarding the data list"""
    data_dictionary = ASE_prior_model()
    full_model = data_dictionary["model"]
    mol = data_dictionary["molecule"]
    neighbor_lists = data_dictionary["neighbor_lists"]
    beta = 1

    initial_data_list = get_initial_data(
        mol, neighbor_lists, corruptor, add_masses=add_masses
    )

    if isinstance(expected_raise, Exception):
        with pytest.raises(expected_raise):
            simulation = _Simulation()
            simulation._attach_configurations(initial_data_list, beta)
    if isinstance(expected_raise, UserWarning):
        with pytest.warns(expected_raise):
            simulation = _Simulation()
            simulation._attach_configurations(initial_data_list, beta)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="No CUDA devices available."
)
@pytest.mark.parametrize(
    "seed, device", [(None, "cuda"), (None, "cpu"), (1, "cuda"), (1, "cpu")]
)
def test_simulation_device(seed, device, tmp_path):
    """Test to meke sure generator devices are set correctly"""
    fn = tmp_path / _Simulation.__name__
    simulation = _Simulation(random_seed=seed, device=device, filename=fn)
    current_device = torch.device(device)
    assert simulation.device == current_device
    if seed == None:
        assert simulation.rng == None
    else:
        assert simulation.rng.device == current_device


@pytest.mark.parametrize(
    "ASE_prior_model, get_initial_data, add_masses, sim_class, sim_args, betas, sim_kwargs",
    [
        (
            ASE_prior_model,
            get_initial_data,
            True,
            OverdampedSimulation,
            [],
            1.0,
            {},
        ),
        (
            ASE_prior_model,
            get_initial_data,
            True,
            LangevinSimulation,
            [1.0],
            1.0,
            {},
        ),
        (
            ASE_prior_model,
            get_initial_data,
            True,
            PTSimulation,
            [1.0, 1],
            [1.67, 1.42, 1.28, 1.00, 0.8, 0.5],
            {},
        ),
    ],
    indirect=["ASE_prior_model", "get_initial_data"],
)
def test_simulation_run(
    ASE_prior_model,
    get_initial_data,
    add_masses,
    sim_class,
    sim_args,
    betas,
    sim_kwargs,
    tmp_path,
):
    """Test to make sure the simulation runs"""
    data_dictionary = ASE_prior_model()
    full_model = data_dictionary["model"]
    mol = data_dictionary["molecule"]
    neighbor_lists = data_dictionary["neighbor_lists"]
    initial_data_list = get_initial_data(
        mol, neighbor_lists, corruptor=None, add_masses=add_masses
    )
    sim_kwargs["filename"] = tmp_path / sim_class.__name__
    simulation = sim_class(*sim_args, **sim_kwargs)
    simulation.attach_model_and_configurations(
        full_model, initial_data_list, betas
    )
    simulation.simulate()


def test_langevin_benchmark(ASE_prior_model, get_initial_data, tmp_path):
    """The benchmark runs the same trajectory as ``LangevinSimulation`` and
    reports the timing of the steps after the warm-up."""
    data_dictionary = ASE_prior_model()
    initial_data_list = get_initial_data(
        data_dictionary["molecule"],
        data_dictionary["neighbor_lists"],
        corruptor=None,
        add_masses=True,
    )
    kwargs = dict(friction=1.0, n_timesteps=50, save_interval=5, random_seed=0)
    coords = []
    for sim_class, extra in [
        (LangevinSimulation, {}),
        (
            LangevinBenchmark,
            dict(timesteps_burnout=10, chunk_steps=10, timestep_fs=4.0),
        ),
    ]:
        sim = sim_class(
            filename=tmp_path / sim_class.__name__,
            export_interval=25,
            **kwargs,
            **extra,
        )
        sim.attach_model_and_configurations(
            data_dictionary["model"], initial_data_list, 1.0
        )
        sim.simulate()
        coords.append(sim.simulated_coords)
    torch.testing.assert_close(*coords, rtol=0, atol=0)

    results = sim.results
    assert results["steps_timed"] == 40
    assert len(results["chunk_ms_per_step"]) == 4
    assert (
        0
        < results["ms_per_step_min"]
        <= results["ms_per_step"]
        <= results["ms_per_step_max"]
    )
    assert results["recompiles"] == 0
    assert results["prepare_s"] > 0 and results["warmup_s"] > 0
    assert results["n_structures"] == len(initial_data_list)
    per_day = 4e-6 * 86400 * results["steps_per_s"]
    assert results["ns_per_day_per_structure"] == pytest.approx(per_day)
    with open(f"{sim.filename}_benchmark.json") as file:
        assert json.load(file) == results

    with pytest.raises(ValueError, match="must cover the warm-up"):
        LangevinBenchmark(
            filename=tmp_path / "short", timesteps_burnout=45, **kwargs
        )


def test_overdamped_save_velocities_raises(tmp_path):
    """Overdamped simulations cannot be configured to save velocities."""
    fn = tmp_path / OverdampedSimulation.__name__
    with pytest.raises(
        ValueError, match="overdamped dynamics has no velocities"
    ):
        OverdampedSimulation(filename=fn, save_velocities=True)


def test_langevin_save_velocities_exports_expected_shape(
    ASE_prior_model, get_initial_data, tmp_path
):
    """Langevin simulation should export velocity trajectories when requested."""
    data_dictionary = ASE_prior_model()
    full_model = data_dictionary["model"]
    mol = data_dictionary["molecule"]
    neighbor_lists = data_dictionary["neighbor_lists"]
    initial_data_list = get_initial_data(
        mol, neighbor_lists, corruptor=None, add_masses=True
    )

    n_timesteps = 20
    save_interval = 5
    filename = tmp_path / "langevin_with_saved_velocities"
    simulation = LangevinSimulation(
        1.0,
        filename=filename,
        n_timesteps=n_timesteps,
        save_interval=save_interval,
        export_interval=n_timesteps,
        save_velocities=True,
    )
    simulation.attach_model_and_configurations(
        full_model, initial_data_list, beta=1.0
    )
    simulation.simulate()

    velocity_file = (
        tmp_path / "langevin_with_saved_velocities_velocities_0000.npy"
    )
    assert velocity_file.exists()

    exported_velocities = np.load(velocity_file)
    expected_shape = (
        simulation.n_sims,
        n_timesteps // save_interval,
        simulation.n_atoms,
        simulation.n_dims,
    )
    assert exported_velocities.shape == expected_shape


@pytest.mark.parametrize(
    "ASE_prior_model, get_initial_data, add_masses, sim_class, sim_args, betas, sim_kwargs",
    [
        (
            ASE_prior_model,
            get_initial_data,
            True,
            OverdampedSimulation,
            [],
            1.0,
            {},
        ),
        (
            ASE_prior_model,
            get_initial_data,
            True,
            LangevinSimulation,
            [1.0],
            1.0,
            {},
        ),
        (
            ASE_prior_model,
            get_initial_data,
            True,
            PTSimulation,
            [1.0, 1],
            [1.67, 1.42, 1.28, 1.00, 0.8, 0.5],
            {},
        ),
    ],
    indirect=["ASE_prior_model", "get_initial_data"],
)
def test_overwrite_protection(
    ASE_prior_model,
    get_initial_data,
    add_masses,
    sim_class,
    sim_args,
    betas,
    sim_kwargs,
):
    """Test to make sure that overwrite protection works"""
    data_dictionary = ASE_prior_model()
    full_model = data_dictionary["model"]
    mol = data_dictionary["molecule"]
    neighbor_lists = data_dictionary["neighbor_lists"]
    initial_data_list = get_initial_data(
        mol, neighbor_lists, corruptor=None, add_masses=add_masses
    )

    with tempfile.TemporaryDirectory() as tmp:
        filename = tmp + "/my_sim_coords_000.npy"
        open(filename, "w").close()
        sim_kwargs["filename"] = filename
        simulation = sim_class(*sim_args, **sim_kwargs)
        simulation.attach_model_and_configurations(
            full_model, initial_data_list, betas
        )
        simulation.simulate()

        with pytest.raises(RuntimeError):
            simulation.simulate()


def test_exchange_detection(tmp_path):
    """Test to make sure that the Monte-Carlo exchange criterion
    works appropriately for two ideal fermions in the same spatial state
    with different energetic spin states (to the dumbest order).
    """
    coords = torch.zeros(1, 3)  # place both particles at origin
    low_energy = 1.00  # low energy state
    high_energy = 2.00  # high energy state
    betas = [1.67, 1.42]

    test_data = [
        AtomicData.from_points(
            pos=coords,
            atom_types=torch.tensor([1]),  # dummy types
            masses=torch.tensor([1]),
        ),
        AtomicData.from_points(
            pos=coords,
            atom_types=torch.tensor([1]),  # dummy types
            masses=torch.tensor([1]),
        ),
    ]
    fn = tmp_path / PTSimulation.__name__
    expected_rate = np.exp((low_energy - high_energy) * (betas[0] - betas[1]))
    empirical_rate_arr = []
    # run 50 independent iterations of 2x1000 exchanges times and
    # assert the average acceptance rate. the acceptances are
    # tracked internally by the `attempts/approved` attributes; seeded, as
    # the unseeded average misses 3 decimals in ~2% of runs
    for seed in range(50):
        simulation = PTSimulation(filename=fn, random_seed=seed)
        simulation._attach_configurations(
            test_data, betas
        )  # necessary to populate some attributes

        simulation.initial_data["out"]["energy"] = torch.tensor(
            [low_energy, low_energy, high_energy, high_energy]
        )
        for _ in range(4000):
            simulation._detect_exchange(simulation.initial_data)
        empirical_rate = (
            simulation._replica_exchange_approved
            / simulation._replica_exchange_attempts
        ).item()
        empirical_rate_arr.append(empirical_rate)

    np.testing.assert_almost_equal(
        expected_rate,
        np.mean(empirical_rate_arr),
        decimal=3,
    )


def test_exchange_and_rescale(tmp_path):
    # Test to make sure that replica swaps are accurate and scaled
    # appropriately.

    # mock data of 2 betas, 10 sims each, 7 atoms per molecule
    betas = [1.67, 1.42]  # only used to instantiate the simulation
    n_replicas = len(betas)
    n_indep = 10
    configurations = []
    for _ in range(n_indep):
        configurations.append(
            AtomicData.from_points(
                pos=torch.zeros(7, 3),
                atom_types=torch.ones(7),
                masses=torch.ones(7),
                velocities=torch.zeros(7, 3),
            )
        )

    # Pairs for swapping
    pairs_for_exchange = {
        "a": torch.tensor([0, 2, 3, 6, 9]),
        "b": torch.tensor([10, 12, 13, 16, 19]),
    }
    fn = tmp_path / PTSimulation.__name__
    simulation = PTSimulation(filename=fn)
    simulation._attach_configurations(configurations, betas)
    simulation._set_up_simulation()
    # randomize coordinates and velocites - as if we had run some simulation and the replicas
    # evolved independently in time.

    simulation.initial_data.pos = torch.randn(
        *simulation.initial_data.pos.shape
    ).double()
    simulation.initial_data.velocities = torch.randn(
        *simulation.initial_data.velocities.shape
    ).double()

    manual_coords = (
        simulation.initial_data.pos.numpy()
        .reshape(n_replicas * n_indep, 7, 3)
        .astype("float64")
    )
    manual_betas = np.repeat(betas, n_indep)[:, None, None]
    manual_velocities = (
        simulation.initial_data.velocities.numpy()
        .reshape(n_replicas * n_indep, 7, 3)
        .astype("float64")
    )

    hot_to_cold_vscale = np.sqrt(
        manual_betas[pairs_for_exchange["b"]]
        / manual_betas[pairs_for_exchange["a"]]
    ).astype("float64")
    cold_to_hot_vscale = np.sqrt(
        manual_betas[pairs_for_exchange["a"]]
        / manual_betas[pairs_for_exchange["b"]]
    ).astype("float64")

    swapped_coords = deepcopy(manual_coords)
    swapped_velocities = deepcopy(manual_velocities)
    swapped_coords[pairs_for_exchange["a"].numpy()] = manual_coords[
        pairs_for_exchange["b"]
    ]
    swapped_coords[pairs_for_exchange["b"].numpy()] = manual_coords[
        pairs_for_exchange["a"]
    ]
    # velocities coming from the hot replica "b" enter the cold replica "a",
    # so they must be rescaled with the hot -> cold factor (and vice versa)
    swapped_velocities[pairs_for_exchange["a"].numpy()] = (
        manual_velocities[pairs_for_exchange["b"]] * hot_to_cold_vscale
    )
    swapped_velocities[pairs_for_exchange["b"].numpy()] = (
        manual_velocities[pairs_for_exchange["a"]] * cold_to_hot_vscale
    )

    # the forces must be exchanged exactly like the coordinates
    forces = torch.randn(*simulation.initial_data.pos.shape).double()
    manual_forces = forces.numpy().reshape(n_replicas * n_indep, 7, 3)
    swapped_forces = deepcopy(manual_forces)
    swapped_forces[pairs_for_exchange["a"].numpy()] = manual_forces[
        pairs_for_exchange["b"]
    ]
    swapped_forces[pairs_for_exchange["b"].numpy()] = manual_forces[
        pairs_for_exchange["a"]
    ]

    # Perform exchange
    exchanged_data, exchanged_forces = simulation._perform_exchange(
        simulation.initial_data, pairs_for_exchange, forces
    )

    exchanged_coords = exchanged_data.pos.numpy().reshape(
        n_replicas * n_indep, 7, 3
    )
    exchanged_and_scaled_velocities = exchanged_data.velocities.numpy().reshape(
        n_replicas * n_indep, 7, 3
    )

    np.testing.assert_almost_equal(swapped_coords, exchanged_coords, decimal=5)
    np.testing.assert_almost_equal(
        swapped_velocities, exchanged_and_scaled_velocities, decimal=5
    )
    np.testing.assert_almost_equal(
        swapped_forces,
        exchanged_forces.numpy().reshape(n_replicas * n_indep, 7, 3),
        decimal=5,
    )


@pytest.mark.parametrize(
    "ASE_prior_model, get_initial_data, specialize_priors",
    [
        (ASE_prior_model, get_initial_data, False),
        (ASE_prior_model, get_initial_data, True),
    ],
    indirect=["ASE_prior_model", "get_initial_data"],
)
def test_pt_checkpoint_restart(
    ASE_prior_model, get_initial_data, specialize_priors, tmp_path
):
    """Tests that a PTSimulation restarted from a checkpoint loads exactly
    the state the checkpointed simulation had when the checkpoint was
    written, with and without condensed priors"""
    betas = [1.67, 1.42, 1.28, 1.00]
    sim_kwargs = dict(
        friction=1.0,
        exchange_interval=10,
        n_timesteps=40,
        save_interval=10,
        export_interval=20,
        log_interval=10,
        create_checkpoints=True,
        specialize_priors=specialize_priors,
        filename=str(tmp_path / PTSimulation.__name__),
    )

    data_dictionary = ASE_prior_model()
    initial_data_list = get_initial_data(
        data_dictionary["molecule"],
        data_dictionary["neighbor_lists"],
        corruptor=None,
        add_masses=True,
    )
    simulation = PTSimulation(**sim_kwargs)
    simulation.attach_model_and_configurations(
        data_dictionary["model"], initial_data_list, betas
    )
    simulation.simulate()
    # state of the simulation at the moment the last checkpoint was written
    checkpoint = simulation.checkpoint

    data_dictionary = ASE_prior_model()
    restarted = PTSimulation(**sim_kwargs, read_checkpoint_file=True)
    restarted.attach_model_and_configurations(
        data_dictionary["model"], initial_data_list, betas
    )

    torch.testing.assert_close(
        restarted.initial_data[POSITIONS_KEY], checkpoint[POSITIONS_KEY]
    )
    torch.testing.assert_close(
        restarted.initial_data[VELOCITY_KEY], checkpoint[VELOCITY_KEY]
    )
    assert restarted.current_timestep == checkpoint["current_timestep"]


def test_maxwell_boltzmann_stats():
    """Tests to make sure MB distribution produces the correct
    velocity moments"""
    betas = 1.67 * torch.ones((10000))
    masses = 12.0 * torch.ones((10000))
    sampled_velocities = LangevinSimulation.sample_maxwell_boltzmann(
        betas, masses
    )
    empirical_expectation = torch.sqrt(
        (sampled_velocities**2).sum(dim=1)
    ).mean()
    empirical_expectation_2 = (sampled_velocities**2).sum(dim=1).mean()
    theory_expectation = torch.sqrt(8 / (torch_pi * betas[0] * masses[0]))
    theory_expectation_2 = 3 / (betas[0] * masses[0])

    torch.testing.assert_close(
        empirical_expectation, theory_expectation, atol=1e-2, rtol=1e-5
    )
    torch.testing.assert_close(
        empirical_expectation_2, theory_expectation_2, atol=1e-2, rtol=1e-5
    )


def test_pt_velocity_init(tmp_path):
    """Tests to make sure that PTSimulation.attach_configurations
    correctly for each temperature level"""
    betas = [1.67, 1.42, 1.22, 1.0]  # only used to instantiate the simulation

    # Mock data of 1000 frames of a 7 atom molecule, each atom having unit mass
    n_indep = 10000
    n_atoms = 7
    configurations = []
    for _ in range(n_indep):
        configurations.append(
            AtomicData.from_points(
                pos=torch.zeros(n_atoms, 3),
                atom_types=torch.ones(n_atoms),
                masses=torch.ones(n_atoms),
                velocities=torch.zeros(n_atoms, 3),
            )
        )
    fn = tmp_path / PTSimulation.__name__
    simulation = PTSimulation(filename=fn)
    simulation._attach_configurations(configurations, betas)
    print(simulation.initial_data.velocities)

    mass = 1.00
    for i, beta in enumerate(betas):
        theory_expectation = torch.sqrt(8 / (beta * torch_pi * mass))
        theory_expectation_2 = torch.tensor(3 / (beta * mass))

        velocities = simulation.initial_data.velocities[
            (n_indep * n_atoms) * i : (n_indep * n_atoms) * (i + 1)
        ]
        emperical_expectation = torch.sqrt((velocities**2).sum(dim=1)).mean()
        emperical_expectation_2 = (velocities**2).sum(dim=1).mean()

        np.testing.assert_almost_equal(
            emperical_expectation.numpy(), theory_expectation.numpy(), decimal=1
        )
        np.testing.assert_almost_equal(
            emperical_expectation_2.numpy(),
            theory_expectation_2.numpy(),
            decimal=1,
        )


def flash_cgschnet_model():
    standard_basis = ExpNormalBasis(cutoff=5)
    standard_cutoff = CosineCutoff(cutoff_upper=5)
    test_flash_schnet = StandardSchNet(
        standard_basis, standard_cutoff, [128, 128]
    )
    enable_flash_kernels(test_flash_schnet)
    return GradientsOut(test_flash_schnet, targets=[FORCE_KEY])
