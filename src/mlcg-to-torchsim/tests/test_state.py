"""Conversion between MLCG ``AtomicData`` and torch-sim states."""

from copy import deepcopy
from typing import Callable, List

import pytest
import torch
import torch_sim as ts
from torch_sim.integrators.md import MDState
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState

from mlcg.data.atomic_data import AtomicData
from mlcg.simulation.base import _Simulation
from mlcg_to_torchsim import atomic_data_to_state, state_to_atomic_data

N_REPLICAS = 5
N_ATOMS = 10


class ConstantModel(ModelInterface):
    """Energy 1 and forces 1 whatever the state: enough to initialize an
    integrator, and told apart from the zeros that the conversion stores."""

    def __init__(self, device: str, dtype: torch.dtype):
        super().__init__()
        self._device = torch.device(device)
        self._dtype = dtype
        self._compute_stress = False
        self._compute_forces = True

    def forward(self, state: SimState, **kwargs):
        return {
            "energy": torch.ones(
                state.n_systems, device=state.device, dtype=state.dtype
            ),
            "forces": torch.ones_like(state.positions),
        }


def collate(configurations: List[AtomicData]) -> AtomicData:
    return _Simulation.collate(configurations)


def joined(configurations: List[AtomicData], key: str) -> torch.Tensor:
    """The field ``key`` of all replicas, without going through MLCG's
    collation."""
    return torch.cat([configuration[key] for configuration in configurations])


def make_periodic(configurations: List[AtomicData]) -> None:
    """Give every replica its own cell and periodic flags. The cells are not
    symmetric, so a transposed cell is a different cell."""
    for index, configuration in enumerate(configurations):
        cell = torch.tensor(
            [[20.0, 0.0, 0.0], [3.0, 21.0, 0.0], [1.0, 2.0, 22.0]],
            dtype=configuration.pos.dtype,
        )
        configuration.cell = (cell + index * torch.eye(3)).view(1, 3, 3)
        configuration.pbc = torch.tensor([[True, index % 2 == 0, False]])


@pytest.fixture(params=["list", "collated"])
def as_input(request) -> Callable[[List[AtomicData]], object]:
    """The configurations in each form ``atomic_data_to_state`` takes."""
    return collate if request.param == "collated" else list


@pytest.fixture
def configurations(prior_system) -> List[AtomicData]:
    return prior_system[1]


def test_state_fields(configurations, as_input, device, dtype):
    state = atomic_data_to_state(
        as_input(configurations), device=device, dtype=dtype
    )

    def expected(key):
        return joined(configurations, key).to(device=device, dtype=dtype)

    assert type(state) is MDState
    assert state.device.type == device
    assert state.dtype == dtype
    assert state.n_systems == N_REPLICAS
    assert torch.equal(state.positions, expected("pos"))
    assert torch.equal(state.masses, expected("masses"))
    assert not state.atomic_numbers.is_floating_point()
    assert torch.equal(
        state.atomic_numbers.cpu(), joined(configurations, "atom_types")
    )
    assert torch.equal(
        state.system_idx.cpu(),
        torch.arange(N_REPLICAS).repeat_interleave(N_ATOMS),
    )
    # cast first, then multiplied in the precision of the run
    assert torch.equal(
        state.momenta, expected("masses")[:, None] * expected("velocities")
    )
    for tensor in (state.momenta, state.cell, state.energy, state.forces):
        assert tensor.dtype == dtype
        assert tensor.device.type == device
    # not periodic: a zero cell and no periodic direction
    assert torch.equal(state.cell, torch.zeros_like(state.cell))
    assert state.cell.shape == (N_REPLICAS, 3, 3)
    assert state.pbc.shape == (N_REPLICAS, 3)
    assert not state.pbc.any()


def test_data_without_velocities_gives_a_sim_state(configurations, as_input):
    for configuration in configurations:
        del configuration.velocities
    state = atomic_data_to_state(as_input(configurations))
    assert type(state) is SimState
    assert torch.equal(
        state.positions, joined(configurations, "pos").to(torch.float32)
    )


def test_data_without_masses_raises(configurations, as_input):
    for configuration in configurations:
        del configuration.masses
    with pytest.raises(ValueError, match="no masses"):
        atomic_data_to_state(as_input(configurations))


def test_single_configuration_is_one_system(configurations):
    state = atomic_data_to_state(configurations[0], dtype=torch.float64)
    assert state.n_systems == 1
    assert torch.equal(state.system_idx, torch.zeros(N_ATOMS, dtype=torch.long))
    assert torch.equal(state.positions, configurations[0].pos)


def test_state_shares_no_memory_with_the_data(configurations):
    make_periodic(configurations)
    data = collate(configurations)
    reference = deepcopy(data)
    # same device and precision as the data, where a cast copies nothing
    state = atomic_data_to_state(data, dtype=data.pos.dtype)
    for tensor in (state.positions, state.masses, state.momenta, state.cell):
        tensor.add_(1.0)
    state.pbc.logical_not_()
    state.atomic_numbers.add_(1)
    state.system_idx.add_(1)
    for key in (
        "pos",
        "masses",
        "velocities",
        "cell",
        "pbc",
        "atom_types",
        "batch",
    ):
        assert torch.equal(data[key], reference[key]), key


def test_cell_is_transposed(configurations, as_input, device, dtype):
    make_periodic(configurations)
    state = atomic_data_to_state(
        as_input(configurations), device=device, dtype=dtype
    )
    cell = joined(configurations, "cell").to(device=device, dtype=dtype)
    assert not torch.equal(cell, cell.mT)
    # the lattice vectors are the rows in MLCG and the columns in torch-sim
    for vector in range(3):
        assert torch.equal(state.cell[:, :, vector], cell[:, vector, :])
    assert torch.equal(state.row_vector_cell, cell)
    assert torch.equal(state.pbc.cpu(), joined(configurations, "pbc"))


def test_periodic_flags_without_a_cell_raise(configurations):
    make_periodic(configurations)
    for configuration in configurations:
        del configuration.cell
    with pytest.raises(ValueError, match="no cell"):
        atomic_data_to_state(configurations)


def test_cell_without_periodic_flags_is_not_periodic(configurations):
    make_periodic(configurations)
    for configuration in configurations:
        del configuration.pbc
    state = atomic_data_to_state(configurations, dtype=torch.float64)
    assert torch.equal(state.row_vector_cell, joined(configurations, "cell"))
    assert not state.pbc.any()


@pytest.mark.parametrize("periodic", [False, True], ids=["free", "periodic"])
def test_round_trip(configurations, as_input, device, dtype, periodic):
    """``data -> state -> data`` gives the data back. The template is the
    data of another point of the trajectory, so that what comes back is
    known to come from the state."""
    template_configurations = deepcopy(configurations)
    if periodic:
        make_periodic(configurations)
        make_periodic(template_configurations)
    for configuration in template_configurations:
        configuration.pos = configuration.pos + 1.0
        configuration.velocities = 2.0 * configuration.velocities
        if periodic:
            configuration.cell = 1.5 * configuration.cell
            configuration.pbc = ~configuration.pbc
    template = collate(template_configurations)
    template.out = {"energy": torch.ones(N_REPLICAS, dtype=torch.float64)}
    untouched = deepcopy(template)

    state = atomic_data_to_state(
        as_input(configurations), device=device, dtype=dtype
    )
    data = state_to_atomic_data(state, template)

    def original(key):
        return joined(configurations, key).to(device=device, dtype=dtype)

    assert torch.equal(data.pos, original("pos"))
    # (m * v) / m is v only to within rounding
    torch.testing.assert_close(
        data.velocities,
        original("velocities"),
        rtol=2 * torch.finfo(dtype).eps,
        atol=0.0,
    )
    if periodic:
        assert torch.equal(data.cell, original("cell"))
        assert torch.equal(data.pbc.cpu(), joined(configurations, "pbc"))
    else:
        # MLCG reads a cell as "wrap the positions": none must appear
        assert data.get("cell") is None
        assert data.get("pbc") is None

    # the rest is the template's, on the device of the state
    assert isinstance(data, AtomicData)
    assert data.out == {}
    for key in ("masses", "atom_types", "batch"):
        assert data[key].device.type == device
        assert torch.equal(data[key].cpu(), template[key])
    for name, neighbor_list in template.neighbor_list.items():
        mapping = data.neighbor_list[name]["index_mapping"]
        assert mapping.device.type == device
        assert torch.equal(mapping.cpu(), neighbor_list["index_mapping"])

    # the template is as it was, and the copy is independent of it
    data.pos.add_(1.0)
    data.masses.add_(1.0)
    assert template.out.keys() == {"energy"}
    for key in untouched.keys():
        if isinstance(untouched[key], torch.Tensor):
            assert torch.equal(template[key], untouched[key]), key


def test_state_without_momenta_writes_no_velocities(configurations):
    template = collate(configurations)
    for configuration in configurations:
        del configuration.velocities
    state = atomic_data_to_state(configurations, dtype=torch.float64)
    state.positions = state.positions + 1.0
    data = state_to_atomic_data(state, template)
    assert torch.equal(data.pos, template.pos + 1.0)
    # the template's velocities, as nothing replaces them
    assert torch.equal(data.velocities, template.velocities)


def test_periodic_state_makes_the_data_periodic(configurations):
    template = collate(deepcopy(configurations))
    make_periodic(configurations)
    state = atomic_data_to_state(configurations, dtype=torch.float64)
    data = state_to_atomic_data(state, template)
    assert torch.equal(data.cell, joined(configurations, "cell"))
    assert torch.equal(data.pbc, joined(configurations, "pbc"))
    assert template.get("cell") is None


@pytest.mark.parametrize("wrong", ["atoms", "systems"])
def test_state_that_does_not_fit_the_template_raises(configurations, wrong):
    template = collate(configurations)
    if wrong == "atoms":
        state = atomic_data_to_state(configurations[:-1])
    else:
        # the same atoms, counted as one system
        state = atomic_data_to_state(configurations)
        state = SimState(
            positions=state.positions,
            masses=state.masses,
            atomic_numbers=state.atomic_numbers,
            cell=state.cell[:1],
            pbc=False,
        )
    with pytest.raises(ValueError, match=wrong):
        state_to_atomic_data(state, template)


@pytest.mark.parametrize("route", ["nvt_langevin_init", "integrate"])
def test_langevin_init_keeps_the_momenta(
    configurations, as_input, device, dtype, route
):
    """An integrator starts from the momenta of the data, draws nothing from
    the random stream, and replaces the stored energy and forces."""
    seed = 7
    state = atomic_data_to_state(
        as_input(configurations), device=device, dtype=dtype
    )
    momenta = (
        joined(configurations, "masses").to(dtype)[:, None]
        * joined(configurations, "velocities").to(dtype)
    ).to(device)
    assert not state.energy.any()
    assert not state.forces.any()
    state.rng = seed
    model = ConstantModel(device, dtype)

    if route == "nvt_langevin_init":
        initialized = ts.nvt_langevin_init(state, model, kT=0.7)
    else:
        initialized = ts.integrate(
            state,
            model,
            integrator=ts.Integrator.nvt_langevin,
            n_steps=0,
            temperature=300.0,
            timestep=0.001,
        )

    assert type(initialized) is MDState
    assert torch.equal(initialized.momenta, momenta)
    assert torch.equal(initialized.positions, state.positions)
    assert torch.equal(initialized.energy, torch.ones_like(state.energy))
    assert torch.equal(initialized.forces, torch.ones_like(state.forces))
    untouched = torch.Generator(device=device).manual_seed(seed)
    assert torch.equal(
        torch.randn(4, device=device, generator=initialized.rng),
        torch.randn(4, device=device, generator=untouched),
    )
