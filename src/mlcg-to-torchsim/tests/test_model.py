"""``MLCGModel``: the energies and forces of the plain MLCG model (E1 of
the plan), the guards against a state with another topology, and the
inference optimizations against the unoptimized wrapper (E7)."""

from copy import deepcopy
from itertools import product
from typing import List, Optional, Tuple

import pytest
import torch
from torch_sim.state import SimState

from mlcg.data._keys import (
    CELL_KEY,
    ENERGY_KEY,
    FORCE_KEY,
    MASS_KEY,
    PBC_KEY,
    POSITIONS_KEY,
)
from mlcg.data.atomic_data import AtomicData
from mlcg.simulation.base import _Simulation
from mlcg_to_torchsim import MLCGModel

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"
)

# what mlcg's tests of the optimizations allow
# (mlcg/tests/unit/simulation/test_compilation.py)
OPTIMIZED_TOLERANCE = {"rtol": 1e-5, "atol": 1e-5}
# what mlcg's tests of the specialized priors allow for the forces
# (mlcg/tests/unit/nn/kernels/models/test_specialized_priors.py)
SPECIALIZED_TOLERANCE = {"rtol": 1e-5, "atol": 1e-4}


def collated(
    configurations: List[AtomicData], device: str, dtype: torch.dtype
) -> AtomicData:
    """The replicas as an MLCG simulation holds them
    (``_Simulation._attach_configurations``)."""
    data = _Simulation.collate(configurations).to(device)
    data[POSITIONS_KEY] = data[POSITIONS_KEY].to(dtype)
    data[MASS_KEY] = data[MASS_KEY].to(dtype)
    return data


def make_state(
    configurations: List[AtomicData],
    device: str,
    dtype: torch.dtype,
    seed: Optional[int] = None,
) -> SimState:
    """The non-periodic torch-sim state of the replicas: a zero cell and
    ``pbc=False``. With a ``seed`` the atoms are displaced, so that the
    positions are not those of a template made of the same replicas."""
    data = collated(configurations, "cpu", dtype)
    positions = data[POSITIONS_KEY]
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
        positions = positions + 0.05 * torch.randn(
            positions.shape, generator=generator, dtype=dtype
        )
    return SimState(
        positions=positions.to(device),
        masses=data[MASS_KEY].to(device),
        cell=torch.zeros(len(configurations), 3, 3, device=device, dtype=dtype),
        pbc=False,
        atomic_numbers=data.atom_types.to(device),
        system_idx=data.batch.to(device),
    )


def plain_model(
    model: torch.nn.Module,
    configurations: List[AtomicData],
    positions: torch.Tensor,
    device: str,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Energy and forces of plain MLCG at ``positions``: the model prepared
    as ``_Simulation._attach_model`` does and evaluated as
    ``calculate_potential_and_forces`` does."""
    model = deepcopy(model).eval().to(device=device, dtype=dtype)
    for param in model.parameters():
        param.requires_grad_(False)
    data = collated(configurations, device, dtype)
    data[POSITIONS_KEY] = positions.clone()
    data = model(data)
    return data.out[ENERGY_KEY].detach(), data.out[FORCE_KEY].detach()


def assert_same(actual, expected, device: str, dtype: torch.dtype) -> None:
    """Equal on the CPU. On the GPU plain MLCG itself is not reproducible
    bit for bit, so within the tolerances of the plan for E1."""
    if device == "cpu":
        assert torch.equal(actual, expected)
    else:
        tolerance = 1e-5 if dtype == torch.float32 else 1e-10
        torch.testing.assert_close(
            actual, expected, rtol=tolerance, atol=tolerance
        )


def test_matches_plain_model(system, device, dtype):
    """E1: the energies and forces are those of the plain model, at the
    positions of the state and not at those of the template."""
    model, configurations = system
    wrapper = MLCGModel(
        model, _Simulation.collate(configurations), device=device, dtype=dtype
    )
    n_systems = len(configurations)
    for seed in (1, 2):
        state = make_state(configurations, device, dtype, seed=seed)
        output = wrapper(state)
        energy, forces = plain_model(
            model, configurations, state.positions, device, dtype
        )
        assert output["energy"].shape == (n_systems,)
        assert output["forces"].shape == (state.n_atoms, 3)
        for value in output.values():
            assert value.dtype == dtype
            assert value.device == state.device
            assert not value.requires_grad
        assert_same(output["energy"], energy, device, dtype)
        assert_same(output["forces"], forces, device, dtype)


def test_declares_the_torchsim_interface(prior_system, device, dtype):
    model, configurations = prior_system
    wrapper = MLCGModel(
        model, _Simulation.collate(configurations), device=device, dtype=dtype
    )
    assert wrapper.device.type == device
    assert wrapper.dtype == dtype
    assert wrapper.compute_forces
    assert not wrapper.compute_stress
    assert wrapper.memory_scales_with == "n_atoms"
    # torch-sim then refuses to reorder the systems (autobatching)
    assert wrapper.requires_fixed_batch
    assert wrapper.optimize_report is None


def test_leaves_its_inputs_unchanged(system, device, dtype):
    """Neither the caller's model, nor the template, nor the positions of
    the state are changed by building the wrapper and evaluating it."""
    model, configurations = system
    # a state the wrapper has to change in its own copy
    model.train()
    for param in model.parameters():
        param.requires_grad_(True)
    parameters = deepcopy(model.state_dict())
    template = _Simulation.collate(configurations)
    template_positions = template[POSITIONS_KEY].clone()
    state = make_state(configurations, device, dtype, seed=1)
    positions = state.positions
    positions_before = positions.clone()

    wrapper = MLCGModel(model, template, device=device, dtype=dtype)
    wrapper(state)

    assert state.positions is positions
    assert torch.equal(positions, positions_before)
    assert not positions.requires_grad
    assert all(module.training for module in model.modules())
    assert all(param.requires_grad for param in model.parameters())
    after = model.state_dict()
    assert after.keys() == parameters.keys()
    for key, before in parameters.items():
        assert after[key].dtype == before.dtype
        assert after[key].device == before.device
        assert torch.equal(after[key], before)
    assert template[POSITIONS_KEY].dtype == template_positions.dtype
    assert template[POSITIONS_KEY].device == template_positions.device
    assert torch.equal(template[POSITIONS_KEY], template_positions)
    assert template.out == {}


def other_atom_types(state: SimState, configurations) -> SimState:
    state.atomic_numbers = state.atomic_numbers.roll(1)
    return state


def other_atom_count(state: SimState, configurations) -> SimState:
    """The same number of replicas, each without its last atom."""
    n_systems = len(configurations)
    keep = torch.ones(state.n_atoms, dtype=torch.bool)
    keep[state.n_atoms // n_systems - 1 :: state.n_atoms // n_systems] = False
    keep = keep.to(state.device)
    return SimState(
        positions=state.positions[keep],
        masses=state.masses[keep],
        cell=state.cell,
        pbc=False,
        atomic_numbers=state.atomic_numbers[keep],
        system_idx=state.system_idx[keep],
    )


def other_replica_count(state: SimState, configurations) -> SimState:
    return make_state(
        configurations[:-1], state.device, state.dtype, seed=1
    )


def other_replica_sizes(state: SimState, configurations) -> SimState:
    """The same atoms and number of replicas, but the first atom of the
    second replica counted to the first."""
    system_idx = state.system_idx.clone()
    system_idx[state.n_atoms // len(configurations)] = 0
    state.system_idx = system_idx
    return state


def periodic(state: SimState, configurations) -> SimState:
    state.cell = 100 * torch.eye(
        3, device=state.device, dtype=state.dtype
    ).expand_as(state.cell)
    state.pbc = True
    return state


def other_precision(state: SimState, configurations) -> SimState:
    other = torch.float32 if state.dtype == torch.float64 else torch.float64
    return state.to(dtype=other)


@pytest.mark.parametrize(
    "change, message",
    [
        (other_atom_types, "atomic_numbers that are not the atom types"),
        (other_atom_count, r"positions of shape \(45, 3\)"),
        (other_replica_count, "4 systems, expected 5 replicas"),
        (other_replica_sizes, "system_idx that does not assign"),
        (periodic, "periodic boundaries"),
        (other_precision, "dtype torch.float"),
    ],
)
def test_state_with_another_topology_raises(
    prior_system, device, dtype, change, message
):
    """A state that is not the template's system gives an error that names
    the difference, not forces of the wrong system."""
    model, configurations = prior_system
    wrapper = MLCGModel(
        model, _Simulation.collate(configurations), device=device, dtype=dtype
    )
    state = change(
        make_state(configurations, device, dtype, seed=1), configurations
    )
    with pytest.raises(ValueError, match=message):
        wrapper(state)
    with pytest.raises(ValueError, match=message):
        wrapper.check_state(state)


@needs_cuda
def test_state_on_another_device_raises(prior_system):
    model, configurations = prior_system
    wrapper = MLCGModel(model, _Simulation.collate(configurations))
    state = make_state(configurations, "cuda", torch.float32)
    with pytest.raises(ValueError, match="device cuda:0, expected cpu"):
        wrapper(state)


def test_full_check_runs_once_per_topology(prior_system, device, monkeypatch):
    """The comparison of the atom types and replicas with the template
    reads tensor values, a host synchronisation on the GPU. It runs when a
    state is first seen and when its topology tensors change, not on every
    step."""
    model, configurations = prior_system
    dtype = torch.float64
    wrapper = MLCGModel(
        model, _Simulation.collate(configurations), device=device, dtype=dtype
    )
    checked = []
    check_state = wrapper.check_state

    def counting_check_state(state):
        checked.append(state)
        check_state(state)

    monkeypatch.setattr(wrapper, "check_state", counting_check_state)

    state = make_state(configurations, device, dtype, seed=1)
    for _ in range(3):
        wrapper(state)
        # as an integrator moves the atoms
        state.positions = state.positions + 0.01
    assert len(checked) == 1

    # another state object is checked, even with equal contents
    wrapper(state.clone())
    assert len(checked) == 2
    wrapper(state)
    assert len(checked) == 3
    wrapper(state)
    assert len(checked) == 3

    # a new tensor in a state that was seen is checked
    state.atomic_numbers = state.atomic_numbers.clone()
    wrapper(state)
    assert len(checked) == 4

    # and so is a tensor that was written to
    state.atomic_numbers[0] += 1
    with pytest.raises(ValueError, match="atomic_numbers"):
        wrapper(state)
    with pytest.raises(ValueError, match="atomic_numbers"):
        wrapper(state)


@needs_cuda
@pytest.mark.filterwarnings("ignore:Synchronization debug mode")
@pytest.mark.parametrize("optimize", [None, {"compile": False}])
def test_no_host_synchronisation_per_step(prior_system, optimize):
    """After the first call with a state, ``forward`` does not wait for the
    GPU: torch raises on a synchronising operation here. The prior model
    itself does not synchronise, with or without its CUDA graph."""
    model, configurations = prior_system
    wrapper = MLCGModel(
        model,
        _Simulation.collate(configurations),
        device="cuda",
        optimize=optimize,
    )
    state = make_state(configurations, "cuda", torch.float32, seed=1)
    wrapper(state)
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(2):
            state.positions = state.positions + 0.01
            output = wrapper(state)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    energy, forces = plain_model(
        model, configurations, state.positions, "cuda", torch.float32
    )
    assert_same(output["energy"], energy, "cuda", torch.float32)
    assert_same(output["forces"], forces, "cuda", torch.float32)


@pytest.mark.parametrize("key", [CELL_KEY, PBC_KEY])
def test_periodic_template_raises(prior_system, key):
    """Periodic systems are not supported yet, and must not run as if they
    were not periodic."""
    model, configurations = prior_system
    template = _Simulation.collate(configurations)
    n_systems = len(configurations)
    if key == CELL_KEY:
        template[key] = 100 * torch.eye(
            3, dtype=template[POSITIONS_KEY].dtype
        ).repeat(n_systems, 1, 1)
    else:
        template[key] = torch.ones(n_systems, 3, dtype=torch.bool)
    with pytest.raises(NotImplementedError, match=f"`{key}`.*periodic"):
        MLCGModel(model, template)


def test_template_that_is_not_collated_raises(prior_system):
    model, configurations = prior_system
    with pytest.raises(ValueError, match="collate the replicas"):
        MLCGModel(model, configurations[0])


def test_optimize_rejects_other_values(prior_system):
    """``optimize`` is ``None``, ``"auto"`` or a dict, as in mlcg."""
    model, configurations = prior_system
    with pytest.raises(ValueError, match="`optimize` is None"):
        MLCGModel(model, _Simulation.collate(configurations), optimize=True)


def test_from_configurations(system, device, dtype):
    """The list of replicas gives the model that their collated data gives."""
    model, configurations = system
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, dtype=dtype
    )
    reference = MLCGModel(
        model, _Simulation.collate(configurations), device=device, dtype=dtype
    )
    state = make_state(configurations, device, dtype, seed=1)
    output, expected = wrapper(state), reference(state)
    assert_same(output["energy"], expected["energy"], device, dtype)
    assert_same(output["forces"], expected["forces"], device, dtype)


def test_from_configurations_with_specialized_priors(system, device, dtype):
    """Condensed priors give the energies and forces of the model as given,
    and condensing leaves the caller's model and replicas as they were."""
    model, configurations = system
    modules = list(model.modules())
    neighbor_lists = [set(data.neighbor_list) for data in configurations]
    wrapper = MLCGModel.from_configurations(
        model,
        configurations,
        specialize_priors=True,
        device=device,
        dtype=dtype,
    )
    assert any(
        type(module).__name__.startswith("Static")
        for module in wrapper.model.modules()
    )
    assert all(
        after is before
        for after, before in zip(model.modules(), modules, strict=True)
    )
    assert neighbor_lists == [
        set(data.neighbor_list) for data in configurations
    ]
    state = make_state(configurations, device, dtype, seed=1)
    output = wrapper(state)
    energy, forces = plain_model(
        model, configurations, state.positions, device, dtype
    )
    torch.testing.assert_close(
        output["energy"], energy, **SPECIALIZED_TOLERANCE
    )
    torch.testing.assert_close(
        output["forces"], forces, **SPECIALIZED_TOLERANCE
    )


def optimized_cases():
    """E7: every explicit ``optimize`` for both systems and precisions.
    The last entry of a case is whether a CUDA graph must be in use
    (``None``: it depends on the model, so it is not asserted)."""
    options = [
        # the flash kernels and a CUDA graph, what "auto" always selects
        ({"compile": False}, True),
        ({"compile": False, "cuda_graph": False}, False),
        ({"flash": False, "compile": False}, None),
        ({"flash": False, "cuda_graph": False}, False),
        ({"cuda_graph": False}, False),
        ({}, True),
    ]
    dtypes = [torch.float32, torch.float64]
    for name, dtype, (optimize, graphed) in product(
        ["prior", "schnet"], dtypes, options
    ):
        marks = []
        if (
            name == "schnet"
            and dtype == torch.float64
            and optimize.get("flash", True)
        ):
            # plain MLCG fails in the same way:
            # LangevinSimulation(dtype="double", optimize={"compile": False})
            marks.append(
                pytest.mark.xfail(
                    reason="mlcg's flash kernel of the SchNet filter does "
                    "not compile in float64 (triton CompilationError)",
                    strict=True,
                )
            )
        text = ",".join(f"{key}=off" for key in optimize) or "all"
        yield pytest.param(
            name,
            dtype,
            optimize,
            graphed,
            marks=marks,
            id=f"{name}-{str(dtype).split('.')[-1]}-{text}",
        )


@needs_cuda
@pytest.mark.filterwarnings("ignore:CUDA graph capture failed")
@pytest.mark.filterwarnings("ignore:Synchronization debug mode")
@pytest.mark.parametrize("name, dtype, optimize, graphed", optimized_cases())
def test_optimized_matches_unoptimized(request, name, dtype, optimize, graphed):
    """E7: with mlcg's inference optimizations the wrapper gives the
    energies and forces it gives without, at positions that change from
    call to call as in a simulation."""
    model, configurations = request.getfixturevalue(f"{name}_system")
    # as mlcg's tests of torch.compile
    torch._functorch.config.donated_buffer = False
    template = _Simulation.collate(configurations)
    plain = MLCGModel(model, template, device="cuda", dtype=dtype)
    fast = MLCGModel(
        model, template, device="cuda", dtype=dtype, optimize=optimize
    )
    assert fast.optimize_report is None
    if graphed is not None:
        assert (fast._graphed_model is not None) == graphed
    for seed in (1, 2, 3):
        state = make_state(configurations, "cuda", dtype, seed=seed)
        output, expected = fast(state), plain(state)
        for key in ("energy", "forces"):
            assert output[key].dtype == dtype
            torch.testing.assert_close(
                output[key], expected[key], **OPTIMIZED_TOLERANCE
            )


def test_flash_kernels_on_the_cpu(system, dtype):
    """The ``optimize`` pass-through without a GPU: the flash kernels of
    the CPU, no CUDA graph."""
    model, configurations = system
    template = _Simulation.collate(configurations)
    plain = MLCGModel(model, template, dtype=dtype)
    fast = MLCGModel(model, template, dtype=dtype, optimize={"compile": False})
    assert fast._graphed_model is None
    state = make_state(configurations, "cpu", dtype, seed=1)
    output, expected = fast(state), plain(state)
    for key in ("energy", "forces"):
        assert output[key].dtype == dtype
        torch.testing.assert_close(
            output[key], expected[key], **OPTIMIZED_TOLERANCE
        )
