# Written by Claude Fable 5.2 (claude-fable-5-2), an AI model by Anthropic.
"""Test systems and the plain MLCG reference runs the tests compare to.

Plain functions without pytest, so that they can also be used from a script.
``conftest.py`` exposes them as fixtures.
"""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from mlcg.data._keys import FORCE_KEY, POSITIONS_KEY, VELOCITY_KEY
from mlcg.data.atomic_data import AtomicData
from mlcg.mol_utils import _ASE_prior_model, _get_initial_data
from mlcg.nn import (
    CosineCutoff,
    GaussianBasis,
    GradientsOut,
    StandardSchNet,
    SumOut,
)
from mlcg.simulation.langevin import LangevinSimulation

DTYPE_NAMES = {torch.float32: "single", torch.float64: "double"}

System = Tuple[torch.nn.Module, List[AtomicData]]


def _configurations(built: Dict[str, Any], seed: int) -> List[AtomicData]:
    """Five replicas of the molecule, each with its own displacement from
    the reference structure and its own velocities (float64)."""
    configurations = _get_initial_data()(
        built["molecule"],
        built["neighbor_lists"],
        corruptor=None,
        add_masses=True,
    )
    generator = torch.Generator().manual_seed(seed)
    for configuration in configurations:
        pos = configuration.pos

        def noise(scale):
            return scale * torch.randn(
                pos.shape, generator=generator, dtype=pos.dtype
            )

        configuration.pos = pos + noise(0.05)
        configuration[VELOCITY_KEY] = noise(0.3)
    return configurations


def prior_system(seed: int = 0) -> System:
    """A prior-only model (bonds, angles, dihedrals) of a 10 atom molecule
    and five replicas with velocities."""
    built = _ASE_prior_model()
    return built["model"], _configurations(built, seed)


def schnet_system(seed: int = 0) -> System:
    """The priors of :func:`prior_system` plus a small SchNet."""
    built = _ASE_prior_model(sum_out=False)
    torch.manual_seed(seed)
    schnet = GradientsOut(
        StandardSchNet(
            rbf_layer=GaussianBasis(cutoff=CosineCutoff(0, 5), num_rbf=8),
            cutoff=CosineCutoff(0, 5),
            output_hidden_layer_widths=[8, 4],
            hidden_channels=8,
            embedding_size=10,
            num_filters=8,
            num_interactions=1,
        ),
        targets=[FORCE_KEY],
    )
    built["model"][schnet.name] = schnet
    return SumOut(built["model"]), _configurations(built, seed)


def _langevin_simulation(
    model: torch.nn.Module,
    configurations: List[AtomicData],
    *,
    beta: Union[float, Sequence[float]],
    dtype: torch.dtype,
    filename: str,
    **kwargs: Any,
) -> LangevinSimulation:
    """A plain MLCG Langevin simulation of copies of the inputs.

    The velocities are cast to the precision of the run: MLCG casts the
    positions and the masses, but integrates given velocities as they are.
    """
    configurations = deepcopy(configurations)
    for configuration in configurations:
        if configuration.get(VELOCITY_KEY) is not None:
            configuration[VELOCITY_KEY] = configuration[VELOCITY_KEY].to(dtype)
    simulation = LangevinSimulation(
        dtype=DTYPE_NAMES[dtype], filename=filename, **kwargs
    )
    beta = float(beta) if np.isscalar(beta) else [float(b) for b in beta]
    simulation.attach_model_and_configurations(
        deepcopy(model), configurations, beta
    )
    return simulation


def mlcg_langevin_steps(
    model: torch.nn.Module,
    configurations: List[AtomicData],
    *,
    beta: Union[float, Sequence[float]],
    dt: float,
    friction: float,
    n_steps: int,
    seed: int,
    device: str,
    dtype: torch.dtype,
    filename: str,
    optimize: Union[None, str, Dict[str, bool]] = None,
) -> Dict[str, torch.Tensor]:
    """Plain MLCG Langevin dynamics, stepped as ``simulate`` does and kept
    in memory in the precision of the run.

    Returns ``positions``, ``velocities`` and ``forces`` of shape
    ``[n_steps, n_replicas * n_atoms, 3]`` and ``energy`` of shape
    ``[n_steps, n_replicas]``, each after the step, on the CPU.
    """
    simulation = _langevin_simulation(
        model,
        configurations,
        beta=beta,
        dtype=dtype,
        filename=filename,
        friction=friction,
        dt=dt,
        n_timesteps=n_steps,
        save_interval=n_steps,
        random_seed=seed,
        device=device,
        optimize=optimize,
    )
    simulation._set_up_simulation(overwrite=False)
    data = deepcopy(simulation.initial_data).to(simulation.device)
    simulation.compile_model(data)
    _, forces = simulation.calculate_potential_and_forces(data)
    frames = {"positions": [], "velocities": [], "forces": [], "energy": []}
    for _ in range(n_steps):
        data, potential, forces = simulation.timestep(data, forces)
        frames["positions"].append(data[POSITIONS_KEY].detach().cpu().clone())
        frames["velocities"].append(data[VELOCITY_KEY].detach().cpu().clone())
        frames["forces"].append(forces.detach().cpu().clone())
        frames["energy"].append(potential.detach().cpu().clone())
        data.out = {}
    return {key: torch.stack(value) for key, value in frames.items()}


def mlcg_langevin_simulate(
    model: torch.nn.Module,
    configurations: List[AtomicData],
    *,
    beta: Union[float, Sequence[float]],
    dt: float,
    friction: float,
    n_steps: int,
    seed: int,
    device: str,
    dtype: torch.dtype,
    filename: str,
    optimize: Union[None, str, Dict[str, bool]] = None,
) -> Dict[str, torch.Tensor]:
    """Plain MLCG Langevin dynamics through ``simulate``, every step saved.

    Returns what MLCG exports, in the layout of
    :func:`mlcg_langevin_steps`. MLCG saves in float32 whatever the
    precision of the run, and its in-memory arrays are reset by the export,
    hence the files.
    """
    simulation = _langevin_simulation(
        model,
        configurations,
        beta=beta,
        dtype=dtype,
        filename=filename,
        friction=friction,
        dt=dt,
        n_timesteps=n_steps,
        save_interval=1,
        random_seed=seed,
        device=device,
        optimize=optimize,
        save_velocities=True,
        save_forces=True,
        save_energies=True,
    )
    simulation.simulate()

    def exported(name: str) -> torch.Tensor:
        return torch.as_tensor(np.load(f"{filename}_{name}_0000.npy"))

    def per_step(name: str) -> torch.Tensor:
        # [n_replicas, n_steps, n_atoms, 3] -> [n_steps, n_replicas * n_atoms, 3]
        return exported(name).transpose(0, 1).reshape(n_steps, -1, 3)

    return {
        "positions": per_step("coords"),
        "velocities": per_step("velocities"),
        "forces": per_step("forces"),
        "energy": exported("potential").transpose(0, 1),
    }
