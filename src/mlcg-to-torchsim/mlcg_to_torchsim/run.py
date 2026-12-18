# Written by Claude Fable 5.2 (claude-fable-5-2), an AI model by Anthropic.
"""Simulations of an MLCG model with ``torch_sim.integrate``, in MLCG's
parameters."""

from typing import List, Optional, Sequence, Union

from torch_sim.integrators.md import MDState
from torch_sim.recording import Recording
from torch_sim.state import SimState

from mlcg.data.atomic_data import AtomicData

from .model import MLCGModel


def run_langevin(
    model: MLCGModel,
    configurations: Union[List[AtomicData], SimState],
    *,
    dt: float,
    beta: Union[float, Sequence[float]],
    friction: float,
    n_steps: int,
    seed: Optional[int] = None,
    trajectory: Optional[Recording] = None,
) -> MDState:
    """Langevin dynamics (BAOAB), the scheme of
    :class:`mlcg.simulation.langevin.LangevinSimulation`.

    Configurations with velocities start from them, otherwise torch-sim
    samples the momenta at ``beta``. ``seed`` seeds the noise.
    """
    raise NotImplementedError


def run_nve(
    model: MLCGModel,
    configurations: Union[List[AtomicData], SimState],
    *,
    dt: float,
    beta: Union[float, Sequence[float]],
    n_steps: int,
    seed: Optional[int] = None,
    trajectory: Optional[Recording] = None,
) -> MDState:
    """Constant energy dynamics (velocity Verlet). ``beta`` is only used to
    sample the momenta of configurations without velocities."""
    raise NotImplementedError
