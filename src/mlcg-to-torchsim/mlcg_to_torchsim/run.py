# Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""Simulations of an MLCG model with ``torch_sim.integrate``, in MLCG's
parameters."""

from typing import Any, List, Optional, Sequence, Union

import torch_sim as ts
from torch_sim.integrators.md import MDState
from torch_sim.recording import Recording
from torch_sim.state import SimState

from mlcg.data.atomic_data import AtomicData

from .model import MLCGModel
from .state import atomic_data_to_state
from .units import integrate_arguments


def _integrate(
    model: MLCGModel,
    configurations: Union[List[AtomicData], SimState],
    seed: Optional[int],
    **kwargs: Any,
) -> MDState:
    """``torch_sim.integrate`` without autobatching, from a copy of
    ``configurations`` whose random stream starts at ``seed``."""
    if isinstance(configurations, SimState):
        # a copy: the seed must not be set on the caller's state
        state = ts.initialize_state(configurations, model.device, model.dtype)
    else:
        state = atomic_data_to_state(
            configurations, device=model.device, dtype=model.dtype
        )
    # before `integrate` opens, and may overwrite, the trajectory files
    model.check_state(state)
    if seed is not None:
        state.rng = seed
    return ts.integrate(state, model, autobatcher=False, **kwargs)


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

    Parameters
    ----------
    model :
        The model, built for the replicas in ``configurations``.
    configurations :
        The replicas, or a torch-sim state of them, for example the one an
        earlier run returned. They are not modified. Velocities (momenta of
        a state) are the initial ones; without them torch-sim samples the
        momenta at ``beta``.
    dt, beta, friction :
        As in MLCG, in the units of the model. ``beta`` is one value or one
        per replica.
    n_steps :
        Number of steps.
    seed :
        Seed of the random stream. By default a state continues its own
        stream, and configurations get a seed from torch's global generator.
    trajectory :
        What to record, from ``torch_sim.recording.to_file`` or
        ``in_memory``.

    Returns
    -------
    The state after the last step. Passing it to another call without a
    ``seed`` continues the run.

    Notes
    -----
    With the same ``seed`` and the same initial velocities, the trajectory is
    that of ``LangevinSimulation`` with ``random_seed=seed``, up to rounding.
    Sampled velocities are reproducible too, but not those of MLCG:
    torch-sim draws them from the stream of the noise, MLCG from torch's
    global generator.

    ``torch_sim.integrate`` stores the temperature of every step, and with
    one ``beta`` per replica also of every replica: 8 bytes each in float64,
    so 8 GB for 1e7 steps of 100 replicas. Split such a run into several
    calls.
    """
    return _integrate(
        model,
        configurations,
        seed,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=n_steps,
        trajectory=trajectory,
        **integrate_arguments(
            dt=dt, beta=beta, friction=friction, n_steps=n_steps
        ),
    )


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
    """Constant energy dynamics (velocity Verlet).

    The arguments are those of :func:`run_langevin`. ``beta`` and ``seed``
    are only used to sample the momenta of configurations without
    velocities.

    torch-sim removes the centre-of-mass momentum of every replica at the
    start, also from given velocities: the run then starts from
    ``v - sum(m * v) / sum(m)`` and not from ``v``.
    """
    return _integrate(
        model,
        configurations,
        seed,
        integrator=ts.Integrator.nve,
        n_steps=n_steps,
        trajectory=trajectory,
        **integrate_arguments(dt=dt, beta=beta, n_steps=n_steps),
    )
