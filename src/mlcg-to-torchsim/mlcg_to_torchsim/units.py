"""MLCG simulation parameters as arguments of ``torch_sim.integrate``.

MLCG has no fixed units: ``dt``, ``beta``, ``friction`` and the masses only
have to be consistent with the model's energy and length. The step functions
of torch-sim are the same, but ``torch_sim.integrate`` takes a temperature in
kelvin and a timestep in picoseconds and converts them from metal units.
"""

import math
from typing import Any, Dict, Optional, Sequence, Union

import torch
from torch_sim.units import MetalUnits

#: What ``torch_sim.integrate`` multiplies its ``timestep`` by.
TIME_FACTOR = float(MetalUnits.time)
#: What ``torch_sim.integrate`` multiplies its ``temperature`` by.
TEMPERATURE_FACTOR = float(MetalUnits.temperature)
#: What ``torch_sim.integrate`` multiplies the ``gamma`` of the Langevin
#: integrator by (the factor of its ``InverseTimeArg`` annotation).
GAMMA_FACTOR = float(1 / MetalUnits.time)


def integrate_arguments(
    *,
    dt: float,
    beta: Union[float, Sequence[float]],
    friction: Optional[float] = None,
    n_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """``timestep``, ``temperature`` and, with ``friction``, ``gamma`` to
    pass to ``torch_sim.integrate`` so that it integrates with MLCG's ``dt``,
    ``beta`` and ``friction``.

    ``torch_sim.integrate`` multiplies these arguments by the factors above
    before it calls the step function, so they are divided out here. The
    step function then gets ``dt``, ``kT = 1 / beta`` and ``gamma =
    friction`` back to within rounding (about one unit in the last place of
    the precision of the state), not exactly.

    ``beta`` is one value, or one per system: ``n_steps`` is then required,
    and the temperature is a float64 tensor of shape ``[n_steps,
    n_systems]``, the same in every row. A 1D temperature would be read as
    one per step or one per system depending on its length, which is
    ambiguous when ``n_steps`` equals the number of systems. For ``n_steps =
    0`` the tensor has one row, which is what ``torch_sim.integrate`` asks
    for to initialize the state. The rows share their memory, so the tensor
    costs the same for any number of steps, and must not be written to in
    place.

    Raises ``ValueError`` if ``dt`` or a ``beta`` is not positive and
    finite, if ``friction`` is negative, and for a per-system ``beta``
    without ``n_steps``.
    """
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt must be positive and finite, got {dt}")
    arguments: Dict[str, Any] = {"timestep": dt / TIME_FACTOR}

    betas = torch.as_tensor(beta, dtype=torch.float64).detach().cpu()
    if betas.ndim > 1 or betas.numel() == 0:
        raise ValueError(
            "beta must be one value or one per system, got the shape "
            f"{tuple(betas.shape)}"
        )
    if not bool((torch.isfinite(betas) & (betas > 0)).all()):
        raise ValueError(f"beta must be positive and finite, got {beta}")
    if betas.ndim == 0:
        arguments["temperature"] = 1.0 / (betas.item() * TEMPERATURE_FACTOR)
    else:
        if n_steps is None:
            raise ValueError(
                "n_steps is required with one beta per system: the "
                "temperature of torch_sim.integrate is then given for "
                "every step"
            )
        if n_steps < 0:
            raise ValueError(f"n_steps must not be negative, got {n_steps}")
        temperatures = 1.0 / (betas * TEMPERATURE_FACTOR)
        arguments["temperature"] = temperatures.unsqueeze(0).expand(
            max(int(n_steps), 1), -1
        )

    if friction is not None:
        friction = float(friction)
        if not (math.isfinite(friction) and friction >= 0):
            raise ValueError(
                f"friction must be finite and not negative, got {friction}"
            )
        arguments["gamma"] = friction / GAMMA_FACTOR
    return arguments
