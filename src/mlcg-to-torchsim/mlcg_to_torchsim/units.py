# Written by Claude Fable 5.2 (claude-fable-5-2), an AI model by Anthropic.
"""MLCG simulation parameters as arguments of ``torch_sim.integrate``.

MLCG has no fixed units: ``dt``, ``beta``, ``friction`` and the masses only
have to be consistent with the model's energy and length. The step functions
of torch-sim are the same, but ``torch_sim.integrate`` takes a temperature in
kelvin and a timestep in picoseconds and converts them from metal units.
"""

from typing import Any, Dict, Optional, Sequence, Union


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

    ``beta`` is one value, or one per system: ``n_steps`` is then required,
    and the temperature has the shape ``[n_steps, n_systems]``.
    """
    raise NotImplementedError
