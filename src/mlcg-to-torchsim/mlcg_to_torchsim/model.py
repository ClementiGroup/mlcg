# Written by Claude Fable 5.2 (claude-fable-5-2), an AI model by Anthropic.
"""An MLCG model as a torch-sim model."""

from typing import Any, Dict, List, Optional, Union

import torch
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState

from mlcg.data.atomic_data import AtomicData


class MLCGModel(ModelInterface):
    """An MLCG model that torch-sim can integrate.

    It evaluates the model on a fixed topology, the one of ``template``:
    the atom types, neighbor lists and replicas of a run cannot change.

    Parameters
    ----------
    model :
        The MLCG model. It is copied, the original is left as it is.
    template :
        Collated :class:`~mlcg.data.atomic_data.AtomicData` of all the
        replicas that are simulated together. It defines the topology.
    device :
        Device of the model and of the states it accepts. By default the
        device of ``template``.
    dtype :
        Floating point precision of the model and of the states it accepts.
    optimize :
        Inference speed-ups, as the ``optimize`` argument of the MLCG
        simulations: ``None``, ``"auto"`` or a dict, passed to
        :func:`mlcg.nn.flash_models.optimize_for_inference`.
    """

    requires_fixed_batch = True

    def __init__(
        self,
        model: torch.nn.Module,
        template: AtomicData,
        *,
        device: Union[torch.device, str, None] = None,
        dtype: torch.dtype = torch.float32,
        optimize: Union[None, str, Dict[str, bool]] = None,
    ):
        super().__init__()
        self.optimize_report: Optional[Dict[str, float]] = None
        raise NotImplementedError

    @classmethod
    def from_configurations(
        cls,
        model: torch.nn.Module,
        configurations: List[AtomicData],
        *,
        specialize_priors: bool = False,
        **kwargs: Any,
    ) -> "MLCGModel":
        """Builds the model from the list of replicas, as an MLCG simulation
        takes them. ``specialize_priors`` condenses the priors for these
        replicas first; ``kwargs`` are those of the constructor."""
        raise NotImplementedError

    def check_state(self, state: SimState) -> None:
        """Raises ``ValueError`` if ``state`` does not have the topology of
        the template, saying what differs."""
        raise NotImplementedError

    def forward(self, state: SimState, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Energy of each system, ``[n_systems]``, and forces on each atom,
        ``[n_atoms, 3]``, both detached."""
        raise NotImplementedError
