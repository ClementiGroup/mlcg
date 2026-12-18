# Written by Claude Fable 5.2 (claude-fable-5-2), an AI model by Anthropic.
"""Conversion between MLCG ``AtomicData`` and torch-sim states."""

from typing import List, Union

import torch
from torch_sim.integrators.md import MDState
from torch_sim.state import SimState

from mlcg.data.atomic_data import AtomicData


def atomic_data_to_state(
    data: Union[AtomicData, List[AtomicData]],
    *,
    device: Union[torch.device, str, None] = None,
    dtype: torch.dtype = torch.float32,
) -> Union[SimState, MDState]:
    """The torch-sim state of ``data``, a collated ``AtomicData`` or the list
    of replicas.

    Data with velocities gives an ``MDState`` with the corresponding
    momenta, which the torch-sim integrators start from without sampling
    new ones. Data without a cell gives a non-periodic state. Raises
    ``ValueError`` without masses.
    """
    raise NotImplementedError


def state_to_atomic_data(state: SimState, template: AtomicData) -> AtomicData:
    """A copy of ``template`` with the positions, and if present the
    velocities, cell and periodic flags, of ``state``."""
    raise NotImplementedError
