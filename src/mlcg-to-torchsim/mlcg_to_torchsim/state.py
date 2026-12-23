"""Conversion between MLCG ``AtomicData`` and torch-sim states.

==================  ================  =====================================
torch-sim           MLCG              Note
==================  ================  =====================================
``positions``       ``pos``
``masses``          ``masses``        optional in MLCG, required here
``atomic_numbers``  ``atom_types``    bead types, not elements
``system_idx``      ``batch``
``cell``            ``cell``          lattice vectors as columns in
                                      torch-sim and as rows in MLCG
``pbc``             ``pbc``
``momenta``         ``velocities``    ``momenta = masses * velocities``
==================  ================  =====================================
"""

from typing import List, Union

import torch
from torch_sim.integrators.md import MDState
from torch_sim.state import SimState

from mlcg.data._keys import (
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    MASS_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    VELOCITY_KEY,
)
from mlcg.data.atomic_data import AtomicData, get_num_graphs
from mlcg.simulation.base import _Simulation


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

    The state is on ``device``, by default the device of the data, and its
    floating point tensors have the precision ``dtype``. The velocities and
    the masses are cast to ``dtype`` before they are multiplied, as MLCG
    integrates in the precision of the run. The tensors of the state are
    copies, so integrating it leaves ``data`` as it is.

    The ``energy`` and ``forces`` of the ``MDState`` are zeros that stand in
    for the model's output: ``nvt_langevin_init``, ``nve_init`` and
    ``torch_sim.integrate`` evaluate the model and replace them. Do not
    pass the state directly to a step function such as
    ``nvt_langevin_step``, which takes its first half kick from the stored
    forces.

    The cell is transposed, since torch-sim stores the lattice vectors as
    columns and MLCG as rows. Data without a cell gets a zero cell, and
    data without periodic flags is not periodic. Periodic flags without a
    cell raise ``ValueError``.
    """
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            raise ValueError("The list of configurations is empty")
        data = _Simulation.collate(list(data))

    masses = data.get(MASS_KEY)
    if masses is None:
        raise ValueError(
            "The data has no masses, which torch-sim needs to integrate. "
            "Set the masses of every configuration."
        )
    positions = data[POSITIONS_KEY]
    if device is None:
        device = positions.device

    def floating(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().to(device=device, dtype=dtype, copy=True)

    positions = floating(positions)
    masses = floating(masses)
    n_atoms = positions.shape[0]
    n_systems = get_num_graphs(data)

    system_idx = data.get(BATCH_KEY)
    if system_idx is None:
        system_idx = torch.zeros(n_atoms, dtype=torch.long, device=device)
    else:
        system_idx = system_idx.to(device=device, copy=True)

    pbc = data.get(PBC_KEY)
    if pbc is None:
        pbc = torch.zeros((n_systems, 3), dtype=torch.bool, device=device)
    else:
        pbc = pbc.to(device=device, copy=True)
    cell = data.get(CELL_KEY)
    if cell is None:
        if bool(pbc.any()):
            raise ValueError("The data is periodic but has no cell")
        cell = torch.zeros((n_systems, 3, 3), dtype=dtype, device=device)
    else:
        # rows in MLCG, columns in torch-sim
        cell = floating(cell).mT.contiguous()

    fields = dict(
        positions=positions,
        masses=masses,
        cell=cell,
        pbc=pbc,
        # torch-sim keeps these as int32, see ``SimState.to``
        atomic_numbers=data[ATOM_TYPE_KEY].to(
            device=device, dtype=torch.int, copy=True
        ),
        system_idx=system_idx,
    )
    velocities = data.get(VELOCITY_KEY)
    if velocities is None:
        return SimState(**fields)
    return MDState(
        **fields,
        momenta=masses[:, None] * floating(velocities),
        energy=torch.zeros(n_systems, dtype=dtype, device=device),
        forces=torch.zeros_like(positions),
    )


def state_to_atomic_data(state: SimState, template: AtomicData) -> AtomicData:
    """A copy of ``template`` with the positions, and if present the
    velocities, cell and periodic flags, of ``state``.

    The velocities are written if the state has momenta; without them the
    copy keeps the velocities of the template, if it has any. The cell,
    transposed back to MLCG's rows, and the periodic flags are written if
    the template has them or the state is periodic, so that non-periodic
    data stays without a cell, as MLCG expects it.

    The copy is on the device of the state. What is written has the
    precision of the state, the rest of the template (masses, atom types,
    neighbor lists) keeps its own. The ``out`` of the copy is empty, since
    the outputs of the template belong to other positions. ``template`` is
    not modified and shares no memory with the copy.

    Raises ``ValueError`` if the state has another number of atoms or of
    systems than the template.
    """
    positions = state.positions
    n_atoms = template[POSITIONS_KEY].shape[0]
    if state.n_atoms != n_atoms:
        raise ValueError(
            f"The state has {state.n_atoms} atoms, the template {n_atoms}"
        )
    n_systems = get_num_graphs(template)
    if state.n_systems != n_systems:
        raise ValueError(
            f"The state has {state.n_systems} systems, the template "
            f"{n_systems}"
        )

    data = template.clone().to(positions.device)
    data.out = {}
    data[POSITIONS_KEY] = positions.detach().clone()
    momenta = getattr(state, "momenta", None)
    if momenta is not None:
        data[VELOCITY_KEY] = (momenta / state.masses[:, None]).detach()

    has_cell = template.get(CELL_KEY) is not None
    has_pbc = template.get(PBC_KEY) is not None
    if not (has_cell and has_pbc) and bool(state.pbc.any()):
        has_cell = has_pbc = True
    if has_cell:
        # columns in torch-sim, rows in MLCG
        data[CELL_KEY] = state.cell.detach().mT.clone(
            memory_format=torch.contiguous_format
        )
    if has_pbc:
        data[PBC_KEY] = state.pbc.clone()
    return data
