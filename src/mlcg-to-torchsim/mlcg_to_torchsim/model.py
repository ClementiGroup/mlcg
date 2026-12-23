"""An MLCG model as a torch-sim model."""

import weakref
from copy import copy, deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState

from mlcg.data._keys import (
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    ENERGY_KEY,
    FORCE_KEY,
    MASS_KEY,
    PBC_KEY,
    POSITIONS_KEY,
)
from mlcg.data.atomic_data import AtomicData
from mlcg.simulation.base import _Simulation
from mlcg.simulation.specialize_prior import (
    condense_all_priors_for_simulation,
)


class MLCGModel(ModelInterface):
    """An MLCG model that torch-sim can integrate.

    It evaluates the model on a fixed topology, the one of ``template``:
    the atom types, neighbor lists and replicas of a run cannot change.
    A state with another topology raises ``ValueError``. Only non-periodic
    systems are supported: a template with a cell or ``pbc`` raises
    ``NotImplementedError``.

    Parameters
    ----------
    model :
        The MLCG model. It is copied, the original is left as it is.
    template :
        Collated :class:`~mlcg.data.atomic_data.AtomicData` of all the
        replicas that are simulated together. It defines the topology. It
        is copied too.
    device :
        Device of the model and of the states it accepts. By default the
        device of ``template``.
    dtype :
        Floating point precision of the model and of the states it accepts.
    optimize :
        Inference speed-ups, as the ``optimize`` argument of the MLCG
        simulations: ``None``, ``"auto"`` or a dict, passed to
        :func:`mlcg.nn.flash_models.optimize_for_inference`.

    Attributes
    ----------
    optimize_report :
        What ``optimize_for_inference`` reported: the timings of
        ``optimize="auto"``, otherwise ``None``.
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
        if optimize not in (None, "auto") and not isinstance(optimize, dict):
            raise ValueError(
                f'`optimize` is None, "auto" or a dict, not {optimize!r}'
            )
        for key in (CELL_KEY, PBC_KEY):
            if template.get(key) is not None:
                raise NotImplementedError(
                    f"The template has `{key}`: MLCGModel does not support "
                    "periodic systems yet. For a non-periodic system leave "
                    f"`{CELL_KEY}` and `{PBC_KEY}` out of the data."
                )
        if template.get(BATCH_KEY) is None:
            raise ValueError(
                "The template has no `batch`: collate the replicas first, or "
                "use `MLCGModel.from_configurations`."
            )
        if device is None:
            device = template[POSITIONS_KEY].device

        # as _Simulation._attach_configurations; without the outputs of an
        # earlier evaluation, which cannot be copied
        data = copy(template)
        data.out = {}
        data = deepcopy(data).to(device=device)
        data[POSITIONS_KEY] = data[POSITIONS_KEY].to(dtype)
        if data.get(MASS_KEY) is not None:
            data[MASS_KEY] = data[MASS_KEY].to(dtype)
        self._data = data
        self._atom_types = data[ATOM_TYPE_KEY]
        self._batch = data[BATCH_KEY]
        self._n_atoms = data[POSITIONS_KEY].shape[0]
        self._n_systems = int(self._batch.max()) + 1

        # "cuda" becomes "cuda:0", which is what a state reports
        self._device = data[POSITIONS_KEY].device
        self._dtype = dtype
        self._compute_forces = True
        self._compute_stress = False
        self._memory_scales_with = "n_atoms"

        # as _Simulation._attach_model, on a copy
        model = deepcopy(model).eval().to(device=self._device, dtype=dtype)
        for param in model.parameters():
            param.requires_grad_(False)

        # as _Simulation.compile_model
        graphed = False
        if optimize is not None:
            from mlcg.nn.flash_models import (
                GraphedModel,
                optimize_for_inference,
            )

            with torch.enable_grad():
                model, self.optimize_report = optimize_for_inference(
                    model, data, dict(optimize) if optimize != "auto" else optimize
                )
            graphed = isinstance(model, GraphedModel)
        self._graphed_model = model if graphed else None
        self.model = model.model if graphed else model

        # the tensors of the last state that passed `check_state`
        self._checked: Optional[Tuple[Tuple[weakref.ref, ...], Tuple[int, ...]]]
        self._checked = None

        energy, forces = self._evaluate(data[POSITIONS_KEY])
        if not (torch.isfinite(energy).all() and torch.isfinite(forces).all()):
            raise RuntimeError(
                "Invalid values detected in the potential or the forces of "
                "the template."
            )
        if energy.shape != (self._n_systems,):
            raise ValueError(
                f"The model gives an energy of shape {tuple(energy.shape)} "
                f"for {self._n_systems} replicas, it must be "
                f"({self._n_systems},)."
            )
        if forces.shape != (self._n_atoms, 3):
            raise ValueError(
                f"The model gives forces of shape {tuple(forces.shape)}, "
                f"they must be ({self._n_atoms}, 3)."
            )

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
        if specialize_priors:
            # on a copy: condensing replaces modules of the model it is given
            model, configurations = condense_all_priors_for_simulation(
                deepcopy(model), configurations
            )
        _Simulation.validate_data_list(configurations)
        return cls(model, _Simulation.collate(configurations), **kwargs)

    def _mismatches(self, state: SimState) -> List[str]:
        """What the device, precision and shapes of ``state`` have that the
        template does not. Reads no tensor values, so it is free of host
        synchronisation and runs on every call."""
        found = []
        positions = state.positions
        if positions.device != self._device:
            found.append(f"device {positions.device}, expected {self._device}")
        if positions.dtype != self._dtype:
            found.append(f"dtype {positions.dtype}, expected {self._dtype}")
        if positions.shape != (self._n_atoms, 3):
            found.append(
                f"positions of shape {tuple(positions.shape)}, expected "
                f"({self._n_atoms}, 3)"
            )
        for name in ("atomic_numbers", "system_idx"):
            shape = getattr(state, name).shape
            if shape != (self._n_atoms,):
                found.append(
                    f"{name} of shape {tuple(shape)}, expected "
                    f"({self._n_atoms},)"
                )
        if state.cell.shape[0] != self._n_systems:
            found.append(
                f"{state.cell.shape[0]} systems, expected {self._n_systems} "
                "replicas"
            )
        return found

    def check_state(self, state: SimState) -> None:
        """Raises ``ValueError`` if ``state`` does not have the topology of
        the template, saying what differs."""
        found = self._mismatches(state)
        if not found:
            # values are only comparable on one device with one shape
            atom_types = state.atomic_numbers.to(self._atom_types.dtype)
            if not torch.equal(atom_types, self._atom_types):
                found.append(
                    "atomic_numbers that are not the atom types of the "
                    "template"
                )
            batch = state.system_idx.to(self._batch.dtype)
            if not torch.equal(batch, self._batch):
                found.append(
                    "system_idx that does not assign the atoms to the "
                    "replicas as the template does"
                )
            if state.pbc.any():
                found.append("periodic boundaries, the template has none")
        if found:
            raise ValueError(
                "The state does not match the template of this MLCGModel, "
                "which fixes the topology. The state has: "
                + "; ".join(found)
                + "."
            )

    def _check_once(self, state: SimState) -> None:
        """The cheap checks on every call, the full ``check_state`` only
        when the state's topology tensors are new or were written to."""
        tensors = (state.atomic_numbers, state.system_idx, state.pbc)
        versions = tuple(tensor._version for tensor in tensors)
        if (
            self._checked is not None
            and self._checked[1] == versions
            and all(
                ref() is tensor
                for ref, tensor in zip(self._checked[0], tensors)
            )
        ):
            found = self._mismatches(state)
            if found:
                # raises, with the full message
                self.check_state(state)
            return
        self.check_state(state)
        self._checked = (
            tuple(weakref.ref(tensor) for tensor in tensors),
            versions,
        )

    def _evaluate(
        self, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Potential and forces at ``positions``, as
        ``_Simulation.calculate_potential_and_forces``."""
        data = self._data
        # a new tensor on the same memory: the model sets `requires_grad`
        # on the positions it is given
        data[POSITIONS_KEY] = positions.detach()
        data.out = {}
        model = self.model if self._graphed_model is None else self._graphed_model
        # the forces are a gradient, whatever the caller's grad mode
        with torch.enable_grad():
            data = model(data)
        energy = data.out[ENERGY_KEY].detach()
        forces = data.out[FORCE_KEY].detach()
        return energy, forces

    def forward(self, state: SimState, **kwargs: Any) -> Dict[str, torch.Tensor]:
        """Energy of each system, ``[n_systems]``, and forces on each atom,
        ``[n_atoms, 3]``, both detached."""
        self._check_once(state)
        energy, forces = self._evaluate(state.positions)
        return {
            "energy": energy.to(self._dtype),
            "forces": forces.to(self._dtype),
        }
