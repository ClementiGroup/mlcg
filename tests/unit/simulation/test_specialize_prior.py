# Written with Claude Fable 5.2 (claude-fable-5-2).
"""Every prior class of ``to_reduce``: its specialised prior gives the
energies and forces of the unspecialised one, on the standard path and, for
a class with a flash path, on the flash path."""

import copy

import pytest
import torch
from torch_geometric.data.collate import collate

from mlcg.mol_utils import _ASE_prior_model
from mlcg.nn import GradientsOut, SumOut
from mlcg.nn.flash_models import enable_flash_kernels
from mlcg.nn.flash_models.path import registered_path
from mlcg.nn.prior import (
    Dihedral,
    GeneralAngles,
    GeneralBonds,
    HarmonicAngles,
    HarmonicBonds,
    HarmonicImpropers,
    PeriodicAngles,
    QuarticAngles,
    QuarticBonds,
    QuarticRawAngles,
    RestrictedQuartic,
    ShiftedHarmonicAnglesRaw,
)
from mlcg.nn.prior.harmonic import (
    HarmonicAnglesRaw,
    ShiftedPeriodicHarmonicImpropers,
)
from mlcg.simulation.specialize_prior import (
    StaticPrior,
    condense_all_priors_for_simulation,
    to_reduce,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def harmonic(u):
    return {"k": 1 + u(), "x_0": 2 * u()}


def quartic(u):
    ks = {f"k_{n}": u() for n in range(1, 5)}
    return {"ks": ks, "v_0": u(), "x_0": u()}


def fourier(u):
    return {"k1s": {"k1_1": u()}, "k2s": {"k2_1": u()}, "v_0": u()}


def restricted(u):
    coefficients = {key: u() for key in "abcd"}
    return {**coefficients, "k": 0.1 + 0.1 * u(), "v_0": u()}


# prior class -> (neighbour list, statistics of one bead-type tuple, kwargs)
PRIORS = {
    HarmonicBonds: ("bonds", harmonic, {}),
    GeneralBonds: ("bonds", harmonic, {"name": "bonds"}),
    QuarticBonds: ("bonds", quartic, {}),
    HarmonicAngles: ("angles", harmonic, {}),
    GeneralAngles: ("angles", harmonic, {"name": "angles"}),
    HarmonicAnglesRaw: ("angles", harmonic, {"name": "angles"}),
    ShiftedHarmonicAnglesRaw: ("angles", harmonic, {"name": "angles"}),
    QuarticAngles: ("angles", quartic, {}),
    QuarticRawAngles: ("angles", quartic, {}),
    PeriodicAngles: ("angles", fourier, {}),
    RestrictedQuartic: ("angles", restricted, {}),
    HarmonicImpropers: ("dihedrals", harmonic, {}),
    ShiftedPeriodicHarmonicImpropers: ("dihedrals", harmonic, {}),
    Dihedral: ("dihedrals", fourier, {"n_degs": 1}),
}


@pytest.fixture(scope="module")
def molecule():
    frames = _ASE_prior_model(sum_out=False)["data_list"]
    # the noise leaves angles within 0.015 rad of 0, where the restricted
    # potential diverges and float32 forces are further from float64 than
    # the tolerance
    pos = torch.stack([frame.pos for frame in frames])
    pos = pos.mean(0) + 0.25 * (pos - pos.mean(0))
    for frame, frame_pos in zip(frames, pos):
        frame.pos = frame_pos
    return frames


def build(prior_class, molecule):
    """A prior of ``prior_class`` with random parameters, and its frames."""
    neighbor_list, parameters, kwargs = PRIORS[prior_class]
    frames = copy.deepcopy(molecule)
    generator = torch.Generator().manual_seed(0)
    mapping = frames[0].neighbor_list[neighbor_list]["index_mapping"]
    types = frames[0].atom_types[mapping].T.tolist()
    statistics = {
        key: parameters(lambda: torch.rand((), generator=generator).item())
        for key in sorted({tuple(t) for t in types})
    }
    prior = prior_class(statistics, **kwargs)
    for frame in frames:
        frame.neighbor_list[prior.name] = frame.neighbor_list[neighbor_list]
    return GradientsOut(prior), frames


def outputs(model, frames, device):
    data, _, _ = collate(
        type(frames[0]), data_list=frames, increment=True, add_batch=True
    )
    out = model.eval().to(device)(data.to(device)).out
    (term,) = [value for value in out.values() if isinstance(value, dict)]
    return term["energy"], term["forces"]


CASES = [
    pytest.param(cls, flash, id=f"{cls.__name__}-{path}")
    for flash, path in ((False, "standard"), (True, "flash"))
    for cls in to_reduce.values()
    if not flash or registered_path(cls) is not None
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls, flash", CASES)
def test_specialized_matches_unspecialized(cls, flash, device, molecule):
    model, frames = build(cls, molecule)
    special, special_frames = condense_all_priors_for_simulation(
        SumOut(torch.nn.ModuleDict({model.name: model})), frames
    )
    (static,) = [m.model for m in special.models.values()]
    assert isinstance(static, StaticPrior)
    if flash:
        special = enable_flash_kernels(special)
    energy, forces = outputs(special, special_frames, device)
    reference_energy, reference_forces = outputs(model, frames, device)
    torch.testing.assert_close(energy, reference_energy)
    torch.testing.assert_close(forces, reference_forces, rtol=1e-5, atol=1e-4)


def test_two_classes_of_one_name_raise(molecule):
    quartic, frames = build(QuarticAngles, molecule)
    periodic, _ = build(PeriodicAngles, molecule)
    periodic.model.name = "periodic"
    for frame in frames:
        frame.neighbor_list["periodic"] = frame.neighbor_list["angles"]
    priors = SumOut(
        torch.nn.ModuleDict({"angles": quartic, "periodic": periodic})
    )
    with pytest.raises(RuntimeError, match="sharing a class name"):
        condense_all_priors_for_simulation(priors, frames)
