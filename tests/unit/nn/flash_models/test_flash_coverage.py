"""Every class with a registered flash path is compared with its standard
path here. A class registered without a case fails
``test_every_registered_class_has_a_case``: add a ``@case(NewClass)``
builder returning a standard model that contains it and a batch."""

import copy

import pytest
import torch
from torch_geometric.data.collate import collate

from mlcg.geometry import compute_statistics
from mlcg.mol_utils import MolDatabase, _ASE_prior_model
from mlcg.neighbor_list.neighbor_list import atomic_data2neighbor_list
from mlcg.nn import GradientsOut, SumOut
from mlcg.nn.cutoff import CosineCutoff, IdentityCutoff
from mlcg.nn.flash_models import enable_flash_kernels, flash_of
from mlcg.nn.flash_models.path import _PATHS
from mlcg.nn.prior import (
    Dihedral,
    GeneralAngles,
    GeneralBonds,
    HarmonicAngles,
    HarmonicBonds,
    Repulsion,
)
from mlcg.nn.radial_basis import ExpNormalBasis
from mlcg.nn.schnet import CFConv, RBFRegularizedSchNet, StandardSchNet
from mlcg.simulation import specialize_prior
from mlcg.simulation.specialize_prior import condense_all_priors_for_simulation

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
CASES = {}


def case(*classes):
    def register(build):
        CASES.update({cls: build for cls in classes})
        return build

    return register


GENERAL = {GeneralBonds: HarmonicBonds, GeneralAngles: HarmonicAngles}


def bonded(prior_class):
    built = _ASE_prior_model(sum_out=False)
    model = built["model"][GENERAL.get(prior_class, prior_class).name]
    # a general prior of the same name takes the harmonic one's parameters
    # and neighbour list
    model.model.__class__ = prior_class
    return model, built


def repulsion():
    data = MolDatabase().collated_data
    data.neighbor_list = {
        Repulsion.name: atomic_data2neighbor_list(
            data,
            4.0,
            self_interaction=False,
            max_num_neighbors=1000,
            nls_distance_method="torch",
        )
    }
    statistics = compute_statistics(
        data,
        Repulsion.name,
        1.6,
        Repulsion,
        bmin=0,
        bmax=10,
        fit_from_values=True,
    )
    return GradientsOut(Repulsion(statistics)), data


for prior_class in (HarmonicBonds, HarmonicAngles, Dihedral, *GENERAL):

    @case(prior_class)
    def build(prior_class=prior_class):
        model, built = bonded(prior_class)
        return model, built["collated_prior_data"]

    @case(getattr(specialize_prior, f"Static{prior_class.__name__}"))
    def build(prior_class=prior_class):
        model, built = bonded(prior_class)
        model, frames = condense_all_priors_for_simulation(
            SumOut(torch.nn.ModuleDict({model.name: model})),
            built["data_list"],
        )
        data, _, _ = collate(
            type(frames[0]), data_list=frames, increment=True, add_batch=True
        )
        return model, data


case(Repulsion)(repulsion)


@case(StandardSchNet, CFConv)
def schnet():
    torch.manual_seed(0)
    network = StandardSchNet(
        ExpNormalBasis(cutoff=5), IdentityCutoff(0, 5), [32, 32]
    )
    return GradientsOut(network, targets="forces"), MolDatabase().collated_data


@case(RBFRegularizedSchNet)
def regularized_schnet():
    torch.manual_seed(0)
    cutoff = CosineCutoff(0, 5)
    network = RBFRegularizedSchNet(
        ExpNormalBasis(cutoff, num_rbf=16),
        cutoff,
        [32],
        hidden_channels=32,
        embedding_size=25,
        num_filters=32,
    )
    return GradientsOut(network, targets="forces"), MolDatabase().collated_data


def registered():
    return [cls for cls in _PATHS if cls.__module__.startswith("mlcg.")]


def outputs(model, data):
    data = copy.copy(data)
    data.out = {}
    out = model(data).out
    return {
        f"{name} {key}": value
        for name, term in out.items()
        if isinstance(term, dict)
        for key, value in term.items()
        if key in ("energy", "forces")
    }


def test_every_registered_class_has_a_case():
    missing = [cls.__name__ for cls in registered() if cls not in CASES]
    assert not missing, f"no reference case in {__file__} for: {missing}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", CASES, ids=lambda cls: cls.__name__)
def test_flash_matches_standard(cls, device):
    model, data = CASES[cls]()
    model, data = model.eval().to(device), data.to(device)
    flash = enable_flash_kernels(copy.deepcopy(model))
    modules = [m for m in flash.modules() if type(m) is cls]
    assert modules and all(flash_of(m) is not None for m in modules)
    assert not any(flash_of(m) is not None for m in model.modules())
    standard, fast = outputs(model, data), outputs(flash, data)
    assert standard
    for key, value in standard.items():
        tolerance = {"rtol": 1e-5, "atol": 1e-4} if "forces" in key else {}
        torch.testing.assert_close(fast[key], value, **tolerance)
