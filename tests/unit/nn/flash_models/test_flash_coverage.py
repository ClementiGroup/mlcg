"""Every class with a registered flash path is compared with its standard
path here. A class registered without a case fails
``test_every_registered_class_has_a_case``: add a ``@case(NewClass)``
builder returning a standard model that contains it and a batch."""

import copy
import itertools

import pytest
import torch
from torch_geometric.data.collate import collate

from mlcg.geometry import compute_statistics
from mlcg.mol_utils import MolDatabase, _ASE_prior_model
from mlcg.neighbor_list.neighbor_list import atomic_data2neighbor_list
from mlcg.nn import GradientsOut, NeighborSharingSumOut, SumOut
from mlcg.nn.cutoff import CosineCutoff, IdentityCutoff
from mlcg.nn.flash_models import enable_flash_kernels, flash_of
from mlcg.nn.flash_models.inference import (
    capture_cuda_graph,
    prepare_for_inference,
)
from mlcg.nn.flash_models.path import _PATHS, prepare_flash_paths
from mlcg.nn.kernels import RadiusCSR
from mlcg.nn.prior import (
    CutoffExpRepulsion,
    CutoffRepulsion,
    Dihedral,
    ExpRepulsion,
    GeneralAngles,
    GeneralBonds,
    HarmonicAngles,
    HarmonicBonds,
    HarmonicImpropers,
    PeriodicAngles,
    QuarticAngles,
    QuarticBonds,
    QuarticRawAngles,
    Repulsion,
    RestrictedQuartic,
    ScaledCutoffExpRepulsion,
)
from mlcg.nn.prior.harmonic import (
    HarmonicAnglesRaw,
    ShiftedHarmonicAnglesRaw,
    ShiftedPeriodicHarmonicImpropers,
)
from mlcg.nn.prior.repulsion import FastCutoffExpRepulsion, FastCutoffRepulsion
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


def power(u):
    return {"sigma": 1 + u()}


def exp(u):
    return {"alpha": 6 + u(), "r_0": 1 + u()}


# prior class -> (neighbour list, statistics of one bead-type tuple, kwargs);
# the cutoffs split the pairs into inside and outside
HANDMADE = {
    HarmonicAnglesRaw: ("angles", harmonic, {"name": "angles"}),
    ShiftedHarmonicAnglesRaw: ("angles", harmonic, {"name": "angles"}),
    HarmonicImpropers: ("dihedrals", harmonic, {}),
    ShiftedPeriodicHarmonicImpropers: ("dihedrals", harmonic, {}),
    QuarticBonds: ("bonds", quartic, {}),
    QuarticAngles: ("angles", quartic, {}),
    QuarticRawAngles: ("angles", quartic, {}),
    PeriodicAngles: ("angles", fourier, {}),
    RestrictedQuartic: ("angles", restricted, {}),
    CutoffRepulsion: ("repulsion", power, {"cutoff": 2.5}),
    ExpRepulsion: ("repulsion", exp, {}),
    CutoffExpRepulsion: ("repulsion", exp, {"cutoff": 2.5}),
    ScaledCutoffExpRepulsion: (
        "repulsion",
        exp,
        {"cutoff": 2.5, "scale_factor": 0.7},
    ),
}


def handmade(prior_class):
    neighbor_list, parameters, kwargs = HANDMADE[prior_class]
    if neighbor_list == "repulsion":
        built = {"collated_prior_data": repulsion_data()}
    else:
        built = _ASE_prior_model(sum_out=False)
        # the noise leaves angles within 0.015 rad of 0, where the restricted
        # potential diverges and the standard float32 forces are themselves
        # further from float64 than the tolerance
        data = built["collated_prior_data"]
        pos = data.pos.view(built["num_examples"], -1, 3)
        data.pos = (pos.mean(0) + 0.25 * (pos - pos.mean(0))).view(-1, 3)
        for frame, frame_pos in zip(built["data_list"], data.pos.view_as(pos)):
            frame.pos = frame_pos.clone()
    data = built["collated_prior_data"]
    generator = torch.Generator().manual_seed(0)
    types = data.atom_types[data.neighbor_list[neighbor_list]["index_mapping"]]
    statistics = {
        key: parameters(lambda: torch.rand((), generator=generator).item())
        for key in {tuple(t) for t in types.T.tolist()}
    }
    prior = prior_class(statistics, **kwargs)
    for frame in (data, *built.get("data_list", ())):
        frame.neighbor_list[prior.name] = frame.neighbor_list[neighbor_list]
    return GradientsOut(prior), built


def bonded(prior_class):
    if prior_class in HANDMADE:
        return handmade(prior_class)
    built = _ASE_prior_model(sum_out=False)
    model = built["model"][GENERAL.get(prior_class, prior_class).name]
    # a general prior of the same name takes the harmonic one's parameters
    # and neighbour list
    model.model.__class__ = prior_class
    return model, built


def repulsion_data():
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
    return data


def repulsion():
    data = repulsion_data()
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


for prior_class in (
    HarmonicBonds,
    HarmonicAngles,
    Dihedral,
    *GENERAL,
    *HANDMADE,
):

    @case(prior_class)
    def build(prior_class=prior_class):
        model, built = bonded(prior_class)
        return model, built["collated_prior_data"]

    static = getattr(specialize_prior, f"Static{prior_class.__name__}", None)
    if static:

        @case(static)
        def build(prior_class=prior_class):
            model, built = bonded(prior_class)
            model, frames = condense_all_priors_for_simulation(
                SumOut(torch.nn.ModuleDict({model.name: model})),
                built["data_list"],
            )
            data, _, _ = collate(
                type(frames[0]),
                data_list=frames,
                increment=True,
                add_batch=True,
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


SHARED = {FastCutoffRepulsion: power, FastCutoffExpRepulsion: exp}

for prior_class in SHARED:

    @case(prior_class)
    def build(prior_class=prior_class):
        """A SchNet and a repulsion on its neighbour list, without the
        pairs of consecutive beads."""
        network, data = schnet()
        types = data.atom_types.unique().tolist()
        generator = torch.Generator().manual_seed(0)
        statistics = {
            key: SHARED[prior_class](
                lambda: torch.rand((), generator=generator).item()
            )
            for key in itertools.product(types, types)
        }
        prior = GradientsOut(prior_class(statistics, cutoff=5.0))
        first = torch.arange(data.pos.shape[0] - 1)
        first = first[data.batch[:-1] == data.batch[1:]]
        data.neighbor_list[prior.name] = {
            "index_mapping_exclusions": torch.stack([first, first + 1])
        }
        models = torch.nn.ModuleDict({network.name: network, prior.name: prior})
        model = NeighborSharingSumOut(network.name, models, [prior.name])
        return model, data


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


BOX = torch.tensor([12.0, 13.0, 14.0])  # over twice the networks' cutoff


def in_a_box(data):
    """``data`` in orthorhombic cells, three sizes over the graphs, with its
    positions wrapped into them, so that interacting beads sit on opposite
    faces."""
    num_graphs = int(data.batch.max()) + 1
    lengths = BOX + 0.5 * (torch.arange(num_graphs) % 3)[:, None]
    data.cell = torch.diag_embed(lengths)
    data.pbc = torch.ones(num_graphs, 3, dtype=torch.bool)
    data.pos = data.pos % lengths[data.batch]
    return data


def outputs64(model, data):
    data = copy.copy(data)
    data.pos, data.cell = data.pos.double(), data.cell.double()
    return outputs(copy.deepcopy(model).double(), data)


def assert_matches(fast, standard, reference=None):
    """``fast`` against ``standard``: energies to float32 rounding, forces
    within 1e-4. With a float64 ``reference``, for periodic data, the forces
    within twice the standard path's own error instead: the wrapped
    positions cost both paths float32 digits (dihedral forces of the
    standard path: 1.2e-3 from float64, against 1.9e-4 unwrapped)."""
    for key, value in standard.items():
        if "forces" not in key:
            torch.testing.assert_close(fast[key], value)
        elif reference is None:
            torch.testing.assert_close(fast[key], value, rtol=1e-5, atol=1e-4)
        else:
            eager = (value - reference[key]).abs().max()
            error = (fast[key] - reference[key]).abs().max()
            assert error <= max(2 * eager, 1e-4), key


def test_every_registered_class_has_a_case():
    missing = [cls.__name__ for cls in registered() if cls not in CASES]
    assert not missing, f"no reference case in {__file__} for: {missing}"


@pytest.mark.parametrize("periodic", [False, True], ids=["open", "periodic"])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", CASES, ids=lambda cls: cls.__name__)
def test_flash_matches_standard(cls, device, periodic):
    model, data = CASES[cls]()
    data = in_a_box(data) if periodic else data
    model, data = model.eval().to(device), data.to(device)
    flash = enable_flash_kernels(copy.deepcopy(model))
    modules = [m for m in flash.modules() if type(m) is cls]
    assert modules and all(flash_of(m) is not None for m in modules)
    assert not any(flash_of(m) is not None for m in model.modules())
    standard, fast = outputs(model, data), outputs(flash, data)
    assert standard
    assert_matches(fast, standard, outputs64(model, data) if periodic else None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_periodic_priors_in_a_cuda_graph():
    """Priors on periodic data synchronize nowhere with the host: prepared
    for inference, they are captured in a CUDA graph."""
    built = _ASE_prior_model(sum_out=False)
    model = SumOut(torch.nn.ModuleDict(dict(built["model"]))).to("cuda")
    data = in_a_box(built["collated_prior_data"]).to("cuda")
    graphed = capture_cuda_graph(prepare_for_inference(model, data), data)
    assert graphed is not None
    standard, fast = outputs(model.eval(), data), outputs(graphed, data)
    assert_matches(fast, standard, outputs64(model, data))


def test_priors_refuse_a_cell_out_of_reduced_form():
    """The kernels' minimum image needs a reduced cell: preparing raises,
    and a call gives NaN energies, not wrong ones."""
    model, data = CASES[HarmonicBonds]()
    data = in_a_box(data)
    data.cell[:, 0, 1] = 1.0
    flash = enable_flash_kernels(copy.deepcopy(model))
    assert all(v.isnan().all() for v in outputs(flash, data).values())
    with pytest.raises(ValueError, match="reduced form"):
        prepare_flash_paths(flash, data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("cls", SHARED, ids=lambda cls: cls.__name__)
def test_shared_neighbor_list_is_searched_once(cls, periodic, monkeypatch):
    """Prepared for inference, the network and the repulsion on its list
    read the CSR of one flash search, without a host sync: a CUDA graph is
    captured."""
    model, data = CASES[cls]()
    model, data = model.eval().to("cuda"), data.to("cuda")
    if periodic:
        num_graphs = len(data.ptr) - 1
        data.cell = 30 * torch.eye(3, device="cuda").repeat(num_graphs, 1, 1)
        data.pbc = torch.ones(num_graphs, 3, dtype=bool, device="cuda")
    fast = prepare_for_inference(model, data)
    graphed = capture_cuda_graph(fast, data)
    assert graphed is not None
    searches = []
    search = RadiusCSR.forward
    monkeypatch.setattr(
        RadiusCSR,
        "forward",
        lambda self, *args: searches.append(1) or search(self, *args),
    )
    standard, flash = outputs(model, data), outputs(fast, data)
    assert len(searches) == 1
    for values in (flash, outputs(graphed, data)):
        for key, value in standard.items():
            tolerance = {"rtol": 1e-5, "atol": 1e-4} if "forces" in key else {}
            torch.testing.assert_close(values[key], value, **tolerance)


# one class per prior kernel file and option not compiled in
# tests/unit/nn/kernels/models/test_priors.py
COMPILED = (
    ShiftedHarmonicAnglesRaw,
    ShiftedPeriodicHarmonicImpropers,
    specialize_prior.StaticHarmonicImpropers,
    QuarticBonds,
    QuarticAngles,
    QuarticRawAngles,
    PeriodicAngles,
    RestrictedQuartic,
    CutoffRepulsion,
    ExpRepulsion,
    CutoffExpRepulsion,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cls", COMPILED, ids=lambda cls: cls.__name__)
def test_compiled_flash_matches_standard(cls):
    model, data = CASES[cls]()
    model, data = model.eval().to("cuda"), data.to("cuda")
    flash = torch.compile(enable_flash_kernels(copy.deepcopy(model)))
    standard, fast = outputs(model, data), outputs(flash, data)
    for key, value in standard.items():
        tolerance = {"rtol": 1e-5, "atol": 1e-4} if "forces" in key else {}
        torch.testing.assert_close(fast[key], value, **tolerance)
