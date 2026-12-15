import copy
import torch
from torch_geometric.data.collate import collate
import pytest

from mlcg.nn.schnet import RBFRegularizedSchNet, StandardSchNet
from mlcg.nn.radial_basis import ExpNormalBasis
from mlcg.nn.gradients import GradientsOut, SumOut
from mlcg.nn.prior import HarmonicBonds
from mlcg.nn.flash_models import (
    enable_flash_kernels,
    flash_of,
    prepare_flash_paths,
)
from mlcg.nn.cutoff import IdentityCutoff
from mlcg.geometry import Topology
from mlcg.geometry.internal_coordinates import compute_distances
from mlcg.data.atomic_data import AtomicData
from mlcg.data._keys import ENERGY_KEY, FORCE_KEY
from mlcg.mol_utils import MolDatabase
from ase.build import molecule

standard_basis = ExpNormalBasis(cutoff=5)
standard_cutoff = IdentityCutoff(cutoff_lower=0, cutoff_upper=5)

# prepare some data with ASE

database = MolDatabase()


@pytest.mark.parametrize(
    "collated_data, out_keys, expected_shapes",
    [
        (
            database.collated_data,
            [ENERGY_KEY, FORCE_KEY],
            [database.energy_shape, database.force_shape],
        )
    ],
)
def test_prediction(collated_data, out_keys, expected_shapes):
    """Test to make sure that the output dictionary is properly populated
    and that the correspdonding shapes of the outputs are correct given the
    requested gradient targets.
    """
    test_flash_schnet = StandardSchNet(
        standard_basis, standard_cutoff, [128, 128]
    )
    enable_flash_kernels(test_flash_schnet)
    model = GradientsOut(test_flash_schnet, targets=FORCE_KEY).float()
    collated_data = model(collated_data)
    assert len(collated_data.out) != 0
    assert "SchNet" in collated_data.out.keys()
    for key, shape in zip(out_keys, expected_shapes):
        assert key in collated_data.out[model.name].keys()
        assert collated_data.out[model.name][key].shape == shape


@pytest.mark.parametrize(
    "collated_data, out_keys",
    [
        (
            database.collated_data,
            [ENERGY_KEY, FORCE_KEY],
        )
    ],
)
def test_flash_vs_normal(collated_data, out_keys):
    """Test to make sure that the standard schnet and the flash version
    output the same values up to a tolerance
    """
    test_flash_schnet = StandardSchNet(
        standard_basis, standard_cutoff, [128, 128]
    )
    enable_flash_kernels(test_flash_schnet)
    flash_model = GradientsOut(test_flash_schnet, targets=FORCE_KEY).float()
    test_schnet = StandardSchNet(standard_basis, standard_cutoff, [128, 128])
    # make them have the same parameters
    test_schnet.load_state_dict(flash_model.model.state_dict())
    normal_model = GradientsOut(test_schnet, targets=FORCE_KEY).float()
    out_flash = flash_model(collated_data)
    out_normal = normal_model(collated_data)
    for key in out_keys:
        torch.testing.assert_close(
            out_flash.out[flash_model.name][key],
            out_normal.out[normal_model.name][key],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels")
def test_flash_force_training_gradients():
    """Parameter gradients of a force loss (the double backward, through the
    radius graph used as its own transpose) are as close to the standard
    model in float64 as the standard model in float32 is."""
    models = [
        StandardSchNet(ExpNormalBasis(cutoff=5), standard_cutoff, [32, 32])
        for _ in range(3)
    ]
    for model in models[1:]:
        model.load_state_dict(models[0].state_dict())
    models[0].double()
    enable_flash_kernels(models[2])

    def grads(schnet):
        model = GradientsOut(schnet.cuda(), targets=FORCE_KEY)
        data = database.collated_data.clone().to("cuda")
        data.pos = data.pos.to(next(schnet.parameters()).dtype)
        forces = model(data).out[model.name][FORCE_KEY]
        forces.pow(2).sum().backward()
        return torch.cat(
            [p.grad.flatten().double() for p in schnet.parameters()]
        )

    reference, standard, flash = (grads(model) for model in models)
    # the standard float32 error varies by ~1.4x between runs (atomic sums;
    # tests_benchmarks/30_edges/grad_check.log)
    standard_error = (standard - reference).abs().max()
    assert (flash - reference).abs().max() <= 2 * standard_error


def random_batch(sizes, box, excluded_order):
    """Random beads in a cube of side ``box`` (a periodic cell from 10, twice
    the cutoff), chained ones excluded if ``excluded_order`` is 2."""
    points = []
    for n in sizes:
        extra = {}
        if box >= 10:
            extra = {
                "cell": box * torch.eye(3),
                "pbc": torch.ones(3, dtype=bool),
            }
        if excluded_order > 1:
            chain = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
            extra["excluded_pairs"] = {
                "excluded_order": excluded_order,
                "index_mapping": chain,
            }
        points.append(
            AtomicData.from_points(
                pos=box * torch.rand(n, 3),
                atom_types=torch.randint(1, 5, (n,)),
                **extra,
            )
        )
    return collate(AtomicData, points, increment=True, add_batch=True)[0]


def assert_same_list(nl, reference, data):
    def sorted_edges(nl):
        src, dst = nl["index_mapping"]
        order = torch.argsort(src * data.pos.shape[0] + dst)
        distances = compute_distances(
            data.pos, nl["index_mapping"], nl["cell_shifts"]
        )
        return nl["index_mapping"][:, order], distances[order]

    (edges, distances), (reference_edges, reference_distances) = map(
        sorted_edges, (nl, reference)
    )
    assert torch.equal(edges, reference_edges)
    torch.testing.assert_close(distances, reference_distances)
    assert nl["excluded_order"] == reference["excluded_order"]


def assert_reuse_matches_own_search(model, nl, data):
    assert model.model.is_nl_compatible(nl)

    def forces(neighbor_list):
        sample = data.clone()
        sample.neighbor_list = neighbor_list
        return model(sample).out[model.name][FORCE_KEY]

    torch.testing.assert_close(forces({model.name: nl}), forces({}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels")
@pytest.mark.parametrize("network", [StandardSchNet, RBFRegularizedSchNet])
@pytest.mark.parametrize(
    "box, excluded_order",
    [(3, 1), (10, 1), (3, 2)],
    ids=["open", "periodic", "excluded_pairs"],
)
def test_flash_search_and_its_list(network, box, excluded_order):
    """Batches with the bead count of the last one but larger graphs
    resize the search in train and eval mode (the standard energies, not
    NaN); the path's ``neighbor_list`` is the standard one, and the exact
    kernels give the same forces on it as on their own search."""
    torch.manual_seed(0)
    schnet = network(
        ExpNormalBasis(cutoff=5),
        standard_cutoff,
        [32, 32],
        excluded_order=excluded_order,
    ).cuda()
    flash = enable_flash_kernels(copy.deepcopy(schnet))
    model = GradientsOut(flash, targets=FORCE_KEY)
    for sizes, training in (([10, 10], True), ([5, 15], True), ([20], False)):
        flash.train(training)
        data = random_batch(sizes, box, excluded_order).to("cuda")
        energy = flash(data.clone()).out[flash.name][ENERGY_KEY]
        expected = schnet(data.clone()).out[schnet.name][ENERGY_KEY]
        torch.testing.assert_close(energy, expected)
        nl = flash_of(flash).neighbor_list(flash, data)[flash.name]
        assert_same_list(nl, schnet.neighbor_list(data, 5.0)[schnet.name], data)
        assert_reuse_matches_own_search(model, nl, data)


def test_flash_reaches_nested_modules():
    """Every module with a flash path gets its kernels, at any depth and
    inside containers without one (a SumOut of a plain dict in a
    Sequential)."""
    schnet = StandardSchNet(standard_basis, standard_cutoff, [128, 128])
    bonds = HarmonicBonds({(1, 6): {"k": 1.0, "x_0": 1.0}})
    model = torch.nn.Sequential(
        SumOut(
            {
                "SchNet": GradientsOut(schnet, targets=FORCE_KEY),
                "bonds": GradientsOut(bonds, targets=FORCE_KEY),
            }
        )
    )
    enable_flash_kernels(model)
    assert flash_of(schnet) is not None and flash_of(bonds) is not None
    assert all(
        flash_of(block.conv) is not None for block in schnet.interaction_blocks
    )


def _excluded_data(excluded_order):
    """Three molecules, their bonds stored once each as excluded pairs."""
    data_list = []
    for name in ["CH3CN", "C6H6", "trans-butane"]:
        mol = molecule(name)
        extra = {}
        if excluded_order > 1:
            extra["excluded_pairs"] = {
                "excluded_order": excluded_order,
                "index_mapping": Topology.from_ase(mol).bonds2torch(),
            }
        data_list.append(
            AtomicData.from_points(
                pos=torch.tensor(mol.get_positions()).float(),
                atom_types=torch.tensor(mol.get_atomic_numbers()),
                **extra,
            )
        )
    data, _, _ = collate(
        AtomicData, data_list=data_list, increment=True, add_batch=True
    )
    return data


def _excluded_models(excluded_order):
    schnet = StandardSchNet(
        standard_basis,
        standard_cutoff,
        [128, 128],
        excluded_order=excluded_order,
    )
    normal = GradientsOut(schnet, targets=FORCE_KEY).float()
    flash = enable_flash_kernels(copy.deepcopy(normal))
    return normal, flash


def test_flash_vs_normal_excluded_pairs():
    """The flash graph leaves out the excluded pairs as the standard
    neighbour list does: same energies and forces, which differ from those
    without exclusions."""
    data = _excluded_data(2)
    normal, flash = _excluded_models(2)
    out_normal = normal(copy.deepcopy(data)).out["SchNet"]
    out_flash = flash(copy.deepcopy(data)).out["SchNet"]
    for key in [ENERGY_KEY, FORCE_KEY]:
        torch.testing.assert_close(out_flash[key], out_normal[key])
    normal.model.excluded_order = 1
    full = normal(_excluded_data(1)).out["SchNet"][ENERGY_KEY]
    assert not torch.allclose(full, out_normal[ENERGY_KEY])


@pytest.mark.parametrize("model_order, data_order", [(2, 1), (1, 2), (3, 2)])
def test_flash_excluded_order_mismatch_raises(model_order, data_order):
    """Preparing checks the order; every call checks that the pairs are
    present exactly when the model excludes some (no host sync)."""
    _, flash = _excluded_models(model_order)
    data = _excluded_data(data_order)
    with pytest.raises(ValueError):
        prepare_flash_paths(flash.model, data)
    if (model_order > 1) != (data_order > 1):
        with pytest.raises(ValueError):
            flash(data)


def test_stored_exclusions():
    """prepare_inference stores the exclusion CSR: same graph as building
    it per call; other pairs of the same shape give NaN; pairs of another
    shape are built per call; train() drops it."""
    _, flash = _excluded_models(2)
    data = _excluded_data(2)
    model = flash.model
    pairs = data.excluded_pairs["index_mapping"]
    args = flash_of(model).radius_graph(model, data)[:2]
    prepare_flash_paths(model, data)
    assert flash_of(model).neighbors.exclusions is not None
    row_ptr, col, valid, _, _ = flash_of(model).radius_graph(model, data)
    assert torch.equal(row_ptr, args[0]) and valid.item() == 1.0
    assert torch.equal(col[: int(row_ptr[-1])], args[1][: int(row_ptr[-1])])
    data.excluded_pairs["index_mapping"] = pairs + 1
    assert flash_of(model).radius_graph(model, data)[2].isnan()
    data.excluded_pairs["index_mapping"] = pairs[:, 1:]
    assert flash_of(model).radius_graph(model, data)[2].item() == 1.0
    flash.train()
    assert flash_of(model).neighbors.exclusions is None
    _, flash = _excluded_models(1)
    prepare_flash_paths(flash.model, AtomicData())
    assert flash_of(flash.model).neighbors.exclusions is None


def test_flash_training_checks_excluded_order():
    """Training without a neighbour list in the data checks the order of
    its excluded pairs, as the standard model does."""
    normal, flash = _excluded_models(3)
    data = _excluded_data(2)
    for model in (normal, flash):
        with pytest.raises(ValueError):
            model(copy.deepcopy(data))


def test_flash_without_triton():
    """On an install without triton (a CPU-only torch) mlcg imports and the
    flash path runs the CPU versions of its ops: ``test_flash_vs_normal``
    passes in a process where triton can't be imported."""
    import os
    import subprocess
    import sys

    code = (
        "import sys, pytest;"
        "sys.modules['triton'] = sys.modules['triton.language'] = None;"
        f"sys.exit(pytest.main([{__file__!r}, '-q', '-p', 'no:cacheprovider',"
        "'-k', 'test_flash_vs_normal and not excluded']))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
