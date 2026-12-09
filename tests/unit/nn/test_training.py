import logging
import warnings
from typing import Callable, NamedTuple, Optional

import pytest
import pytorch_lightning as pl
import torch
from ase.build import molecule
from torch_geometric.data.collate import collate
from torch_geometric.loader import DataLoader

import mlcg
from mlcg.data.atomic_data import AtomicData
from mlcg.geometry import Topology
from mlcg.data._keys import FORCE_KEY
from mlcg.nn import (
    CompiledTraining,
    CosineCutoff,
    GaussianBasis,
    GradientsOut,
    Loss,
    ForceMSE,
    StandardPaiNN,
    StandardSchNet,
    StandardSo3krates,
    optimize_for_training,
)
from mlcg.nn.mace import StandardMACE
from mlcg.pl import (
    PLModel,
    RegularizedPLModel,
    extract_model_from_checkpoint,
)
from mlcg.nn.flash_models import optimize_for_inference
from mlcg.nn import training
from mlcg.nn.training import _flatten, _unflatten

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOLERANCE = 1e-4
NAMES = ["CH3CH2NH2", "C6H6", "H2CO", "CH3COOH", "butadiene", "cyclobutane"]
TYPES = sorted({int(z) for n in NAMES for z in molecule(n).numbers})


def frames(names, seed=0, excluded_order=1):
    """Molecules with noisy positions and random forces; with
    ``excluded_order`` 2 their bonds are excluded pairs."""
    generator = torch.Generator().manual_seed(seed)
    frames = []
    for name in names:
        mol = molecule(name)
        pos = torch.tensor(mol.get_positions()).float()
        excluded = {}
        if excluded_order > 1:
            excluded["excluded_pairs"] = {
                "excluded_order": excluded_order,
                "index_mapping": Topology.from_ase(mol).bonds2torch(),
            }
        frames.append(
            AtomicData.from_points(
                pos=pos + 0.05 * torch.randn(pos.shape, generator=generator),
                atom_types=torch.tensor(mol.get_atomic_numbers()),
                forces=torch.randn(pos.shape, generator=generator),
                **excluded,
            )
        )
    return frames


def batch(names, seed=0, excluded_order=1):
    data, _, _ = collate(
        AtomicData,
        data_list=frames(names, seed, excluded_order),
        increment=True,
        add_batch=True,
    )
    return data.to(DEVICE)


def schnet(**kwargs):
    return StandardSchNet(
        rbf_layer=GaussianBasis(cutoff=CosineCutoff(0, 5), num_rbf=8),
        cutoff=CosineCutoff(0, 5),
        output_hidden_layer_widths=[8, 4],
        hidden_channels=16,
        embedding_size=20,
        num_filters=16,
        num_interactions=2,
        **kwargs,
    )


def painn():
    return StandardPaiNN(
        rbf_layer=GaussianBasis(cutoff=CosineCutoff(0, 5), num_rbf=8),
        cutoff=CosineCutoff(0, 5),
        output_hidden_layer_widths=[8, 4],
        hidden_channels=8,
        embedding_size=20,
        num_interactions=2,
    )


def so3krates():
    return StandardSo3krates(
        rbf_layer=GaussianBasis(cutoff=CosineCutoff(0, 5), num_rbf=8),
        cutoff=CosineCutoff(0, 5),
        output_hidden_layer_widths=[8, 4],
        hidden_channels=8,
        embedding_size=20,
        degrees=[1, 2],
        n_heads=2,
        num_interactions=1,
    )


def mace(hidden_irreps="16x0e", max_ell=1, correlation=2):
    return StandardMACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=max_ell,
        interaction_cls="mace.modules.blocks.RealAgnosticResidualInteractionBlock",
        interaction_cls_first="mace.modules.blocks.RealAgnosticResidualInteractionBlock",
        num_interactions=1,
        hidden_irreps=hidden_irreps,
        MLP_irreps="8x0e",
        avg_num_neighbors=9,
        correlation=correlation,
        gate=torch.nn.Tanh(),
        max_num_neighbors=1000,
        pair_repulsion=False,
        distance_transform=None,
        radial_MLP=[16, 16],
        radial_type="bessel",
        atomic_numbers=TYPES,
    )


class Changed(torch.nn.Module):
    """SchNet whose energy is replaced by ``change(module, data, energy)``."""

    def __init__(self, change):
        super().__init__()
        self.network, self.change = schnet(), change
        self.name = self.network.name

    def forward(self, data):
        data = self.network(data)
        out = data.out[self.name]
        out["energy"] = self.change(self, data, out["energy"])
        return data


class Case(NamedTuple):
    build: Callable[[], torch.nn.Module]
    steps: tuple  # (mode, names[, neighbour lists]); train, eval or eager
    flash: bool = False
    traceable: bool = True
    rejected: int = 0
    eval_matches: Optional[bool] = None
    warns: Optional[str] = None  # the one fallback warning expected


PRIOR = {
    "tag": "bonds",
    "index_mapping": torch.zeros(2, 3, dtype=torch.long, device=DEVICE),
}
THREE = NAMES[:3]
# two structures (``ptr`` has as many entries as there are coordinates),
# then a batch of other sizes
SIZES = (("train", NAMES[4:]), ("train", NAMES[:4]))
CASES = {
    "schnet": Case(schnet, SIZES),
    # the cap would cut the standard list: the flash path's must be used
    "flash_schnet_capped": Case(
        lambda: schnet(max_num_neighbors=4), SIZES, flash=True
    ),
    "schnet_excluded": Case(lambda: schnet(excluded_order=2), SIZES),
    "flash_schnet_excluded": Case(
        lambda: schnet(excluded_order=2), SIZES, flash=True
    ),
    "painn": Case(painn, SIZES),
    "so3krates": Case(so3krates, SIZES),
    # e3nn's TorchScript code fixes the traced sizes
    "mace_rejects_other_sizes": Case(
        mace, SIZES, rejected=1, warns="run eagerly"
    ),
    "mace_after_eager_calls": Case(
        lambda: mace("16x0e+16x1o", max_ell=2, correlation=3),
        (("eager", NAMES[:4]),) * 2 + (("train", NAMES[:4]),),
    ),
    "single_structure_rejected_warns_once": Case(
        schnet,
        (("train", THREE), ("train", NAMES[:1]), ("train", NAMES[:1])),
        rejected=2,
        warns="run eagerly",
    ),
    # a size of 1 is traced as a constant
    "single_structure_first_rejects_others": Case(
        schnet,
        (("train", NAMES[:1]), ("train", NAMES[:1]), ("train", THREE)),
        rejected=1,
        warns="run eagerly",
    ),
    "untraceable_trains_eagerly": Case(
        lambda: Changed(lambda m, d, e: e * 1 if d.pos.sum() > 0 else e),
        (("train", THREE),),
        traceable=False,
        warns="training eagerly",
    ),
    "unused_prior_lists_keep_the_graph": Case(
        schnet,
        (
            ("train", THREE, {"bonds": PRIOR}),
            ("train", NAMES[2:], {"bonds": PRIOR, "angles": PRIOR}),
        ),
    ),
    "validation_reuses_the_graph": Case(
        schnet,
        (
            ("eval", THREE),
            ("train", THREE),
            ("eval", THREE),
            ("eval", NAMES[2:]),
        ),
        eval_matches=True,
    ),
    "eval_dependent_model_validates_eagerly": Case(
        lambda: Changed(lambda m, d, e: e if m.training else 2 * e),
        (("train", THREE), ("eval", THREE)),
        eval_matches=False,
        warns="validating eagerly",
    ),
}


def force_loss_grads(forward, model, data):
    data = data.clone()
    data.out = {}
    forces = forward(data).out[model.name][FORCE_KEY]
    loss = (forces - data.forces).square().mean()
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return forces.detach(), grads


def assert_same(actual, expected):
    forces, grads = actual
    forces_ref, grads_ref = expected
    norm = lambda x, y: float((x - y).norm() / y.norm())
    assert norm(forces, forces_ref) < TOLERANCE
    for g, g_ref in zip(grads, grads_ref):
        if g is None and g_ref is None:
            continue
        g = torch.zeros_like(g_ref) if g is None else g
        g_ref = torch.zeros_like(g) if g_ref is None else g_ref
        if g_ref.norm() > 0:
            assert norm(g, g_ref) < TOLERANCE
        else:
            assert g.norm() == 0


@pytest.fixture
def full_float32():
    # the global setting, not the legacy allow_tf32 flag: mixing the two
    # makes Lightning's precision check raise under torch >= 2.9
    torch.set_float32_matmul_precision("highest")
    yield


def eval_forces(forward, model, data):
    data = data.clone()
    data.out = {}
    return forward(data).out[model.name][FORCE_KEY].detach()


def assert_matches_eager(forward, model, data, mode):
    if mode == "train":
        assert_same(
            force_loss_grads(forward, model, data),
            force_loss_grads(model, model, data),
        )
    else:
        expected = eval_forces(model, model, data)
        checked, eager = forward.eval_matches, []
        hook = model.register_forward_pre_hook(lambda *_: eager.append(1))
        actual = eval_forces(forward, model, data)
        hook.remove()
        assert not (checked and eager)  # once matched, the graph runs
        assert float((actual - expected).norm() / expected.norm()) < TOLERANCE


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_compiled_training(case, full_float32):
    """Each step of the case gives the eager forces (and parameter
    gradients in training); the graph exists once a training step ran on a
    traceable model; fallbacks are counted and warned once."""
    if case.flash and DEVICE == "cpu":
        pytest.skip("flash kernels need CUDA")
    torch.manual_seed(0)
    network = case.build()
    model = GradientsOut(network, targets=FORCE_KEY).to(DEVICE)
    forward = optimize_for_training(model, case.flash, compile=True)
    trained = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for mode, names, *neighbor_lists in case.steps:
            order = getattr(network, "excluded_order", 1)
            data = batch(names, excluded_order=order)
            data.neighbor_list = dict(*neighbor_lists)
            model.train(mode != "eval")
            if mode == "eager":
                force_loss_grads(model, model, data)
                continue
            assert_matches_eager(forward, model, data, mode)
            trained |= mode == "train"
            assert (forward.graph is not None) == (trained and case.traceable)
    fallbacks = [str(w.message) for w in caught if "eagerly" in str(w.message)]
    assert len(fallbacks) == (case.warns is not None)
    assert all(case.warns in message for message in fallbacks)
    assert forward.traceable == case.traceable
    assert forward.rejected_calls == case.rejected
    assert forward.eval_matches == case.eval_matches


def test_first_call_check_catches_wrong_gradients(monkeypatch, full_float32):
    monkeypatch.setattr(training, "_strip_detach", lambda graph: None)
    model = GradientsOut(schnet(), targets=FORCE_KEY).to(DEVICE).train()
    with pytest.raises(RuntimeError, match="parameter gradients"):
        force_loss_grads(CompiledTraining(model), model, batch(NAMES[:3]))


@pytest.mark.parametrize("module", [PLModel, RegularizedPLModel])
def test_lightning_modules_accept_optimize(module):
    loss = Loss(losses=[ForceMSE(force_kwd=FORCE_KEY)])
    for optimize in (None, {"compile": True}):
        model = GradientsOut(schnet(), targets=FORCE_KEY)
        lightning = module(model, loss, optimize=optimize)
        assert lightning.hparams.model is lightning.model  # see get_model
        assert isinstance(lightning.compiled, CompiledTraining) == bool(
            optimize
        )


def test_flatten_round_trip_keeps_none_leaves():
    data = batch(NAMES[:2])
    data.neighbor_list = {
        "prior": {
            "tag": "prior",
            "index_mapping": torch.zeros(2, 3, dtype=torch.long),
            "cell_shifts": None,
            "rcut": None,
            "extra": [None, torch.ones(3)],
        }
    }
    tensors, key = _flatten(data, {"prior"})
    fields, neighbor_lists = _unflatten(key, tensors)
    assert neighbor_lists["prior"]["cell_shifts"] is None
    assert neighbor_lists["prior"]["extra"][0] is None
    assert neighbor_lists["prior"]["extra"][1] is tensors[-1]
    assert fields["pos"] is data.pos


class AdamPLModel(PLModel):
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


def fit(module, epochs, root, ckpt_path=None):
    """Two batches per epoch, so checkpoints fall on epoch boundaries; the
    second holds one structure, which the compiled graph rejects."""
    loader = DataLoader(frames(NAMES[:3]), batch_size=2, shuffle=False)
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=epochs,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(root),
    )
    trainer.fit(module, loader, ckpt_path=ckpt_path)
    return trainer


def pl_module(optimize):
    torch.manual_seed(0)
    model = GradientsOut(schnet(), targets=FORCE_KEY)
    loss = Loss(losses=[ForceMSE(force_kwd=FORCE_KEY)])
    return AdamPLModel(model, loss, optimize=optimize)


@pytest.mark.skipif(DEVICE == "cpu", reason="flash kernels need CUDA")
def test_checkpoint_round_trip(tmp_path, full_float32, caplog):
    """Trained with flash + compile (versions, device and ``optimize``
    logged, then the rejected batches): training restarts from the
    checkpoint with any ``optimize``, and the extracted model is the
    standard one, ready for simulation."""
    optimize = {"flash": True, "compile": True}
    straight = pl_module(optimize)
    with caplog.at_level(logging.INFO):
        fit(straight, 2, tmp_path / "straight")
    assert straight.compiled.graph is not None
    assert straight.compiled.rejected_calls == 2
    versions = f"mlcg {mlcg.__version__}, torch {torch.__version__}, cuda:0"
    assert versions in caplog.text
    assert f"optimize={optimize!r}" in caplog.text
    assert "2 batches ran eagerly" in caplog.text

    first = pl_module(optimize)
    trainer = fit(first, 1, tmp_path / "first")
    ckpt = tmp_path / "epoch1.ckpt"
    trainer.save_checkpoint(ckpt)
    for resume_optimize in (None, optimize):
        resumed = pl_module(resume_optimize)
        fit(resumed, 2, tmp_path / "resumed", ckpt_path=str(ckpt))
        for (name, p), q in zip(
            resumed.model.named_parameters(), straight.model.parameters()
        ):
            assert float((p - q).norm() / q.norm()) < TOLERANCE, name

    extracted = extract_model_from_checkpoint(str(ckpt), None).to(DEVICE)
    assert type(extracted.model) is StandardSchNet
    trained = PLModel.load_from_checkpoint(str(ckpt)).model.to(DEVICE)
    data = batch(NAMES[:3])
    expected = trained.eval()(data.clone()).out[trained.name][FORCE_KEY]
    actual = extracted.eval()(data.clone()).out[extracted.name][FORCE_KEY]
    assert float((actual - expected).norm() / expected.norm()) < TOLERANCE

    inference, _ = optimize_for_inference(
        extracted, data.clone(), {"compile": False, "cuda_graph": False}
    )
    tabulated = inference(data.clone()).out[extracted.name][FORCE_KEY]
    assert float((tabulated - expected).norm() / expected.norm()) < TOLERANCE


def test_first_call_check_runs_without_tf32(monkeypatch):
    seen, check = [], CompiledTraining._check
    precision = torch.get_float32_matmul_precision
    monkeypatch.setattr(
        CompiledTraining,
        "_check",
        lambda self, *args: seen.append(precision()) or check(self, *args),
    )
    torch.set_float32_matmul_precision("high")
    try:
        model = GradientsOut(schnet(), targets=FORCE_KEY).to(DEVICE).train()
        force_loss_grads(CompiledTraining(model), model, batch(THREE))
        assert seen == ["highest"] and precision() == "high"
    finally:
        torch.set_float32_matmul_precision("highest")
