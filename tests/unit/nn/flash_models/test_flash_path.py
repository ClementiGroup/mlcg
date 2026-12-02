"""The flash path mechanism on a toy module: registration by exact type,
attaching, refusing, and what happens to a path when its module is saved,
copied, trained or reloaded."""

import copy
import io

import pytest
import torch

from mlcg.nn.flash_models import (
    FlashPath,
    attached_flash,
    enable_flash_kernels,
    flash_of,
    flash_path_for,
    prepare_flash_paths,
    registered_path,
)


class Scale(torch.nn.Module):
    """A block: multiplies by its weight (and by ``factor`` in a subclass)."""

    factor = 1.0

    def __init__(self, supported: bool = True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.supported = supported

    def forward(self, x, flash=None):
        if flash is not None:
            return attached_flash(self)(self, x)
        return self.factor * self.weight * x


class Net(torch.nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = torch.nn.ModuleList(blocks)

    def forward(self, x):
        if (flash := flash_of(self)) is not None:
            return flash(self, x)
        for block in self.blocks:
            x = block(x)
        return x


@flash_path_for(Scale)
class ScaleFlash(FlashPath):
    def __init__(self, block):
        super().__init__(block)
        self.register_buffer("table", None, persistent=False)

    @staticmethod
    def supports(block):
        return None if block.supported else "it is not supported"

    def drop_inference(self):
        self.table = None

    def forward(self, block, x):
        weight = block.weight if self.table is None else self.table
        return weight * x


@flash_path_for(Net)
class NetFlash(FlashPath):
    @staticmethod
    def supports(net):
        if all(flash_of(block) is not None for block in net.blocks):
            return None
        return "a block has no flash path"

    def prepare(self, net, data, num_knots=None, tolerance=1e-5):
        for block in net.blocks:
            flash_of(block).table = block.weight.detach().clone()

    def forward(self, net, x):
        for block in net.blocks:
            x = block(x, flash=True)
        return x


class Doubled(Scale):
    factor = 2.0


class ThinNet(Net):
    pass


def paths_of(model):
    return {
        name for name, m in model.named_modules() if flash_of(m) is not None
    }


def test_registration_is_by_exact_type():
    assert registered_path(Scale) is ScaleFlash
    assert registered_path(Doubled) is None
    with pytest.raises(ValueError, match="already has the flash path"):
        flash_path_for(Scale)(NetFlash)


def test_enable_attaches_children_first_and_is_idempotent():
    net = enable_flash_kernels(Net([Scale(), Scale()]))
    assert paths_of(net) == {"", "blocks.0", "blocks.1"}
    attached = [flash_of(m) for m in net.modules()]
    prepare_flash_paths(net, None)
    enable_flash_kernels(net)
    assert [flash_of(m) for m in net.modules()] == attached
    assert flash_of(net.blocks[0]).table is not None
    assert torch.equal(net(torch.ones(3)), 4 * torch.ones(3))
    enable_flash_kernels(net, False)
    assert paths_of(net) == set()
    assert "flash" not in net._modules


@pytest.mark.parametrize(
    "blocks, reason",
    [
        ([Scale(), Scale(supported=False)], "it is not supported"),
        ([Scale(), Doubled()], "Scale has a flash path, this subclass none"),
    ],
)
def test_refused_block_leaves_the_model_on_its_standard_path(blocks, reason):
    net = Net(blocks)
    expected = net(torch.ones(3))
    with pytest.warns(UserWarning, match=reason) as record:
        enable_flash_kernels(net)
    assert len(record) == 1
    assert "a block has no flash path" in str(record[0].message)
    assert paths_of(net) == set()
    assert torch.equal(net(torch.ones(3)), expected)


def test_subclass_is_registered_explicitly():
    thin = ThinNet([Scale()])
    with pytest.warns(UserWarning, match="Net has a flash path"):
        enable_flash_kernels(thin)
    assert paths_of(thin) == set()

    class Registered(Net):
        pass

    flash_path_for(Registered)(NetFlash)
    assert paths_of(enable_flash_kernels(Registered([Scale()]))) == {
        "",
        "blocks.0",
    }


def test_block_called_with_flash_needs_its_path():
    block = Scale()
    with pytest.raises(RuntimeError, match="enable_flash_kernels"):
        block(torch.ones(2), flash=True)
    enable_flash_kernels(block)
    assert torch.equal(block(torch.ones(2), flash=True), 2 * torch.ones(2))


@pytest.mark.parametrize("training", [True, False])
def test_path_starts_in_the_mode_of_its_module(training):
    net = enable_flash_kernels(Net([Scale()]).train(training))
    assert flash_of(net).training is training
    assert flash_of(net.blocks[0]).training is training


def test_saved_copied_trained_reloaded():
    net = enable_flash_kernels(Net([Scale(), Scale()]))
    prepare_flash_paths(net, None)
    standard_keys = set(Net([Scale(), Scale()]).state_dict())
    assert set(net.state_dict()) == standard_keys

    copied = copy.deepcopy(net)
    assert paths_of(copied) == paths_of(net)
    assert flash_of(copied.blocks[0]).table is not None
    assert flash_of(copied.blocks[0]).table is not flash_of(net.blocks[0]).table

    buffer = io.BytesIO()
    torch.save(net, buffer)
    buffer.seek(0)
    loaded = torch.load(buffer, weights_only=False)
    assert paths_of(loaded) == set()
    assert torch.equal(loaded(torch.ones(3)), net(torch.ones(3)))

    reloaded = copy.deepcopy(net)
    reloaded.load_state_dict(net.state_dict())
    net.train()
    for model in (net, reloaded):
        assert paths_of(model) == {"", "blocks.0", "blocks.1"}
        assert flash_of(model.blocks[0]).table is None


def test_scripted_submodule_is_skipped():
    """A TorchScript child keeps its children in another container."""
    model = torch.nn.Sequential(
        torch.jit.script(torch.nn.Linear(2, 2)), Net([Scale()])
    )
    enable_flash_kernels(model)
    prepare_flash_paths(model, None)
    assert paths_of(model) == {"1", "1.blocks.0"}
    enable_flash_kernels(model, False)
    assert paths_of(model) == set()
