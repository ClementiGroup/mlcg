import torch
import pytorch_lightning as pl
from pytorch_lightning.utilities.rank_zero import rank_zero_info
from .. import __version__
from ..utils import detect_nan_parameters
from typing import Optional, Tuple
from copy import deepcopy

from ..data import AtomicData
from ..data._keys import N_ATOMS_KEY
from ..nn import (
    Loss,
    GradientsOut,
    enable_flash_kernels,
    optimize_for_training,
)


def get_class_from_str(class_path):
    class_module, class_name = class_path.rsplit(".", 1)
    module = __import__(class_module, fromlist=[class_name])
    args_class = getattr(module, class_name)
    return args_class


class PLModel(pl.LightningModule):
    """PL interface to train with models defined in :ref:`mlcg.nn`.

    Parameters
    ----------

        model:
            instance of a model class from :ref:`mlcg.nn`.
        loss:
            instance of :ref:`mlcg.nn.Loss`.
        optimize:
            optional keyword arguments of :func:`mlcg.nn.optimize_for_training`,
            e.g. ``{flash: true, compile: true}``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        loss: Loss,
        optimize: Optional[dict] = None,
    ) -> None:
        """ """

        super(PLModel, self).__init__()

        self.save_hyperparameters(logger=False)
        self.model = model
        forward = optimize_for_training(model, **(optimize or {}))
        self.compiled = None if forward is model else forward
        self.loss = loss
        self.validation_step_outputs = []

        self.derivative = getattr(self.model, "derivative", False)
        for module in self.modules():
            if isinstance(module, GradientsOut):
                self.derivative = True

    def on_fit_start(self):
        rank_zero_info(
            f"mlcg {__version__}, torch {torch.__version__}, {self.device}: "
            f"training with optimize={self.hparams.get('optimize')!r}"
        )

    def on_fit_end(self):
        if self.compiled is not None and self.compiled.rejected_calls:
            rank_zero_info(
                f"{self.compiled.rejected_calls} batches ran eagerly, outside "
                "the compiled training graph"
            )

    def on_train_epoch_start(self):
        # this can avoid growing VRAM usage after 1 epoch
        # so that we can maximize the batch size quickly on a GPU
        # by the success of first several training steps
        torch.cuda.empty_cache()

    def on_train_epoch_end(self):
        # instead of checking it after every training step, which is costly
        detect_nan_parameters(self.model)

    def on_validation_epoch_end(self):
        # we calculate the epochal validation loss that is compatible with
        # the original loss calculation for combined metasets (which is still used for training)
        # i.e., a weighted mean with batch size for each metaset as weight
        with torch.no_grad():
            out = torch.tensor(
                self.validation_step_outputs,
                device=self.device,
            )  # shape (N_metasets, N_batches, 2)
            # if metasets are not used, or if just one metaset is used,
            # adjust the shape accordingly:
            if len(out.shape) != 3:
                out = out.view(1, *out.shape)
            out = (
                out[:, :, 0]
                * out[:, :, 1]
                / out[:, :, 1].sum(axis=0, keepdim=True)
            )
            out = out.sum(axis=0)  # shape (N_batches,)
            out = out.mean()
        # in ddp this will be run separately on different processes
        # therefore we need to synchronize (sync_dist=True)
        self.log(
            "validation_loss",
            out,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            logger=True,
        )
        self.validation_step_outputs.clear()

    def training_step(self, data: AtomicData, batch_idx: int) -> torch.Tensor:
        loss, _ = self.step(data, "train")
        return loss

    def validation_step(
        self, data: AtomicData, batch_idx, dataloader_idx=0
    ) -> Tuple[torch.Tensor, int]:
        """The order of separate validation losses (bearing the name `dataloader_idx_?`) will
        be alphabetically ascending with respect to the Metaset names in the multi-metaset scenario.
        """
        loss, batch_size = self.step(data, "validation")
        self.validation_step_outputs.append((loss, batch_size))
        return loss, batch_size

    def test_step(
        self, data: AtomicData, batch_idx, dataloader_idx=0
    ) -> Tuple[torch.Tensor, int]:
        loss, batch_size = self.step(data, "test")
        return loss, batch_size

    def step(self, data: AtomicData, stage: str) -> Tuple[torch.Tensor, int]:
        with torch.set_grad_enabled(stage == "train" or self.derivative):
            data = (self.compiled or self.model)(data)
        data.out.update(**data.out[self.model.name])
        loss = self.loss(data)
        batch_size = data[N_ATOMS_KEY].shape[0]
        # Add sync_dist=True to sync logging across all GPU workers
        self.log(
            f"{stage}_loss",
            loss,
            on_step=(stage == "train"),
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
            batch_size=batch_size,
            logger=True,
        )

        return loss, batch_size

    def get_model(self) -> torch.nn.Module:
        """A copy of the trained model in the architecture it was given
        (e.g. standard SchNet, also when trained with ``optimize``)."""
        model = deepcopy(self.model)
        # remove flash path from the model if enabled
        enable_flash_kernels(model, enabled=False)
        return model

    def on_load_checkpoint(self, checkpoint):
        # inject missing keys from current model before PL loads it
        current_sd = self.state_dict()
        for k, v in current_sd.items():
            if k not in checkpoint["state_dict"]:
                checkpoint["state_dict"][k] = v
