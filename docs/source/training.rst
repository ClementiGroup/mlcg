Training
========

``mlcg`` provides some tools to train its models in the ``scripts`` folder and some example input 
files such as ``examples/input_yamls/train_schnet.yaml``. The training is defined 
using the `pytorch-lightning <https://pytorch-lightning.readthedocs.io/en/latest/>`_ package and 
especially its `cli <https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_cli.html>`_ utilities.


Extensions for using Pytorch Lightning
----------------------------------

.. autoclass:: mlcg.pl.DataModule
   :members:

.. autoclass:: mlcg.pl.PLModel
   :members:

.. autoclass:: mlcg.pl.LightningCLI
   :members:



.. _faster-training:

Faster training
---------------

Force matching differentiates the forces :math:`-\partial E/\partial
\mathbf{r}` once more, which ``torch.compile`` can't compile through.
:func:`mlcg.nn.optimize_for_training` traces the energy *and* the force
computation into one graph and compiles it, so the loss needs only a
first-order backward. Enable it with the ``optimize`` argument of
:class:`mlcg.pl.PLModel` (also of :class:`mlcg.pl.RegularizedPLModel`):

.. code:: yaml

   model:
     optimize:
       compile: true   # compiled energy + forces (training and validation)
       flash: true     # flash kernels of the model, if it has them: less memory

or on the command line, ``--model.optimize '{compile: true}'``.

The two options are independent:

- ``compile`` is meant for any mlcg model (for MACE see the note on batch
  sizes below).
- ``flash`` switches on the flash path of the model in place
  (:func:`~mlcg.nn.enable_flash_kernels`), for the modules that have one
  (see :doc:`inference`). In training these are the exact fused kernels:
  they are trainable (double backward for force matching) and use less
  memory, so larger batches can fit. The neighbour list comes from the
  sync-free search of the flash path. The filter tables and the CUDA graph
  of :doc:`inference` are not used in training.

In code, ``forward = optimize_for_training(model, flash=True,
compile=True)``: train and checkpoint ``model``, call ``forward(data)`` in
the training step.

- The first training step traces and compiles (can take a few minutes,
  depending on the model) and checks the compiled outputs and gradients
  against eager, at full FP32 precision (without TF32). The check raises
  above a relative error of ``mlcg.nn.training.CHECK_TOLERANCE`` (1e-4); to use
  another value, you can set it by changing the variable before
  training starts.
- The graph is traced on the first training batch and then serves batches
  of other sizes: for SchNet, PaiNN and So3krates, any number of beads,
  edges and structures. A batch the graph was not traced for is still
  correct: it runs eagerly, at the eager speed, with a warning for the
  first one. This happens for:

  - a batch with a single structure, when the first batch had several:
    torch traces a size of 1 as a constant, so the graph holds for two
    structures or more. The reverse also holds: if the first batch has a
    single structure, only single-structure batches are compiled;
  - MACE, for every batch whose numbers of beads and edges differ from the
    first one: its graph is fixed to those sizes, because the TorchScript
    code of e3nn can't be traced with free sizes. This will be modified in
    future releases.

  ``CompiledTraining`` (``PLModel.compiled``) counts these batches in
  ``rejected_calls``. The training log shows, at the start of the fit, the
  mlcg and torch versions, the device and the ``optimize`` setting, and at
  its end the number of rejected batches, if there were any.
- A model that can't be traced trains eagerly, with a warning.
- The graph is traced once, from the model as it is at the first training
  step, and compared with eager only there. Afterwards it reads the current
  parameters, buffers and batch tensors, and nothing else of the model. So,
  with ``compile``, avoid:

  - changing, after the first step, anything of the model that is not a
    parameter or a buffer (a cutoff, an option, a tensor stored as a plain
    attribute): the compiled step silently keeps the old value;
  - adding or removing parameters or buffers after the first step: the
    compiled step raises;
  - forward hooks: they don't run in compiled steps;
  - layers that are random in training mode, such as dropout: the check of
    the first step raises, because two evaluations differ.

  To change the model during a training, call
  :func:`mlcg.nn.optimize_for_training` again.
- Checkpoints don't change, for any model. The file holds the standard
  model: no flash class and no extra key in the state dict, so it
  restarts with any ``optimize`` setting, and
  :func:`mlcg.pl.extract_model_from_checkpoint` returns the model in the
  architecture it was defined with.

.. autofunction:: mlcg.nn.optimize_for_training

.. autoclass:: mlcg.nn.CompiledTraining


Scripts
-------

Scripts that are using ``LightningCLI`` have many convinient built in 
`functionalities <https://pytorch-lightning.readthedocs.io/en/latest/common/lightning_cli.html#lightningcli>`_ 
such as a detailed helper

.. code:: bash

   python scripts/mlcg-train.py --help
   python scripts/mlcg-train_h5.py --help
