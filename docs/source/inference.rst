Faster inference
================

``mlcg`` models can run on fused GPU kernels, the *flash* path, for
molecular dynamics and any other inference. The flash path computes the
same model: the same parameters, the same checkpoints, and energies and
forces equal to the standard code within float32 rounding (and, for the
filter tables, a set tolerance). It needs a CUDA GPU and Triton.

Quick start
-----------

**In an mlcg simulation**, set two options of the simulation (e.g. in the
``simulation`` section of the input file of ``mlcg-nvt_langevin``):

.. code:: yaml

   simulation:
     specialize_priors: true   # priors with per-molecule parameters
     optimize: auto            # flash network, tables, CUDA graph; torch.compile if faster

``optimize: auto`` times the model with and without ``torch.compile`` on
the simulated batch and keeps the faster (compile only if at least 3%
faster), since which one wins depends on the system, the batch size and
the GPU. It costs the compile time plus a few seconds; the timings are in
the simulation's ``optimize_report``. ``optimize`` also takes the
speed-ups one by one, a missing key meaning on, e.g.
``optimize: {compile: false}`` for the flash network and the CUDA graph
without ``torch.compile``. Without ``optimize`` the model runs as given.

**Anywhere else**, one call returns a fast copy of the model. ``data`` is a
representative batch (the structures you will evaluate, already on the
GPU); the model passed in is not modified:

.. code:: python

   from mlcg.nn import optimize_for_inference

   fast, report = optimize_for_inference(model, data)   # optimize="auto"
   data = fast(data)                  # energies and forces in data.out

``optimize_for_inference`` takes the same ``optimize`` as a simulation
(``"auto"``, the default here, a dict, or ``None``); ``report`` holds the
choice and the timings of ``"auto"``.

**With OpenMM** (``mlcg_to_openmm``), where OpenMM runs the priors and the
network is a ``PythonForce``, pass the same ``optimize`` (e.g.
``build_system(..., network=network, device="cuda", optimize="auto")``).
It calls :func:`~mlcg.nn.optimize_for_inference`.

What it does
------------

:func:`~mlcg.nn.optimize_for_inference` deep-copies the model, switches on
the flash path of every module that has one (at any depth: networks and
priors inside ``SumOut``/``GradientsOut`` or your own container), builds
the inference state, freezes the copy in eval mode, compiles it (with
``"auto"``, only if that is faster) and captures a CUDA graph. The keys
``flash``, ``compile`` and ``cuda_graph`` of a dict switch each step off.

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - feature
     - what it does
     - when it doesn't apply
   * - filter tables
     - The SchNet filter network (RBF expansion, MLP, cutoff) is a function
       of the distance only. It is tabulated once, from the current
       weights, as a cubic Hermite table with a relative error below
       ``tolerance`` (default 1e-5), on the fewest knots that reach it. The
       step then reads the table instead of evaluating the filter network
       on every edge, which removes most of the GPU time and memory.
     - A filter that can't meet the tolerance (e.g. ReLU) keeps its filter
       network for that block, with a warning. ``RBFRegularizedSchNet`` has
       no tables: its filters depend on the bead types.
   * - fused message passing
     - The continuous-filter convolution runs as one kernel per row of the
       neighbour list, without per-edge messages in memory.
     - ``CFConv`` with ``aggr`` other than ``"add"``.
   * - sync-free neighbour search
     - The radius graph is built on the GPU directly in the kernels'
       format, with a capacity reserved once, so a step never waits for
       the CPU. Periodic cells use the minimum image (see
       :doc:`data/conventions`).
     - A periodic box narrower than twice the cutoff raises when the model
       is prepared.
   * - CUDA graph
     - One energy and force evaluation is captured and replayed at every
       step, which removes the launch and CPU cost that dominates small
       systems. Only positions (and the cell) may change between calls.
     - A model that synchronizes with the host (e.g. per-edge tensors in a
       model without tables, or a very large system in the neighbour
       search's checked mode) runs without the graph, with a warning.
   * - prior kernels
     - Every prior of :mod:`mlcg.nn.prior` uses a fused kernel: harmonic
       bonds, angles (cosine, raw and shifted raw) and impropers
       (shifted or not), general bonds and angles, dihedrals, periodic
       angles, quartic bonds, angles and raw angles, restricted bending,
       and the repulsions (power law and exponential, with or without a
       cutoff, scaled). With ``specialize_priors`` (simulations) the
       parameters of the specialised priors are also gathered per
       interaction once, for the molecule simulated.
     - Periodic cells must be in reduced form, as for the network
       (the beads of an interaction are taken at their images nearest
       to its first bead; in a tilted cell this is the standard code's
       image only for interactions shorter than a quarter of the cell).
       ``FastCutoffRepulsion`` and ``FastCutoffExpRepulsion`` use their
       kernel on the neighbour list of a flash network (see
       ``NeighborSharingSumOut`` below).

Measured on an RTX 3090 with the production 5-bead and Cα SchNet models:
inside OpenMM, the step with ``flash=True`` is 4.3–6.5× faster than with
the standard network compiled, and the network uses 3–30× less GPU memory,
so correspondingly more copies fit on one GPU.

Which models
------------

- ``StandardSchNet``: all of the above, if every interaction block is an
  :class:`~mlcg.nn.schnet.InteractionBlock` with a ``CFConv``
  (``aggr="add"``); otherwise the model keeps its standard path, with a
  warning.
- ``RBFRegularizedSchNet``: fused message passing on the sync-free
  neighbour search, without tables, and therefore without the CUDA graph
  (its per-edge tensors need one host synchronization per step).
- Priors: as in the table.
- Other modules run their standard code; a model can mix both (e.g. a
  ``SumOut`` of a flash SchNet and priors without kernels).
- ``NeighborSharingSumOut``: the flash network's neighbour search is run
  once per call and shared: the shared priors (``FastCutoffRepulsion``,
  ``FastCutoffExpRepulsion``) run their kernel on its CSR, also on
  periodic data. If the network reads its filter tables, nothing else is
  built: no host synchronization, so the CUDA graph applies. A network
  without tables needs the per-edge list as well, which costs one host
  synchronization.

Accuracy and saving
-------------------

- Forces and energies match the standard model within float32 rounding;
  with tables, within the table tolerance (``tolerance`` argument of
  :func:`~mlcg.nn.optimize_for_inference`).
- The flash path runs in single precision (float32) only. Double
  precision (float64) models are not supported for now: run them on the
  standard path.
- Under TF32 matrix products (``torch.set_float32_matmul_precision("high")``),
  two runs of the same model can differ by ~1e-4 relative, flash or not.
- The flash state is never saved. ``torch.save`` of an optimized model
  writes the standard model, which loads in any ``mlcg`` version, also one
  without flash support. ``train()`` and ``load_state_dict`` drop the
  tables, which are built from the weights at the time of the call: after
  changing the weights, optimize again.

Advanced: a flash path for your own model
-----------------------------------------

The flash path of a class is a separate class, a
:class:`~mlcg.nn.FlashPath`, which holds the fast code and the run-time
state it needs (search buffers, tables). The standard class inherits
nothing. :func:`~mlcg.nn.flash_path_for` registers the path for the class;
:func:`~mlcg.nn.enable_flash_kernels` attaches an instance to every module
of a registered class, as its child ``flash``, which is never saved. Three
rules:

1. **Register for the exact class whose mathematics the path
   reproduces.** A subclass has no flash path until it is registered
   itself, also when it changes nothing
   (``flash_path_for(Subclass)(Path)``): it may compute another model than
   its parent. It keeps the standard path, and ``enable_flash_kernels``
   says so in a warning.
2. **A path adds no parameter and no persistent buffer**, holds no
   reference to its module (every method receives it), and removes what it
   built from the weights in ``drop_inference``.
3. **The standard class hands off explicitly**: a model at the top of its
   ``forward`` (``if (flash := flash_of(self)) is not None: return
   flash(self, data)``), a block when it is called with ``flash=``.

A path implements ``forward(module, ...)``; ``supports(module)`` to refuse
the configurations it was not written for; and ``prepare`` if it has
inference state (tables). A model's path prepares the paths of its blocks.
The paths of ``StandardSchNet``, ``RBFRegularizedSchNet`` and ``CFConv`` in
:mod:`mlcg.nn.flash_models.schnet` are complete examples, on the shared
neighbour search of :class:`~mlcg.nn.flash_models.radius.RadiusGraphFlash`;
the rules with a short example are in :mod:`mlcg.nn.flash_models.path`.

**Using the SchNet blocks outside mlcg.** ``InteractionBlock`` and
``CFConv`` take the flash path when called with ``flash=``, once
``enable_flash_kernels`` has attached it (they raise otherwise): a
destination CSR of a *symmetric* neighbour list (every edge also listed in reverse)
and the edge features in its row order:

.. code:: python

   from mlcg.nn import csr_from_edge_index
   from mlcg.nn.flash_models import FlashGraph

   row_ptr, col, order = csr_from_edge_index(edge_index, num_nodes)
   graph = FlashGraph(
       row_ptr, col, features=(distances[order], rbf[order])
   )
   x = x + block(x, flash=graph)

The other fields of :class:`~mlcg.nn.flash_models.FlashGraph` (``pos``,
``batch``, ``cell``, ``pbc``, ``cutoff``) are read only by a block with a
table in use (its ``features`` are ``None``). :class:`~mlcg.nn.RadiusCSR`
builds this graph from positions without host synchronization, as
``StandardSchNet`` does.

API
---

.. autofunction:: mlcg.nn.optimize_for_inference

.. autofunction:: mlcg.nn.enable_flash_kernels

.. autofunction:: mlcg.nn.flash_path_for

.. autofunction:: mlcg.nn.flash_of

.. autoclass:: mlcg.nn.FlashPath
   :members: supports, prepare, handles, drop_inference

.. autoclass:: mlcg.nn.RadiusCSR

.. autofunction:: mlcg.nn.csr_from_edge_index
