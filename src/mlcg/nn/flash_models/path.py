"""
Flash paths (fused kernels, inference tables) of the standard mlcg modules,
as separate classes attached to them.

There are no flash model classes: a ``StandardSchNet`` with its flash path
on is still a ``StandardSchNet``, with the same parameters and state dict.

Using the optimizations
-----------------------

The flash path is off by default. The entry points switch it on for every
module of a model that has one, at any depth (priors and networks inside
``SumOut``/``GradientsOut``, or inside a user's own container):

- inference (MD): :func:`~mlcg.nn.flash_models.optimize_for_inference`
  returns a fast copy of the model (flash kernels, inference state such as
  SchNet filter tables, eval mode, optionally ``torch.compile`` and a CUDA
  graph). The model passed in is not modified::

      from mlcg.nn.flash_models import optimize_for_inference

      fast, report = optimize_for_inference(model, data)  # data: one batch
      data = fast(data)                           # energies and forces in data.out

  In an mlcg simulation the same is selected with ``optimize`` (a dict, or
  ``"auto"`` to compile only if that is faster), together with
  ``specialize_priors=True``.
- training: :func:`enable_flash_kernels` switches on the exact fused
  kernels, which are trainable (double backward for force matching) and
  give the same results as the standard path::

      model = enable_flash_kernels(model)

Saving is unaffected: ``torch.save`` of a model with its flash path on
writes the standard model, which loads in any mlcg version, also one
without flash support. Filter tables are for evaluation only: they are
built from the weights, ``train()`` and ``load_state_dict`` drop them, and
weights changed by hand afterwards need another
:func:`prepare_flash_paths`. With ``torch.compile``, switch the flash path
on (and prepare it) before compiling.

Adding a flash path to a module
-------------------------------

A flash path is a :class:`FlashPath`: the fast code of one standard class
and the run-time state that code needs. :func:`flash_path_for` registers it
for that class; :func:`enable_flash_kernels` attaches an instance to each
module of a registered class, as its child ``flash``. The standard class
inherits nothing. Three rules:

1. **Register for the exact class whose mathematics the path
   reproduces.** A subclass has no flash path until it is registered
   itself, also when it changes nothing (``flash_path_for(Sub)(Path)``): it
   may compute another model than its parent.
2. **A path adds no parameter and no persistent buffer**, holds no
   reference to its module (every method receives it), and removes what it
   built from the weights in :meth:`FlashPath.drop_inference`. It is saved
   as ``None``, kept by ``copy.deepcopy``, and ``train()`` and
   ``load_state_dict`` reach it as any child.
3. **The standard class hands off explicitly**, and nothing else in it
   knows about the path. A model, at the top of ``forward``::

       if (flash := flash_of(self)) is not None:
           return flash(self, data)

   A block takes the graph as the keyword ``flash=`` (a
   :class:`FlashGraph`), which a block that wraps another passes down
   (:class:`~mlcg.nn.schnet.InteractionBlock`) and the block that owns the
   kernel hands to its path (:class:`~mlcg.nn.schnet.CFConv`)::

       if flash is not None:
           return attached_flash(self)(self, x, flash)

   The trigger differs because the inputs do: a model gets the same
   ``data`` on both paths, so an attached path is enough to choose; a
   block gets edge lists on the standard path and the graph on the flash
   path, so its caller chooses, and a block with a path attached still
   serves standard calls.

The kernels must reproduce the standard path to float32 accuracy, and be
differentiable twice if they are used in training.
:meth:`FlashPath.supports` refuses the configurations the path was not
written for; a refused module keeps its standard path and no path below
it, and :func:`enable_flash_kernels` says so in a warning. Nothing checks
the blocks for the model: a model's ``supports`` must itself check that
every block it hands the graph to has its path
(``flash_of(block) is not None``; the blocks are attached first). A block
called with ``flash=`` and no path raises ``RuntimeError``. A model's path
prepares the paths of its blocks (:meth:`FlashPath.prepare` is called on
the outermost attached paths). Example, with an exact kernel and an
inference-only table::

    import torch
    from mlcg.nn.flash_models import FlashPath, flash_of, flash_path_for

    class Envelope(torch.nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(width))

        def forward(self, r):
            if (flash := flash_of(self)) is not None:
                return flash(self, r)
            return torch.exp(-self.weight * r[:, None])

    @flash_path_for(Envelope)
    class EnvelopeFlash(FlashPath):
        def __init__(self, envelope):
            super().__init__(envelope)
            self.register_buffer("table", None, persistent=False)

        def prepare(self, envelope, data, num_knots=None, tolerance=1e-5):
            self.table = tabulate(envelope.weight, num_knots, tolerance)

        def drop_inference(self):
            self.table = None

        def forward(self, envelope, r):
            if self.table is not None and not self.training:
                return lookup(self.table, r)             # inference only
            return fused_envelope(envelope.weight, r)    # exact, trainable

``tabulate``, ``lookup`` and ``fused_envelope`` stand for the module's own
kernels; :mod:`mlcg.nn.flash_models.schnet` and
:mod:`mlcg.nn.flash_models.prior` are complete examples.
"""

import copy
import warnings
from typing import Dict, List, NamedTuple, Optional, Tuple, Type

import torch

TABLE_TOLERANCE = 1e-5
MIN_TOLERANCE = 1e-7  # float32 storage and arithmetic floor
MAX_NUM_KNOTS = 16384
FIRST_NUM_KNOTS = 2048

_PATHS: Dict[type, Type["FlashPath"]] = {}


def check_tolerance(tolerance: float):
    """Raises ``ValueError`` for a table tolerance below what float32
    tables can reach."""
    if tolerance < MIN_TOLERANCE:
        raise ValueError(
            f"Table tolerance {tolerance:.0e} is below the float32 floor "
            f"{MIN_TOLERANCE:.0e}"
        )


class FlashGraph(NamedTuple):
    """The graph a block takes as ``flash=``: the destination CSR
    (``row_ptr``, ``col``, int32) of a *symmetric* neighbour list, and
    either ``features``, the model's per-edge tensors in row order for its
    exact kernels (SchNet: ``(distances, rbf)``), or what a block with a
    table reads instead: positions, ``batch``, the periodic ``cell`` and
    ``pbc`` of :func:`~mlcg.nn.kernels.pbc.periodic_cells`, and the
    ``cutoff``."""

    row_ptr: torch.Tensor
    col: torch.Tensor
    features: Optional[Tuple[torch.Tensor, ...]] = None
    pos: Optional[torch.Tensor] = None
    batch: Optional[torch.Tensor] = None
    cell: Optional[torch.Tensor] = None
    pbc: Optional[torch.Tensor] = None
    cutoff: Optional[float] = None


def flash_path_for(*classes: type):
    """Registers the decorated :class:`FlashPath` as the flash path of each
    of ``classes``, by exact type: a subclass of a registered class is not
    registered. A class has one flash path: a second registration raises
    ``ValueError``."""

    def register(path_class):
        for cls in classes:
            if cls in _PATHS:
                raise ValueError(
                    f"{cls.__qualname__} already has the flash path "
                    f"{_PATHS[cls].__qualname__}"
                )
            _PATHS[cls] = path_class
        return path_class

    return register


def registered_path(cls: type) -> Optional[Type["FlashPath"]]:
    """The flash path registered for exactly ``cls``, or ``None``."""
    return _PATHS.get(cls)


def flash_of(module: torch.nn.Module) -> Optional["FlashPath"]:
    """The flash path attached to ``module``, or ``None``."""
    children = module._modules
    # a TorchScript module keeps its children in another container, and
    # never has a flash path
    return children.get("flash") if isinstance(children, dict) else None


def attached_flash(module: torch.nn.Module) -> "FlashPath":
    """The flash path attached to ``module``; raises ``RuntimeError`` if
    there is none (a block called with ``flash=`` before
    :func:`enable_flash_kernels`)."""
    flash = flash_of(module)
    if flash is None:
        raise RuntimeError(
            f"{type(module).__name__} was called with a flash graph but has "
            "no flash path attached: call enable_flash_kernels(model) first"
        )
    return flash


class FlashPath(torch.nn.Module):
    """The flash path of one module: its fast code and the run-time state
    that code needs (see the module documentation).

    Created from the module it is attached to, as its child ``flash``, and
    called as ``flash(module, ...)``. Subclasses implement
    ``forward(module, ...)``, and :meth:`prepare` and
    :meth:`drop_inference` if they build state from the weights."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()

    @staticmethod
    def supports(module: torch.nn.Module) -> Optional[str]:
        """``None``, or the reason this path cannot run ``module`` (it then
        keeps its standard path)."""
        return None

    def prepare(
        self,
        module: torch.nn.Module,
        data,
        num_knots: Optional[int] = None,
        tolerance: float = TABLE_TOLERANCE,
    ):
        """Builds the inference-only state (e.g. filter tables) from the
        module's current weights and a representative ``data``. Raises
        ``ValueError`` for an input the path can't handle at all, and warns
        and keeps the exact kernels when only the inference state is
        unavailable."""
        pass

    def forward(self, module: torch.nn.Module, *args, **kwargs):
        """The fast code of ``module``; every flash path implements it."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement forward(module, ...)"
        )

    def handles(self, data) -> bool:
        """Whether ``data`` goes through this path; the module runs its
        standard code otherwise."""
        return True

    def drop_inference(self):
        """Removes the state built by :meth:`prepare`."""
        pass

    def train(self, mode: bool = True):
        if mode:
            self.drop_inference()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.drop_inference()
        super()._load_from_state_dict(*args, **kwargs)

    def __reduce__(self):
        return type(None), ()

    def __deepcopy__(self, memo):
        # the default copy goes through __reduce__, which drops the path
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        copied.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return copied


def _detach(module: torch.nn.Module):
    for submodule in module.modules():
        if flash_of(submodule) is not None:
            del submodule._modules["flash"]


def _attach(module: torch.nn.Module, name: str, refused: List[str]):
    """Attaches the paths of ``module`` and of the modules below it,
    children first, so that a model's ``supports`` sees its blocks.

    Each module ends in one of three states:

    - *attached*: its exact class has a registered path and
      :meth:`FlashPath.supports` accepts the module. The path starts in
      the module's mode (training or eval); one already attached is kept,
      with its inference state.
    - *refused*: ``supports`` returns a reason, or the class is an
      unregistered subclass of a registered class. The reason is added to
      ``refused`` and **every path below the module is removed**.
    - *untouched*: no path is registered for the class or for any of its
      bases (e.g. a ``Linear``).

    A refused module therefore runs entirely on its standard path, never
    with part of its blocks on the flash path: a ``StandardSchNet`` with
    one unsupported ``CFConv`` gets no path, and neither do its other
    blocks. The refusal stops at that module: the rest of the model (e.g.
    the priors next to the network) keeps its paths."""
    for child_name, child in module.named_children():
        if child_name != "flash":
            _attach(child, f"{name}.{child_name}", refused)
    path_class = registered_path(type(module))
    if path_class is None:
        base = next((b for b in type(module).__mro__[1:] if b in _PATHS), None)
        reason = (
            base and f"{base.__name__} has a flash path, this subclass none"
        )
    else:
        reason = path_class.supports(module)
    if reason:
        refused.append(f"{name} ({type(module).__name__}): {reason}")
        _detach(module)
    elif path_class is not None and type(flash_of(module)) is not path_class:
        path = path_class(module)
        module.flash = path if module.training else path.eval()


def enable_flash_kernels(
    model: torch.nn.Module, enabled: bool = True
) -> torch.nn.Module:
    """Attaches the registered flash path of every module of ``model`` (at
    any depth) in place, or removes them all, and returns ``model``. A
    module whose path refuses it, or whose class is an unregistered subclass
    of a registered one, keeps its standard path and no flash path below it;
    all of them are named in one warning.

    A refused module runs entirely on its standard path, never with part of
    its blocks on the flash path: a ``StandardSchNet`` with one unsupported
    ``CFConv`` gets no path, and neither do its other blocks. The refusal
    stops at that module: the rest of the model (e.g. the priors next to
    the network) keeps its flash paths. Read the warning: a refused network
    is correct but as slow as before."""
    if not enabled:
        _detach(model)
        return model
    refused: List[str] = []
    _attach(model, type(model).__name__, refused)
    if refused:
        warnings.warn("No flash path for " + "; ".join(refused), stacklevel=2)
    return model


def prepare_flash_paths(
    model: torch.nn.Module,
    data,
    num_knots: Optional[int] = None,
    tolerance: float = TABLE_TOLERANCE,
):
    """:meth:`FlashPath.prepare` of the outermost attached flash paths of
    ``model``, in place; each prepares the paths below it."""
    flash = flash_of(model)
    if flash is not None:
        flash.prepare(model, data, num_knots, tolerance)
        return
    for child in model.children():
        prepare_flash_paths(child, data, num_knots, tolerance)
