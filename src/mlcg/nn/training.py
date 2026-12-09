"""
Fast force training with any mlcg model: :func:`optimize_for_training`.

``torch.compile`` can't compile the double backward of force matching. As
in NequIP, :class:`CompiledTraining` traces the energy and the inner
``autograd.grad`` into one graph (``make_fx``, symbolic sizes) and compiles
it, so the loss needs only a first-order backward. Neighbour lists are built
eagerly, outside the graph.

Because the tracing is done by hand, ``torch.compile`` gets the traced
graph, not the model: it can recompile that graph for other sizes, but
can't trace the model again for a batch that would take another path, as
it does for a model it compiles directly. So the graph is traced once, the
conditions the trace assumed are checked for every batch
(:meth:`CompiledTraining._guards`), and a batch that does not meet them
runs eagerly.
"""

import contextlib
import copy
import warnings
from typing import Callable

import torch
from torch.fx.experimental import _config as fx_config
from torch.fx.experimental.proxy_tensor import make_fx
from torch.func import functional_call
from torch.utils import _pytree as pytree

from ..data.atomic_data import AtomicData
from .flash_models import enable_flash_kernels, flash_of

CHECK_TOLERANCE = 1e-4
_NOT_INPUTS = ("out", "neighbor_list")
_TENSOR = object()  # marks tensor leaves; data may hold None leaves
# this rewrite gives the in-place one-hot of e3nn/MACE an integer dtype
INDUCTOR_OPTIONS = {"optimize_scatter_upon_const_tensor": False}


def optimize_for_training(
    model: torch.nn.Module, flash: bool = False, compile: bool = False
) -> Callable[[AtomicData], AtomicData]:
    """Returns ``forward(data) -> data`` for the training step: ``model``
    itself, or a :class:`CompiledTraining` of it if ``compile``. Train and
    checkpoint ``model``: its exact flash kernels are switched on in place
    if ``flash``."""
    if flash:
        enable_flash_kernels(model)
    return CompiledTraining(model) if compile else model


def _precompute_neighbor_lists(networks, data: AtomicData):
    """Fills ``data.neighbor_list`` for every one of ``networks`` (the
    modules that reuse one, they must have ``is_nl_compatible`` method),
    from its flash path's search if it has one."""
    neighbor_lists = dict(data.get("neighbor_list") or {})
    for module in networks:
        if module.is_nl_compatible(neighbor_lists.get(module.name)):
            continue
        if (flash := flash_of(module)) is not None:
            neighbor_lists.update(flash.neighbor_list(module, data))
        else:
            # TODO: update when we'll have a generalized structure for cutoff saving
            cutoff = getattr(module, "r_max", None)
            if cutoff is None:
                cutoff = module.rbf_layer.cutoff.cutoff_upper
            neighbor_lists.update(
                module.neighbor_list(data, cutoff, module.max_num_neighbors)
            )
    data.neighbor_list = neighbor_lists


def _flatten(data: AtomicData, names):
    """Tensor inputs of ``data``, and a key for everything else. Only the
    neighbour lists of modules in ``names`` are kept: others (e.g. of priors
    not in the trained model) must not affect the graph."""
    fields = {k: data[k] for k in data.keys() if k not in _NOT_INPUTS}
    neighbor_lists = {k: v for k, v in data.neighbor_list.items() if k in names}
    leaves, spec = pytree.tree_flatten((fields, neighbor_lists))
    tensors = [x for x in leaves if torch.is_tensor(x)]
    constants = tuple(_TENSOR if torch.is_tensor(x) else x for x in leaves)
    return tensors, (spec, constants)


def _unflatten(key, tensors):
    spec, constants = key
    tensors = iter(tensors)
    leaves = [next(tensors) if c is _TENSOR else c for c in constants]
    return pytree.tree_unflatten(leaves, spec)


def _strip_detach(graph_module: torch.fx.GraphModule):
    """Utility to remove any detach call in a ``fx.GraphModule``.
    Useful since ``make_fx`` detaches the outputs that the inner backward saves
    (tanh, exp, norm, ...); the force loss must differentiate through them.
    !!This cannot distinguish detach intentionally added by the user!!"""
    for node in list(graph_module.graph.nodes):
        if node.target is torch.ops.aten.detach.default:
            node.replace_all_uses_with(node.args[0])
            graph_module.graph.erase_node(node)
    graph_module.recompile()


def _max_error(values, references):
    return max(
        (
            float((x - y).norm() / y.norm().clamp_min(1e-30))
            for x, y in zip(values, references)
        ),
        default=0.0,
    )


@contextlib.contextmanager
def _full_float32():
    """TF32 off: with it, the parameter gradients of two eager calls already
    differ by up to 3e-3 (So3krates), and compiled against eager reaches
    ``CHECK_TOLERANCE``."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(precision)


def _fresh(data: AtomicData) -> AtomicData:
    """A shallow copy of ``data`` for an eager reference call, with its own
    positions and outputs."""
    sample = copy.copy(data)
    sample.pos = data.pos.detach().clone()
    sample.out = {}
    return sample


class CompiledTraining:
    """``model(data)`` for force training, from one compiled graph of energy
    and forces with the parameters as inputs and dynamic graph sizes. The
    first training call traces, compiles and checks outputs and parameter
    gradients against eager (raises on a mismatch); validation runs the same
    graph without grad once it matched eager on its first batch. The graph
    returns every tensor of ``data.out``, so a model with other outputs, or
    without forces, is compiled the same way.

    The graph holds no parameters: every call passes it the current
    parameters and buffers of ``model``, by position. So ``model`` is what
    the optimizer updates and what is saved, a change of its weights is seen
    at the next call, and the number and order of its parameters and buffers
    must not change. Everything else of the model (options, tensors that
    are plain attributes) is fixed in the graph at the first call.

    Runs eagerly in train mode without grad, in eval mode before the first
    training call or if the eval check failed (warning), for a batch outside
    the traced sizes (``rejected_calls``, warning once) and, if the model
    can't be traced, for good (``traceable``, warning)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.graph = None
        self.traceable = True
        self.rejected_calls = 0
        self.eval_matches = None
        self.names = {getattr(m, "name", None) for m in model.modules()}
        self.networks = [
            m for m in model.modules() if hasattr(m, "is_nl_compatible")
        ]

    def _state(self):
        return dict(self.model.named_parameters()) | dict(
            self.model.named_buffers()
        )

    def __call__(self, data: AtomicData) -> AtomicData:
        training = self.model.training
        if not self.traceable or (
            (not torch.is_grad_enabled())
            if training
            else (self.graph is None or self.eval_matches is False)
        ):
            return self.model(data)
        _precompute_neighbor_lists(self.networks, data)
        tensors, key = _flatten(data, self.names)
        state = list(self._state().values())
        if self.graph is None:
            self._compile(data, state, tensors, key)
            if not self.traceable:
                return self.model(data)
        if not self.accepts(key, state + tensors):
            return self._rejected(data)
        if training:
            outputs = self.graph(*state, *tensors)
        else:
            outputs = self._evaluate(data, state, tensors)
            if outputs is None:
                return self.model(data)
        data.out = pytree.tree_unflatten(outputs, self.out_spec)
        return data

    def _rejected(self, data):
        if not self.rejected_calls:
            warnings.warn(
                "The compiled training graph was not traced for batches "
                f"like this one ({data.pos.shape[0]} beads; e.g. a single "
                "structure): they run eagerly, counted in `rejected_calls`."
            )
        self.rejected_calls += 1
        return self.model(data)

    def _evaluate(self, data, state, tensors):
        """The training graph without grad (eval mode gives the same energy
        and forces for mlcg models), checked once; ``None`` if it differs."""
        with torch.no_grad():
            outputs = self.graph(*state, *tensors)
        if self.eval_matches is None:
            expected = pytree.tree_leaves(self.model(_fresh(data)).out)
            error = _max_error(outputs, expected)
            self.eval_matches = error <= CHECK_TOLERANCE
            if not self.eval_matches:
                warnings.warn(
                    f"Compiled outputs differ from eager in eval mode "
                    f"(relative error {error:.2e}); validating eagerly"
                )
        return outputs if self.eval_matches else None

    def _traced(self, data, key):
        """The traced function; it runs a copy of the model, since tracing
        may leave fake tensors in caches (e.g. e3nn's generated code)."""
        names = list(self._state().keys())
        model = copy.deepcopy(self.model)

        def model_outputs(*args):
            state, tensors = args[: len(names)], args[len(names) :]
            fields, neighbor_lists = _unflatten(key, tensors)
            sample = copy.copy(data)
            for name, value in fields.items():
                sample[name] = value
            sample.neighbor_list = neighbor_lists
            sample.out = {}
            out = functional_call(model, dict(zip(names, state)), (sample,)).out
            leaves, self.out_spec = pytree.tree_flatten(out)
            return leaves

        return model_outputs

    def _compile(self, data, state, tensors, key):
        """Traces and compiles on the first training batch, then checks the
        first compiled call against eager; ``traceable`` False on failure.

        ``state`` is the list of the model's parameters and buffers.
        ``tensors`` is the list of the tensors of ``data`` (fields and
        neighbour lists): together, in this order, the inputs of the graph.
        ``key`` is the rest of ``data`` (its structure and non-tensor
        values, see :func:`_flatten`), fixed in the graph."""
        # no TorchScript fuser from the eager reference to the trace: after
        # two runs (any eager call before this one counts) e3nn's scripted
        # code is a fused kernel, which can't run on the fake tensors of the
        # trace. With the fuser off the reference is its profiling run again
        with torch.jit.fuser("fuser0"), _full_float32():
            # eager outputs and gradients first, their graph freed before
            # the compiled call, so the two don't add up in memory
            outputs = pytree.tree_leaves(self.model(_fresh(data)).out)
            expected = [x.detach() for x in outputs], self._grads(outputs)
            try:
                # no duck shaping in the trace nor in the first compiled call
                # (torch.compile's own shape environment): it gives sizes
                # that only happen to be equal one symbol in tracing, e.g. the
                # 3 entries of ``ptr`` for two graphs and the 3 coordinates
                with fx_config.patch(use_duck_shape=False):
                    graph = make_fx(
                        self._traced(data, key),
                        tracing_mode="symbolic",
                        _allow_non_fake_inputs=True,  # constant tensor attributes
                    )(*state, *tensors)
                    # remove detach added by fx tracing
                    _strip_detach(graph)
                    # define guard function to use for new input:
                    # must check if input is compatible with traced graph
                    # so that if not we can run eager
                    self.accepts = self._guards(graph, key)
                    # only graph sizes vary: static weights keep feature
                    # sizes constexpr
                    for tensor in state:
                        torch._dynamo.mark_static(tensor)
                    self.graph = torch.compile(
                        graph,
                        dynamic=True,
                        fullgraph=True,
                        options=INDUCTOR_OPTIONS,
                    )
                    actual = self.graph(*state, *tensors)
            except Exception as error:
                warnings.warn(
                    f"Can't compile the model ({error!r}); training eagerly"
                )
                self.traceable, self.graph = False, None
                return
            self._check(actual, expected)

    @staticmethod
    def _guards(graph, key):
        """``accepts(key, inputs)``: whether a batch fits the traced graph.

        The trace records only the path its batch took: of a branch on a
        size (e.g. one structure or several) it keeps one side, and notes
        the condition. A batch that would take another path must not run
        the graph: it could be wrong without an error, and only the first
        step is compared with eager. ``accepts`` evaluates those conditions
        on the shapes of ``inputs``, and requires the same non-tensor
        content of the batch (``key``); a refused batch runs eagerly."""
        shape_env = graph.shape_env
        inputs = [
            n.meta["val"] for n in graph.graph.nodes if n.op == "placeholder"
        ]
        guards = (
            shape_env.produce_guards_expression(inputs, ignore_static=False)
            or "True"
        )
        return lambda batch_key, values: batch_key == key and (
            shape_env.evaluate_guards_expression(guards, values)
        )

    def _check(self, actual, expected):
        compared = (
            ("outputs", actual, expected[0]),
            ("parameter gradients", self._grads(actual), expected[1]),
        )
        for name, values, references in compared:
            error = _max_error(values, references)
            if error > CHECK_TOLERANCE:
                raise RuntimeError(
                    f"Compiled {name} differ from eager "
                    f"(relative error {error:.2e})"
                )

    def _grads(self, outputs):
        """Parameter gradients of a test loss on ``outputs``."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        loss = sum(
            x.float().square().sum() for x in outputs if x.is_floating_point()
        )
        grads = torch.autograd.grad(loss, params, allow_unused=True)
        return [
            torch.zeros_like(p) if g is None else g
            for g, p in zip(grads, params)
        ]
