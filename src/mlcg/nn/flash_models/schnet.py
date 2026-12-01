"""
Flash paths of the SchNet modules of :mod:`mlcg.nn.schnet`
(:class:`~mlcg.nn.flash_models.FlashPath`), registered for
:class:`~mlcg.nn.schnet.CFConv`, :class:`~mlcg.nn.schnet.StandardSchNet`
and :class:`~mlcg.nn.schnet.RBFRegularizedSchNet`.
"""

import math
import warnings
from typing import Optional

import torch
from torch_geometric.utils import scatter

from ...data.atomic_data import ENERGY_KEY, AtomicData, get_num_graphs
from ..kernels import build_filter_table, fused_cfconv, tabulated_cfconv
from ..schnet import (
    CFConv,
    InteractionBlock,
    RBFRegularizedSchNet,
    StandardSchNet,
)
from .path import (
    FIRST_NUM_KNOTS,
    MAX_NUM_KNOTS,
    TABLE_TOLERANCE,
    FlashGraph,
    FlashPath,
    check_tolerance,
    flash_of,
    flash_path_for,
)
from .radius import RadiusGraphFlash


@flash_path_for(CFConv)
class CFConvFlash(FlashPath):
    """Flash path of :class:`~mlcg.nn.schnet.CFConv` (``aggr="add"`` only),
    when called with ``flash=``: in eval mode with a table
    (:meth:`build_table`), :func:`tabulated_cfconv` reads the filter from
    it; otherwise :func:`fused_cfconv` fuses the message passing on the
    given edge features, without materializing per-edge messages."""

    def __init__(self, conv: CFConv):
        super().__init__(conv)
        #: Hermite table of the filter, ``[num_knots, 3, num_filters]``
        self.register_buffer("table", None, persistent=False)

    @staticmethod
    def supports(conv: CFConv) -> Optional[str]:
        return None if conv.aggr == "add" else "its aggregation is not 'add'"

    @property
    def tabulated(self) -> bool:
        """Whether :meth:`forward` reads the table (eval mode only)."""
        return self.table is not None and not self.training

    def drop_inference(self):
        self.table = None

    def forward(self, conv: CFConv, x, graph: FlashGraph):
        """Message passing on the destination CSR of a *symmetric*
        neighbour list. If :attr:`tabulated`: the filter table, with
        distances recomputed from ``graph.pos`` (minimum image with
        ``cell``/``pbc``, edges beyond ``cutoff`` ignored). Otherwise the
        exact fused kernels (trainable) on ``graph.features = (distances,
        rbf)`` in row order."""
        x = conv.lin1(x)
        if self.tabulated:
            x = tabulated_cfconv(
                x,
                graph.pos,
                graph.row_ptr,
                graph.col,
                self.table,
                graph.cutoff,
                graph.batch,
                graph.cell,
                graph.pbc,
            )
        else:
            distances, rbf = graph.features
            filters = conv.filter_network(rbf)
            weight = conv.cutoff(distances)
            x = fused_cfconv(x, filters, weight, graph.row_ptr, graph.col)
        return conv.lin2(x)

    def build_table(
        self,
        conv: CFConv,
        rbf_layer: torch.nn.Module,
        num_knots: Optional[int] = None,
        tolerance: float = TABLE_TOLERANCE,
    ):
        """Tabulates the filter (times the cutoff) of ``rbf_layer``'s
        expansion from the current weights (float64, cubic Hermite over
        ``rbf_layer``'s cutoff) and keeps it as :attr:`table`. It uses
        ``num_knots`` knots, or, if ``None``, the smallest power of two
        meeting ``tolerance`` (relative): the next size is predicted from
        the O(h^4) error and then verified, up to ``MAX_NUM_KNOTS``. Raises
        ``ValueError`` if the filter can't meet ``tolerance`` (e.g.
        non-smooth activations) or if ``tolerance`` is below the float32
        floor. Weights changed by hand afterwards need another call
        (``train()`` and ``load_state_dict`` drop the table)."""
        check_tolerance(tolerance)
        cutoff_upper = float(rbf_layer.cutoff.cutoff_upper)

        def table_on(knots):
            return build_filter_table(
                conv.filter_network, rbf_layer, conv.cutoff, cutoff_upper, knots
            )

        knots = num_knots or FIRST_NUM_KNOTS
        table, error = table_on(knots)
        while num_knots is None and error > tolerance and knots < MAX_NUM_KNOTS:
            predicted = knots * (error / tolerance) ** 0.25
            knots = min(MAX_NUM_KNOTS, 1 << math.ceil(math.log2(predicted)))
            previous = error
            table, error = table_on(knots)
            if error >= previous:  # at the float32 floor: more knots won't help
                break
        if error > tolerance:
            raise ValueError(
                f"Filter table error {error:.2e} exceeds {tolerance:.0e} "
                f"with {knots} knots"
            )
        self.table = table


@flash_path_for(StandardSchNet)
class StandardSchNetFlash(RadiusGraphFlash):
    """Flash path of :class:`~mlcg.nn.schnet.StandardSchNet`: the radius
    graph comes from a sync-free neighbour search (a CSR) and every block
    runs fused Triton kernels (trainable, double backward). After
    :meth:`prepare`, in eval mode, the filters are read from cubic Hermite
    tables instead of being evaluated (inference only; periodic cells as in
    :mod:`~mlcg.nn.kernels.pbc`). ``train()`` and loading a state dict drop
    the tables. Needs every block to be an
    :class:`~mlcg.nn.schnet.InteractionBlock` whose convolution has its
    flash path attached."""

    @staticmethod
    def supports(model: StandardSchNet) -> Optional[str]:
        if all(
            type(block) is InteractionBlock and flash_of(block.conv) is not None
            for block in model.interaction_blocks
        ):
            return None
        return (
            "its blocks are not all InteractionBlock + CFConv with aggr='add'"
        )

    @staticmethod
    def cutoff_of(model) -> float:
        """The radius of the model's graph."""
        return float(model.rbf_layer.cutoff.cutoff_upper)

    def prepare(
        self,
        model: StandardSchNet,
        data: AtomicData,
        num_knots: Optional[int] = None,
        tolerance: float = TABLE_TOLERANCE,
    ):
        """The search (:meth:`RadiusGraphFlash.prepare`) and the filter
        tables of the blocks (:meth:`CFConvFlash.build_table`); a block
        whose filter can't be tabulated keeps its filter network, with a
        warning. A model on the CPU gets no tables (the table kernel is GPU
        only) and keeps the exact kernels. Raises ``ValueError`` for a
        periodic cell the flash path can't handle (see
        :func:`~mlcg.nn.kernels.pbc.check_cells`) or excluded pairs of
        another order than the model's."""
        super().prepare(model, data, num_knots, tolerance)
        if next(model.parameters()).device.type != "cuda":
            return
        for i, block in enumerate(model.interaction_blocks):
            try:
                flash_of(block.conv).build_table(
                    block.conv, model.rbf_layer, num_knots, tolerance
                )
            except ValueError as error:
                warnings.warn(
                    f"{error}; block {i} of {model.name} uses its filter network"
                )

    def forward(self, model: StandardSchNet, data: AtomicData) -> AtomicData:
        """The blocks get the radius graph as a
        :class:`~mlcg.nn.flash_models.FlashGraph` and read their filter
        tables in eval mode, or run the exact fused kernels on ``features =
        (distances, rbf)`` in row order. The per-edge tensors (and their
        host sync) are computed only if a block has no table in use.
        Energies of graphs whose neighbour search overflowed are NaN."""
        row_ptr, col, valid, cell, pbc = self.radius_graph(model, data)
        features = None
        if not all(
            flash_of(block.conv).tabulated for block in model.interaction_blocks
        ):
            _, _, distances = self.edge_distances(data, row_ptr, col, cell, pbc)
            features = (distances, model.rbf_layer(distances))
        graph = FlashGraph(
            row_ptr=row_ptr,
            col=col,
            features=features,
            pos=data.pos,
            batch=data.batch,
            cell=cell,
            pbc=pbc,
            cutoff=self.neighbors.cutoff,
        )
        x = model.embedding_layer(data.atom_types)
        for block in model.interaction_blocks:
            x = x + block(x, flash=graph)
        energy = model.output_network(x, data) * valid
        energy = scatter(
            energy,
            data.batch,
            dim=0,
            reduce="sum",
            dim_size=get_num_graphs(data),
        )
        data.out.setdefault(model.name, {}).update(
            {ENERGY_KEY: energy.flatten()}
        )
        return data


@flash_path_for(RBFRegularizedSchNet)
class RBFRegularizedSchNetFlash(StandardSchNetFlash):
    """Flash path of :class:`~mlcg.nn.schnet.RBFRegularizedSchNet`: the exact
    fused kernels only, without filter tables, since the filters depend on
    the bead types."""

    def prepare(
        self,
        model: RBFRegularizedSchNet,
        data: AtomicData,
        num_knots: Optional[int] = None,
        tolerance: float = TABLE_TOLERANCE,
    ):
        """No filter tables: the filters depend on the types of the pair, not
        only on the distance. Raises ``ValueError`` for a periodic cell the
        flash path can't handle (see :func:`~mlcg.nn.kernels.pbc.check_cells`).
        """
        RadiusGraphFlash.prepare(self, model, data, num_knots, tolerance)

    def forward(
        self, model: RBFRegularizedSchNet, data: AtomicData
    ) -> AtomicData:
        """The exact fused kernels on the radius graph of the sync-free
        neighbour search, each block with its own regularized expansion
        (per-edge tensors: one host sync per step). The expansion is
        symmetric in the pair, as the kernels need."""
        row_ptr, col, valid, cell, pbc = self.radius_graph(model, data)
        src, dst, distances = self.edge_distances(data, row_ptr, col, cell, pbc)
        types = data.atom_types
        rbf_expansion = model.rbf_layer(distances, types[src], types[dst])
        graph = FlashGraph(
            row_ptr=row_ptr,
            col=col,
            pos=data.pos,
            batch=data.batch,
            cell=cell,
            pbc=pbc,
            cutoff=self.neighbors.cutoff,
        )
        x = model.embedding_layer(types)
        for block, rbf in zip(model.interaction_blocks, rbf_expansion):
            x = x + block(x, flash=graph._replace(features=(distances, rbf)))
        energy = model.output_network(x, data) * valid
        energy = scatter(
            energy,
            data.batch,
            dim=0,
            reduce="sum",
            dim_size=get_num_graphs(data),
        )
        data.out[model.name] = {
            ENERGY_KEY: energy.flatten(),
            "radial_filters": model.rbf_layer.get_regularization_parameters(),
        }
        return data
