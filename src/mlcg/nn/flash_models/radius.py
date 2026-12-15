"""
The neighbour search of the flash path of a model with a radius graph,
shared by the models' flash paths (:class:`RadiusGraphFlash`).
"""

from typing import Optional

import torch

from ...data.atomic_data import AtomicData
from ...neighbor_list.neighbor_list import (
    data_excluded_order,
    make_neighbor_list,
)
from ..kernels import RadiusCSR, csr_from_edge_index
from ..kernels.pbc import check_cells, minimum_image_vectors, periodic_cells
from .path import TABLE_TOLERANCE, FlashPath, flash_of


def fill_neighbor_lists(networks, data: AtomicData, csr_only: bool = False):
    """Gives ``data`` a ``neighbor_list`` dictionary with the list of every
    one of ``networks`` (the modules that reuse one), built once for all its
    readers: by the search of its flash path if it has one (the mlcg list
    with its CSR), else by its standard search. With ``csr_only`` a flash
    path stores only its CSR (:meth:`RadiusGraphFlash.csr_neighbor_list`,
    no host sync): every reader must then read the CSR."""
    neighbor_lists = dict(data.get("neighbor_list") or {})
    for module in networks:
        flash = flash_of(module)
        if flash is None:
            # TODO: one interface for the cutoff of every network
            cutoff = getattr(module, "r_max", None)
            if cutoff is None:
                cutoff = module.rbf_layer.cutoff.cutoff_upper
            neighbor_lists.update(
                module.neighbor_list(data, cutoff, module.max_num_neighbors)
            )
        elif csr_only:
            neighbor_lists.update(flash.csr_neighbor_list(module, data))
        else:
            neighbor_lists.update(flash.neighbor_list(module, data, csr=True))
    data.neighbor_list = neighbor_lists


class RadiusGraphFlash(FlashPath):
    """Flash path of a model whose graph is a radius graph within the
    model cutoff extracted via ``cutoff_of``: a sync-free neighbour search
    (:class:`~mlcg.nn.kernels.RadiusCSR`, a destination CSR of a symmetric
    list), with the CSR of the excluded pairs it was prepared with.
    Subclasses add the model's ``forward`` and its inference state."""

    def __init__(self, model: torch.nn.Module):
        super().__init__(model)
        self.neighbors = RadiusCSR(self.cutoff_of(model))

    def prepare(
        self,
        model: torch.nn.Module,
        data: AtomicData,
        num_knots: Optional[int] = None,
        tolerance: float = TABLE_TOLERANCE,
    ):
        """Checks ``data`` (:meth:`check_data`) and stores the CSR of its
        excluded pairs for the following calls, used while the pairs keep
        their shape (other pairs of that shape give NaN energies);
        ``data`` may be an empty ``AtomicData`` for a model without
        exclusions."""
        self.check_data(model, data)
        pairs = self.excluded_pairs(model, data)
        self.neighbors.store_exclusions(
            pairs, 0 if pairs is None else data.pos.shape[0]
        )

    def drop_inference(self):
        self.neighbors.store_exclusions(None)

    def radius_graph(
        self, model: torch.nn.Module, data: AtomicData, resize: bool = False
    ):
        """The sync-free radius graph (destination CSR of a symmetric list,
        minimum image): ``row_ptr, col, valid, cell, pbc``, ``valid`` NaN if
        the search overflowed, unless ``resize`` (one host sync) reran it."""
        ptr, cell, pbc = self.cells(data)
        search = (data.pos.detach(), data.batch, ptr, cell, pbc)
        excluded = self.excluded_pairs(model, data)
        row_ptr, col, valid = self.neighbors(*search, excluded)
        if resize and valid.isnan():
            self.neighbors.reserve(*search)
            row_ptr, col, valid = self.neighbors(*search, excluded)
        return row_ptr, col, valid, cell, pbc

    def _searched_edges(self, model: torch.nn.Module, data: AtomicData):
        """:meth:`radius_graph` of checked ``data``, resized, and its edges."""
        self.check_data(model, data)
        graph = self.radius_graph(model, data, resize=True)
        return graph, self.edge_vectors(data, *graph[:2], *graph[3:])

    def edges(self, model: torch.nn.Module, data: AtomicData):
        """``(row_ptr, col, valid, cell, pbc), (src, dst, vectors)`` in row
        order for the exact kernels: from a compatible neighbour list of
        ``data`` (it must be symmetric), else from :meth:`_searched_edges`."""
        neighbor_list = data.neighbor_list.get(model.name)
        if not model.is_nl_compatible(neighbor_list):
            return self._searched_edges(model, data)
        edge_index = neighbor_list["index_mapping"]
        row_ptr, col, order = csr_from_edge_index(edge_index, data.pos.shape[0])
        src, dst = edge_index[:, order]
        vectors = data.pos[dst] - data.pos[src]
        if neighbor_list["cell_shifts"] is not None:
            vectors = vectors + neighbor_list["cell_shifts"][order]
        _, cell, pbc = self.cells(data)
        return (row_ptr, col, 1.0, cell, pbc), (src, dst, vectors)

    def reads_csr(self, model: torch.nn.Module) -> bool:
        """Whether ``forward`` needs only the CSR of the graph (:meth:`graph`):
        no per-edge tensors, so no host sync."""
        return False

    def graph(self, model: torch.nn.Module, data: AtomicData):
        """:meth:`radius_graph`, or the one stored in ``data.neighbor_list``
        by :meth:`csr_neighbor_list` or :meth:`neighbor_list`."""
        entry = data.neighbor_list.get(model.name)
        if entry is None or "row_ptr" not in entry:
            return self.radius_graph(model, data)
        _, cell, pbc = self.cells(data)
        return entry["row_ptr"], entry["col"], entry["valid"], cell, pbc

    @torch.no_grad()
    def csr_neighbor_list(
        self, model: torch.nn.Module, data: AtomicData
    ) -> dict:
        """:meth:`radius_graph` as the model's entry of
        ``data.neighbor_list``, for the modules that read a CSR
        (:meth:`graph`): ``row_ptr``, ``col``, ``valid`` and ``rcut``, with
        no host sync. Not an mlcg neighbour list (no ``index_mapping``)."""
        row_ptr, col, valid, _, _ = self.radius_graph(model, data)
        entry = {"row_ptr": row_ptr, "col": col, "valid": valid}
        return {model.name: {**entry, "rcut": self.neighbors.cutoff}}

    @torch.no_grad()
    def neighbor_list(
        self, model: torch.nn.Module, data: AtomicData, csr: bool = False
    ) -> dict:
        """The mlcg neighbour list of :meth:`_searched_edges` (no cap), which
        :meth:`edges` reuses, with the CSR it comes from (``row_ptr``,
        ``col``, ``valid``, which :meth:`graph` reuses) if ``csr``;
        ``ValueError`` for data the path can't use."""
        (row_ptr, col, valid, _, _), (src, dst, vectors) = self._searched_edges(
            model, data
        )
        if valid.isnan():
            raise ValueError(
                "The excluded pairs differ from the ones stored by "
                "prepare_flash_paths"
            )
        neighbor_list = make_neighbor_list(
            tag=model.name,
            order=2,
            index_mapping=torch.stack([src, dst]),
            mapping_batch=data.batch[src],
            cell_shifts=vectors - (data.pos[dst] - data.pos[src]),
            rcut=self.neighbors.cutoff,
            self_interaction=False,
            excluded_order=getattr(model, "excluded_order", 1),
        )
        if csr:
            neighbor_list.update(row_ptr=row_ptr, col=col, valid=valid)
        return {model.name: neighbor_list}

    @staticmethod
    def cells(data: AtomicData):
        """``ptr`` of ``data`` and its cells (:func:`periodic_cells`)."""
        ptr = (
            data.ptr
            if hasattr(data, "ptr")
            else data.pos.new_tensor([0, data.pos.shape[0]], dtype=torch.long)
        )
        cell, pbc = periodic_cells(
            data.get("cell"), data.get("pbc"), ptr.numel() - 1, data.pos.device
        )
        return ptr, cell, pbc

    @staticmethod
    def cutoff_of(model) -> float:
        """The radius of the model's graph."""
        raise NotImplementedError

    @staticmethod
    def excluded_pairs(
        model: torch.nn.Module, data: AtomicData
    ) -> Optional[torch.Tensor]:
        """The data's excluded pairs, ``None`` without them. Every call
        checks only that they are present exactly when the model excludes
        pairs (no host sync); their order is checked once, where the data
        enters the flash path (:meth:`check_data`)."""
        excluded = data.get("excluded_pairs")
        order = getattr(model, "excluded_order", 1)
        # branches, not `bool(excluded) != (order > 1)`: under
        # torch.compile(dynamic=True) `order` is a SymInt
        if excluded:
            if order == 1:
                raise ValueError(
                    "The data has excluded pairs, the model excludes none "
                    "(excluded_order 1)"
                )
            return excluded["index_mapping"]
        if order > 1:
            raise ValueError(
                f"The model has excluded_order {order}, the data has no "
                "excluded pairs"
            )
        return None

    def check_data(self, model: torch.nn.Module, data: AtomicData):
        """Raises for data the flash path can't use: an unsupported cell, or
        excluded pairs of another order than the model's (one host sync)."""
        check_cells(data.get("cell"), data.get("pbc"), self.neighbors.cutoff)
        order = getattr(model, "excluded_order", 1)
        if data_excluded_order(data) != order:
            raise ValueError(
                f"The data has excluded_order {data_excluded_order(data)}, "
                f"the model {order}"
            )

    @staticmethod
    def edge_vectors(data: AtomicData, row_ptr, col, cell, pbc):
        """Sources, destinations and minimum-image vectors of the edges in
        row order (one host sync: the number of edges)."""
        num_edges = int(row_ptr[-1])
        dst = torch.repeat_interleave(
            torch.arange(len(row_ptr) - 1, device=col.device),
            row_ptr.diff(),
            output_size=num_edges,
        )
        src = col[:num_edges].long()
        vectors = minimum_image_vectors(
            data.pos[dst] - data.pos[src], cell, pbc, data.batch[dst]
        )
        return src, dst, vectors
