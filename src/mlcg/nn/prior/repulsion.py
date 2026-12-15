import numpy as np
import torch
from typing import Final, Optional, Dict

from .base import _Prior
from ..flash_models.path import flash_of
from ...data import AtomicData, get_num_graphs
from ...utils import sum_per_graph
from ...geometry.topology import Topology
from ...geometry.internal_coordinates import (
    compute_distances,
)


class Repulsion(_Prior):
    r"""1-D power law repulsion prior for feature :math:`x` of the form:

    .. math::

        U_{ \textnormal{Repulsion}}(x) = \left(\frac{\sigma}{x}\right)^6

    where :math:`\sigma` is the excluded volume.

    Parameters
    ----------
    statistics:
        Dictionary of interaction parameters for each type of atom pair,
        where the keys are tuples of interacting bead types and the
        corresponding values define the interaction parameters. These
        Can be hand-designed or taken from the output of
        `mlcg.geometry.statistics.compute_statistics`, but must minimally
        contain the following information for each key:

        .. code-block:: python

            tuple(*specific_types) : {
                "sigma" : #torch.Tensor scalar that describes the excluded
                    #volume of the two interacting atoms.
                ...

                }
        The keys can be tuples of 2 integer atom types.
    """

    name: Final[str] = "repulsion"
    _neighbor_list_name = "fully connected"

    def __init__(self, statistics: Dict) -> None:
        super(Repulsion, self).__init__()
        keys = torch.tensor(list(statistics.keys()), dtype=torch.long)
        self.allowed_interaction_keys = list(statistics.keys())
        self.order = 2
        self.name = self.name
        unique_types = torch.unique(keys.flatten())
        assert unique_types.min() >= 0
        max_type = unique_types.max()
        sizes = tuple([max_type + 1 for _ in range(self.order)])
        sigma = torch.zeros(sizes)
        for key in statistics.keys():
            sigma[key] = statistics[key]["sigma"]
        self.register_buffer("sigma", sigma)

    def data2features(self, data: AtomicData) -> torch.Tensor:
        """Computes features for the harmonic interaction from
        an AtomicData instance)

        Parameters
        ----------
        data:
            Input `AtomicData` instance

        Returns
        -------
        torch.Tensor:
            Tensor of computed features
        """

        mapping = data.neighbor_list[self.name]["index_mapping"]
        pbc = getattr(data, "pbc", None)
        cell = getattr(data, "cell", None)
        return self.compute_features(
            pos=data.pos,
            mapping=mapping,
            pbc=pbc,
            cell=cell,
            batch=data.batch,
        )

    def forward(self, data: AtomicData) -> AtomicData:
        """Forward pass through the repulsion interaction.

        Parameters
        ----------
        data:
            Input AtomicData instance that possesses an appropriate
            neighbor list containing both an 'index_mapping'
            field and a 'mapping_batch' field for accessing
            beads relevant to the interaction and scattering
            the interaction energies onto the correct example/structure
            respectively.

        Returns
        -------
        AtomicData:
            Updated AtomicData instance with the 'out' field
            populated with the predicted energies for each
            example/structure
        """

        flash = flash_of(self)
        if flash is not None and flash.handles(data):
            return flash(self, data)
        mapping = data.neighbor_list[self.name]["index_mapping"]
        mapping_batch = data.neighbor_list[self.name]["mapping_batch"]
        interaction_types = tuple(
            data.atom_types[mapping[ii]] for ii in range(self.order)
        )
        features = self.data2features(data)
        y = Repulsion.compute(features, self.sigma[interaction_types])
        y = sum_per_graph(y, mapping_batch, get_num_graphs(data))
        data.out.setdefault(self.name, {})["energy"] = y
        return data

    @staticmethod
    def compute_features(
        pos: torch.Tensor,
        mapping: torch.Tensor,
        pbc: torch.Tensor = None,
        cell: torch.Tensor = None,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        if all([feat != None for feat in [pbc, cell]]):
            cell_shifts = _Prior._get_cell_shifts(
                pos, mapping, pbc, cell, batch
            )
        else:
            cell_shifts = None
        return compute_distances(pos, mapping, cell_shifts)

    @staticmethod
    def compute(x, sigma):
        """Method defining the repulsion interaction"""
        rr = (sigma / x) * (sigma / x)
        return rr * rr * rr

    @staticmethod
    def fit_from_values(
        values: torch.Tensor,
        percentile: Optional[float] = 1,
        cutoff: Optional[float] = None,
    ) -> Dict:
        """Method for fitting interaction parameters directly from input features

        Parameters
        ----------
        values:
            Input features as a tensor of shape (n_frames)
        percentile:
            If specified, the sigma value is calculated using the specified
            distance percentile (eg, percentile = 1) sets the sigma value
            at the location of the 1th percentile of pairwise distances. This
            option is useful for estimating repulsions for distance distribtions
            with long lower tails or lower distance outliers. Must be a number from
            0 to 1
        cutoff:
            If specified, only those input values below this cutoff will be used in
            evaluating the percentile

        Returns
        -------
        Dict:
            Dictionary of interaction parameters as retrived through
            `scipy.optimize.curve_fit`
        """
        values = values.numpy()
        if cutoff != None:
            values = values[values < cutoff]
        sigma = torch.tensor(np.percentile(values, percentile))
        stat = {"sigma": sigma}
        return stat

    @staticmethod
    def fit_from_potential_estimates(
        bin_centers_nz: torch.Tensor,
        dG_nz: torch.Tensor,
        percentile: Optional[float] = None,
    ) -> Dict:
        r"""Method for fitting interaction parameters from data

        Parameters
        ----------
        bin_centers:
            Bin centers from a discrete histgram used to estimate the energy
            through logarithmic inversion of the associated Boltzmann factor
        dG_nz:
            The value of the energy :math:`U` as a function of the bin
            centers, as retrived via:

            ..math::

                U(x) = -\frac{1}{\beta}\log{ \left( p(x)\right)}

            where :math:`\beta` is the inverse thermodynamic temperature and
            :math:`p(x)` is the normalized probability distribution of
            :math:`x`.


        Returns
        -------
        Dict:
            Dictionary of interaction parameters as retrived through
            `scipy.optimize.curve_fit`
        """

        delta = bin_centers_nz[1] - bin_centers_nz[0]
        sigma = bin_centers_nz[0] - 0.5 * delta
        stat = {"sigma": sigma}
        return stat

    @staticmethod
    def neighbor_list(topology: Topology) -> Dict:
        """Method for computing a neighbor list from a topology
        and a chosen feature type.

        Parameters
        ----------
        topology:
            A Topology instance with a defined fully-connected
            set of edges.

        Returns
        -------
        Dict:
            Neighborlist of the fully-connected distances
            according to the supplied topology
        """

        return {
            Repulsion.name: topology.neighbor_list(
                Repulsion._neighbor_list_name
            )
        }


class CutoffRepulsion(Repulsion):
    def __init__(
        self, statistics: Dict, cutoff: float, name: str = "repulsion"
    ) -> None:
        super().__init__(statistics=statistics)
        self.cutoff = cutoff
        self.name = name

    @staticmethod
    def compute_with_dev(x, sigma):
        r"""Method defining the repulsion and its derivative"""
        orig = CutoffRepulsion.compute(x, sigma)
        deriv = -6 * orig / x
        return orig, deriv

    def forward(self, data: AtomicData) -> AtomicData:
        """Forward pass through the repulsion interaction.

        Parameters
        ----------
        data:
            Input AtomicData instance that possesses an appropriate
            neighbor list containing both an 'index_mapping'
            field and a 'mapping_batch' field for accessing
            beads relevant to the interaction and scattering
            the interaction energies onto the correct example/structure
            respectively.

        Returns
        -------
        AtomicData:
            Updated AtomicData instance with the 'out' field
            populated with the predicted energies for each
            example/structure
        """

        flash = flash_of(self)
        if flash is not None and flash.handles(data):
            return flash(self, data)
        features = self.data2features(data)
        # filter all distances that are larger than the cutoff
        mask = features < self.cutoff
        features = features[mask]
        mapping = data.neighbor_list[self.name]["index_mapping"][:, mask]
        mapping_batch = data.neighbor_list[self.name]["mapping_batch"][mask]
        interaction_types = tuple(
            data.atom_types[mapping[ii]] for ii in range(self.order)
        )

        y = Repulsion.compute(features, self.sigma[interaction_types])
        yc, dyc = CutoffRepulsion.compute_with_dev(
            self.cutoff, self.sigma[interaction_types]
        )
        # ensure that the cutoff is continupus
        y = y - yc - (features - self.cutoff) * (dyc)
        y = sum_per_graph(y, mapping_batch, get_num_graphs(data))
        data.out[self.name] = {"energy": y}
        return data

    @classmethod
    def from_base(cls, repulsion: Repulsion, cutoff: float):
        prior_stats = {}
        for key in repulsion.allowed_interaction_keys:
            single_sigma = repulsion.sigma[key]
            prior_stats[key] = {"sigma": single_sigma}
        return cls(statistics=prior_stats, cutoff=cutoff, name=repulsion.name)


class ExpRepulsion(_Prior):
    r"""1-D exp-6 potential repulsion prior for feature :math:`x` of the form:

    .. math::

        U_{ \textnormal{ExpRepulsion}}(x) = (6/\alpha)exp[\alpha(1 - x/r_0)]

    where :math:`\alpha` is the strength of the repulsion and :math:`r_0` is the excluded volume.

    Parameters
    ----------
    statistics:
        Dictionary of interaction parameters for each type of atom pair,
        where the keys are tuples of interacting bead types and the
        corresponding values define the interaction parameters. These
        Can be hand-designed or taken from the output of
        `mlcg.geometry.statistics.compute_statistics`, but must minimally
        contain the following information for each key:

        .. code-block:: python

            tuple(*specific_types) : {
                "alpha" : torch.Tensor scalar that describes the strength of the repulsion.
                "r_0" : torch.Tensor scalar that describes the excluded volume.
                ...

                }
        The keys can be tuples of 2 integer atom types.
    """

    name: Final[str] = "repulsion"
    _neighbor_list_name = "fully connected"

    def __init__(self, statistics: Dict) -> None:
        super(ExpRepulsion, self).__init__()
        keys = torch.tensor(list(statistics.keys()), dtype=torch.long)
        self.allowed_interaction_keys = list(statistics.keys())
        self.order = 2
        self.name = self.name
        unique_types = torch.unique(keys.flatten())
        assert unique_types.min() >= 0
        max_type = unique_types.max()
        sizes = tuple([max_type + 1 for _ in range(self.order)])
        alpha = torch.zeros(sizes)
        r_0 = torch.zeros(sizes)
        for key in statistics.keys():
            alpha[key] = statistics[key]["alpha"]
            r_0[key] = statistics[key]["r_0"]
        self.register_buffer("alpha", alpha)
        self.register_buffer("r_0", r_0)

    def data2features(self, data: AtomicData) -> torch.Tensor:
        """Computes features for the harmonic interaction from
        an AtomicData instance)
        """

        mapping = data.neighbor_list[self.name]["index_mapping"]
        pbc = getattr(data, "pbc", None)
        cell = getattr(data, "cell", None)
        return ExpRepulsion.compute_features(
            pos=data.pos, mapping=mapping, pbc=pbc, cell=cell, batch=data.batch
        )

    def forward(self, data: AtomicData) -> AtomicData:
        """Forward pass through the repulsion interaction.

        Parameters
        ----------
        data:
            Input AtomicData instance that possesses an appropriate
            neighbor list containing both an 'index_mapping'
            field and a 'mapping_batch' field for accessing
            beads relevant to the interaction and scattering
            the interaction energies onto the correct example/structure
            respectively.

        Returns
        -------
        AtomicData:
            Updated AtomicData instance with the 'out' field
            populated with the predicted energies for each
            example/structure
        """

        flash = flash_of(self)
        if flash is not None and flash.handles(data):
            return flash(self, data)
        mapping = data.neighbor_list[self.name]["index_mapping"]
        mapping_batch = data.neighbor_list[self.name]["mapping_batch"]
        interaction_types = tuple(
            data.atom_types[mapping[ii]] for ii in range(self.order)
        )
        features = self.data2features(data)
        y = ExpRepulsion.compute(
            features, self.alpha[interaction_types], self.r_0[interaction_types]
        )
        y = sum_per_graph(y, mapping_batch, get_num_graphs(data))
        data.out[self.name] = {"energy": y}
        return data

    @staticmethod
    def compute_features(
        pos: torch.Tensor,
        mapping: torch.Tensor,
        pbc: torch.Tensor = None,
        cell: torch.Tensor = None,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        if all([feat != None for feat in [pbc, cell]]):
            cell_shifts = _Prior._get_cell_shifts(
                pos, mapping, pbc, cell, batch
            )
        else:
            cell_shifts = None
        return compute_distances(pos, mapping, cell_shifts)

    @staticmethod
    def compute(x, alpha, r_0):
        """Method defining the repulsion interaction"""
        rr = 1 - (x / r_0)
        return (6 / alpha) * torch.exp(alpha * rr)

    @staticmethod
    def neighbor_list(topology: Topology) -> Dict:
        """Method for computing a neighbor list from a topology
        and a chosen feature type.
        """
        return {
            ExpRepulsion.name: topology.neighbor_list(
                ExpRepulsion._neighbor_list_name
            )
        }


class CutoffExpRepulsion(ExpRepulsion):
    def __init__(
        self, statistics: Dict, cutoff: float, name: str = "repulsion"
    ) -> None:
        super().__init__(statistics=statistics)
        self.cutoff = cutoff
        self.name = name

    @staticmethod
    def compute_with_dev(x, alpha, r_0):
        r"""Method defining the repulsion and its derivative"""
        orig = CutoffExpRepulsion.compute(x, alpha, r_0)
        deriv = -(alpha / r_0) * orig
        return orig, deriv

    def forward(self, data: AtomicData) -> AtomicData:
        """Forward pass through the repulsion interaction.

        Parameters
        ----------
        data:
            Input AtomicData instance that possesses an appropriate
            neighbor list containing both an 'index_mapping'
            field and a 'mapping_batch' field for accessing
            beads relevant to the interaction and scattering
            the interaction energies onto the correct example/structure
            respectively.

        Returns
        -------
        AtomicData:
            Updated AtomicData instance with the 'out' field
            populated with the predicted energies for each
            example/structure
        """

        flash = flash_of(self)
        if flash is not None and flash.handles(data):
            return flash(self, data)
        features = self.data2features(data)
        # filter all distances that are larger than the cutoff
        mask = features < self.cutoff
        features = features[mask]
        mapping = data.neighbor_list[self.name]["index_mapping"][:, mask]
        mapping_batch = data.neighbor_list[self.name]["mapping_batch"][mask]
        interaction_types = tuple(
            data.atom_types[mapping[ii]] for ii in range(self.order)
        )

        y = ExpRepulsion.compute(
            features, self.alpha[interaction_types], self.r_0[interaction_types]
        )
        yc, dyc = CutoffExpRepulsion.compute_with_dev(
            self.cutoff,
            self.alpha[interaction_types],
            self.r_0[interaction_types],
        )
        # ensure that the cutoff is continupus
        y = y - yc - (features - self.cutoff) * dyc
        # we can override the
        y = sum_per_graph(y, mapping_batch, get_num_graphs(data))
        data.out[self.name] = {"energy": y}
        return data

    @classmethod
    def from_base(cls, repulsion: ExpRepulsion, cutoff: float):
        """initialize a CutoffExpRepulsion from a normal ExpRepulsion"""
        prior_stats = {}
        for key in repulsion.allowed_interaction_keys:
            single_alpha = repulsion.alpha[key]
            single_r_0 = repulsion.r_0[key]
            prior_stats[key] = {"alpha": single_alpha, "r_0": single_r_0}
        return cls(statistics=prior_stats, cutoff=cutoff, name=repulsion.name)


class _BaseFastRepulsion:

    @staticmethod
    def build_exclusion_table(
        exclusions_nls: torch.Tensor,
        n_atoms: int,
        dtype: torch.dtype = torch.int32,
    ) -> torch.Tensor:
        r"""Compile (2, m) exclusions into a padded (n_atoms, width) table.

        Row `a` holds every `b` such that (a, b) is excluded and a < b, padded
        with -1. Only the a < b direction is stored, because queries are
        canonicalised to a < b before lookup.

        `dtype` is int32 to halve the gather bandwidth in the hot path; the
        comparison against int64 indices is a fused elementwise cast.
        """
        if exclusions_nls.numel() == 0:
            return torch.full(
                (n_atoms, 0), -1, dtype=dtype, device=exclusions_nls.device
            )

        lo, hi = torch.aminmax(exclusions_nls, dim=0)  # tolerate unsorted input
        if int(hi.max()) >= torch.iinfo(dtype).max:
            raise ValueError(f"atom index exceeds {dtype} range")

        counts = torch.bincount(lo, minlength=n_atoms)
        width = int(counts.max())

        # Stable sort groups equal `lo` contiguously; slot = offset within group.
        order = torch.argsort(lo, stable=True)
        lo_s, hi_s = lo[order], hi[order]
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(lo_s.numel(), device=lo.device) - starts[lo_s]

        table = torch.full((n_atoms, width), -1, dtype=dtype, device=lo.device)
        table[lo_s, slot] = hi_s.to(dtype)
        return table

    def exclusion_table(self, data: AtomicData) -> torch.Tensor:
        """The exclusion table of ``data``, built once and kept in this
        prior's entry of ``data.neighbor_list``."""
        neighbor_list = data.neighbor_list[self.name]
        if neighbor_list.get("exclusion_table") is None:
            neighbor_list["exclusion_table"] = self.build_exclusion_table(
                neighbor_list["index_mapping_exclusions"], data.pos.shape[0]
            )
        return neighbor_list["exclusion_table"]

    def flash_for(self, data: AtomicData):
        """The flash path, if it takes this call: it is attached, handles
        ``data``, and the shared entry holds the CSR of a flash search."""
        flash = flash_of(self)
        if (
            flash is not None
            and "row_ptr" in data.neighbor_list[self.name]
            and flash.handles(data)
        ):
            return flash
        return None

    @staticmethod
    def pair_mask(
        geometric_nls: torch.Tensor,
        excl_table: torch.Tensor,
    ) -> torch.Tensor:
        r"""Boolean mask over columns: True = keep (unique, canonical, included).

        Assumes `geometric_nls` is symmetric, i.e. every pair appears as both
        (i, j) and (j, i). True for radius_graph unless max_num_neighbors
        truncated the neighbor list.
        """
        i, j = geometric_nls[0], geometric_nls[1]
        nbrs = excl_table[i]  # (n, width) gather
        return (i < j) & (nbrs != j.unsqueeze(1).to(nbrs.dtype)).all(dim=1)


class FastCutoffRepulsion(CutoffRepulsion, _BaseFastRepulsion):
    def __init__(
        self, statistics: Dict, cutoff: float, name: str = "repulsion"
    ) -> None:
        super().__init__(statistics=statistics, cutoff=cutoff)
        self.name = name

    @staticmethod
    def compute_with_dev(x, sigma):
        r"""Method defining the repulsion and its derivative"""
        orig = CutoffRepulsion.compute(x, sigma)
        deriv = -6 * orig / x
        return orig, deriv

    def forward(self, data: AtomicData) -> AtomicData:
        """Forward pass through the repulsion interaction.

        Parameters
        ----------
        data:
            Input AtomicData instance that possesses an appropriate
            neighbor list containing both an 'index_mapping'
            field and a 'mapping_batch' field for accessing
            beads relevant to the interaction and scattering
            the interaction energies onto the correct example/structure
            respectively.

        Returns
        -------
        AtomicData:
            Updated AtomicData instance with the 'out' field
            populated with the predicted energies for each
            example/structure
        """

        flash = self.flash_for(data)
        if flash is not None:
            return flash(self, data)
        exclusion_table = self.exclusion_table(data)
        # the network neighbor list is shared under this prior's name
        # (see `NeighborSharingSumOutSumOut`)
        mask = self.pair_mask(
            data.neighbor_list[self.name]["index_mapping"], exclusion_table
        )
        mapping = data.neighbor_list[self.name]["index_mapping"][:, mask]
        cell_shifts = data.neighbor_list[self.name]["cell_shifts"][mask, :]
        mapping_batch = data.neighbor_list[self.name]["mapping_batch"][mask]
        # compute features
        features = compute_distances(data.pos, mapping, cell_shifts)

        cutoff = data.neighbor_list[self.name]["rcut"]

        interaction_types = tuple(
            data.atom_types[mapping[ii]] for ii in range(self.order)
        )

        y = Repulsion.compute(features, self.sigma[interaction_types])
        yc, dyc = CutoffRepulsion.compute_with_dev(
            cutoff, self.sigma[interaction_types]
        )
        # ensure that the cutoff is continupus
        y = y - yc - (features - cutoff) * (dyc)
        y = sum_per_graph(y, mapping_batch, get_num_graphs(data))
        data.out[self.name] = {"energy": y}
        return data

    @classmethod
    def from_base(cls, repulsion: CutoffRepulsion):
        prior_stats = {}
        for key in repulsion.allowed_interaction_keys:
            single_sigma = repulsion.sigma[key]
            prior_stats[key] = {"sigma": single_sigma}
        return cls(
            statistics=prior_stats, cutoff=repulsion.cutoff, name=repulsion.name
        )


class FastCutoffExpRepulsion(CutoffExpRepulsion, _BaseFastRepulsion):
    def __init__(
        self, statistics: Dict, cutoff: float, name: str = "repulsion"
    ) -> None:
        super().__init__(statistics=statistics, cutoff=cutoff)
        self.name = name

    def forward(self, data: AtomicData) -> AtomicData:
        """Forward pass through the repulsion interaction.

        Parameters
        ----------
        data:
            Input AtomicData instance that possesses an appropriate
            neighbor list containing both an 'index_mapping'
            field and a 'mapping_batch' field for accessing
            beads relevant to the interaction and scattering
            the interaction energies onto the correct example/structure
            respectively.

        Returns
        -------
        AtomicData:
            Updated AtomicData instance with the 'out' field
            populated with the predicted energies for each
            example/structure
        """

        flash = self.flash_for(data)
        if flash is not None:
            return flash(self, data)
        exclusion_table = self.exclusion_table(data)
        # the network neighbor list is shared under this prior's name
        # (see `NeighborSharingSumOutSumOut`)
        mask = self.pair_mask(
            data.neighbor_list[self.name]["index_mapping"], exclusion_table
        )
        mapping = data.neighbor_list[self.name]["index_mapping"][:, mask]
        cell_shifts = data.neighbor_list[self.name]["cell_shifts"][mask, :]
        mapping_batch = data.neighbor_list[self.name]["mapping_batch"][mask]
        # compute features
        features = compute_distances(data.pos, mapping, cell_shifts)

        cutoff = data.neighbor_list[self.name]["rcut"]
        interaction_types = tuple(
            data.atom_types[mapping[ii]] for ii in range(self.order)
        )

        y = ExpRepulsion.compute(
            features, self.alpha[interaction_types], self.r_0[interaction_types]
        )
        yc, dyc = CutoffExpRepulsion.compute_with_dev(
            cutoff,
            self.alpha[interaction_types],
            self.r_0[interaction_types],
        )
        # ensure that the cutoff is continupus
        y = y - yc - (features - cutoff) * dyc
        # we can override the
        y = sum_per_graph(y, mapping_batch, get_num_graphs(data))
        data.out[self.name] = {"energy": y}
        return data

    @classmethod
    def from_base(cls, repulsion: CutoffExpRepulsion):
        """initialize a CutoffExpRepulsion from a normal ExpRepulsion"""
        prior_stats = {}
        for key in repulsion.allowed_interaction_keys:
            single_alpha = repulsion.alpha[key]
            single_r_0 = repulsion.r_0[key]
            prior_stats[key] = {"alpha": single_alpha, "r_0": single_r_0}
        return cls(
            statistics=prior_stats, cutoff=repulsion.cutoff, name=repulsion.name
        )


class ScaledCutoffExpRepulsion(CutoffExpRepulsion):
    """:class:`CutoffExpRepulsion` whose energy is multiplied by `scale_factor`."""

    def __init__(
        self,
        statistics: Dict,
        cutoff: float,
        scale_factor: float,
        name: str = "repulsion",
    ) -> None:
        super().__init__(statistics=statistics, cutoff=cutoff, name=name)
        self.cutoff = cutoff
        self.scale_factor = scale_factor
        self.name = name

    def forward(self, data: AtomicData) -> AtomicData:
        """Method defining the repulsion interaction"""
        data = super().forward(data)
        data.out[self.name]["energy"] *= self.scale_factor
        return data

    @classmethod
    def from_base(cls, repulsion: CutoffExpRepulsion, scale_factor: float):
        """initialize a CutoffExpRepulsion from a normal ExpRepulsion"""
        prior_stats = {}
        for key in repulsion.allowed_interaction_keys:
            single_alpha = repulsion.alpha[key]
            single_r_0 = repulsion.r_0[key]
            prior_stats[key] = {"alpha": single_alpha, "r_0": single_r_0}
        return cls(
            statistics=prior_stats,
            scale_factor=scale_factor,
            cutoff=repulsion.cutoff,
            name=repulsion.name,
        )
