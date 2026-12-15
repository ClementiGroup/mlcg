"""
Flash paths of the priors of :mod:`mlcg.nn.prior`
(:class:`~mlcg.nn.flash_models.FlashPath`): one fused energy op per prior
class that has one.
"""

from typing import Optional

import torch

from ...data import AtomicData, get_num_graphs
from ..kernels.models.prior import (
    flash_dihedral,
    flash_exp_repulsion,
    flash_fast_cutoff_exp_repulsion,
    flash_fast_cutoff_repulsion,
    flash_harmonic_angles,
    flash_harmonic_angles_raw,
    flash_harmonic_bonds,
    flash_harmonic_impropers,
    flash_periodic_angle,
    flash_quartic_angles,
    flash_quartic_angles_raw,
    flash_quartic_bonds,
    flash_repulsion,
    flash_restricted_quartic,
    flash_shifted_harmonic_angles_raw,
    flash_shifted_harmonic_impropers,
)
from ..prior import (
    CutoffExpRepulsion,
    CutoffRepulsion,
    Dihedral,
    ExpRepulsion,
    GeneralAngles,
    GeneralBonds,
    HarmonicAngles,
    HarmonicBonds,
    HarmonicImpropers,
    PeriodicAngles,
    QuarticAngles,
    QuarticBonds,
    QuarticRawAngles,
    Repulsion,
    RestrictedQuartic,
    ScaledCutoffExpRepulsion,
    ShiftedHarmonicAnglesRaw,
)
from ..prior.harmonic import HarmonicAnglesRaw, ShiftedPeriodicHarmonicImpropers
from ..prior.repulsion import FastCutoffExpRepulsion, FastCutoffRepulsion
from ..kernels.pbc import cell_validity, check_cells, periodic_cells
from .path import TABLE_TOLERANCE, FlashPath, flash_path_for
from .radius import RadiusGraphFlash


class PriorFlash(FlashPath):
    """Flash path of a prior: its energy from the fused op ``op``, with the
    arguments its family builds in :meth:`arguments` from the parameters of
    ``data2parameters`` (per-type tables or the per-interaction buffers of
    a specialised prior). With a periodic cell the atoms of an interaction
    are taken at their images nearest to its first atom
    (:func:`~mlcg.nn.kernels.pbc.minimum_image`). The cell must be in
    reduced form: :meth:`prepare` raises otherwise, and a call gives NaN
    energies. The standard path rounds fractional coordinates instead: the
    same image in an orthorhombic cell, and in a tilted one for
    interactions shorter than a quarter of the cell."""

    op = None

    def prepare(
        self,
        prior,
        data: AtomicData,
        num_knots: Optional[int] = None,
        tolerance: float = TABLE_TOLERANCE,
    ):
        """Raises ``ValueError`` for a periodic cell the kernels can't use."""
        check_cells(data.get("cell"), data.get("pbc"), 0.0)

    def arguments(self, prior, data: AtomicData) -> dict:
        raise NotImplementedError

    def forward(self, prior, data: AtomicData) -> AtomicData:
        neighbor_list = data.neighbor_list[prior.name]
        num_graphs = get_num_graphs(data)
        # as the standard path: no image without both a cell and pbc
        cell = data.get("cell") if data.get("pbc") is not None else None
        cell, pbc = periodic_cells(
            cell, data.get("pbc"), num_graphs, data.pos.device
        )
        energy = self.op(
            data.pos,
            data.atom_types,
            neighbor_list["index_mapping"],
            neighbor_list["mapping_batch"],
            cell,
            pbc,
            num_graphs=num_graphs,
            **self.arguments(prior, data),
        )
        if cell.numel():
            valid = cell_validity(cell, pbc, 0.0)
            energy = energy * torch.where(valid, 1.0, torch.nan)
        data.out.setdefault(prior.name, {})["energy"] = energy
        return data


class HarmonicFlash(PriorFlash):
    """Flash path of the :class:`~mlcg.nn.prior.harmonic.Harmonic` priors."""

    def arguments(self, prior, data: AtomicData) -> dict:
        params = prior.data2parameters(data)
        return {"k": params["k"], "x_0": params["x0"]}


@flash_path_for(HarmonicBonds, GeneralBonds)
class HarmonicBondsFlash(HarmonicFlash):
    op = staticmethod(flash_harmonic_bonds)


@flash_path_for(HarmonicAngles, GeneralAngles)
class HarmonicAnglesFlash(HarmonicFlash):
    op = staticmethod(flash_harmonic_angles)


@flash_path_for(HarmonicAnglesRaw)
class HarmonicAnglesRawFlash(HarmonicFlash):
    op = staticmethod(flash_harmonic_angles_raw)


@flash_path_for(ShiftedHarmonicAnglesRaw)
class ShiftedHarmonicAnglesRawFlash(HarmonicFlash):
    op = staticmethod(flash_shifted_harmonic_angles_raw)


@flash_path_for(HarmonicImpropers)
class HarmonicImpropersFlash(HarmonicFlash):
    op = staticmethod(flash_harmonic_impropers)


@flash_path_for(ShiftedPeriodicHarmonicImpropers)
class ShiftedPeriodicHarmonicImpropersFlash(HarmonicFlash):
    op = staticmethod(flash_shifted_harmonic_impropers)


@flash_path_for(Dihedral)
class DihedralFlash(PriorFlash):
    """Flash path of :class:`~mlcg.nn.prior.fourier_series.Dihedral`."""

    op = staticmethod(flash_dihedral)

    def arguments(self, prior, data: AtomicData) -> dict:
        params = prior.data2parameters(data)
        return {
            "k1": params["k1s"],
            "k2": params["k2s"],
            "v_0": params["v_0"],
            "deg": prior.n_degs,
        }


@flash_path_for(PeriodicAngles)
class PeriodicAnglesFlash(DihedralFlash):
    """Flash path of :class:`~mlcg.nn.prior.fourier_series.PeriodicAngles`."""

    op = staticmethod(flash_periodic_angle)


@flash_path_for(Repulsion)
class RepulsionFlash(PriorFlash):
    """Flash path of :class:`~mlcg.nn.prior.repulsion.Repulsion`."""

    op = staticmethod(flash_repulsion)

    def arguments(self, prior, data: AtomicData) -> dict:
        return {"sigma": prior.sigma}


@flash_path_for(CutoffRepulsion)
class CutoffRepulsionFlash(RepulsionFlash):
    """Flash path of :class:`~mlcg.nn.prior.repulsion.CutoffRepulsion`."""

    def arguments(self, prior, data: AtomicData) -> dict:
        return {"sigma": prior.sigma, "cutoff": float(prior.cutoff)}


@flash_path_for(ExpRepulsion)
class ExpRepulsionFlash(PriorFlash):
    """Flash path of :class:`~mlcg.nn.prior.repulsion.ExpRepulsion`."""

    op = staticmethod(flash_exp_repulsion)

    def arguments(self, prior, data: AtomicData) -> dict:
        return {"alpha": prior.alpha, "r_0": prior.r_0}


@flash_path_for(CutoffExpRepulsion, ScaledCutoffExpRepulsion)
class CutoffExpRepulsionFlash(ExpRepulsionFlash):
    """Flash path of :class:`~mlcg.nn.prior.repulsion.CutoffExpRepulsion`;
    :class:`~mlcg.nn.prior.repulsion.ScaledCutoffExpRepulsion` scales the
    energy in its own ``forward``."""

    def arguments(self, prior, data: AtomicData) -> dict:
        return {
            "alpha": prior.alpha,
            "r_0": prior.r_0,
            "cutoff": float(prior.cutoff),
        }


class FastCutoffFlash(PriorFlash):
    """Flash path of a repulsion on the network's neighbour list
    (:class:`~mlcg.nn.gradients.NeighborSharingSumOut`), for the calls whose
    entry of ``data.neighbor_list`` holds the CSR of the network's flash
    search (``row_ptr``, ``col``, ``valid``): no host sync, periodic cells
    as in :mod:`~mlcg.nn.kernels.pbc`. Inference only: the kernels have no
    double backward."""

    def handles(self, data: AtomicData) -> bool:
        return not self.training

    def forward(self, prior, data: AtomicData) -> AtomicData:
        neighbor_list = data.neighbor_list[prior.name]
        _, cell, pbc = RadiusGraphFlash.cells(data)
        energy = self.op(
            data.pos,
            data.atom_types,
            neighbor_list["row_ptr"],
            neighbor_list["col"],
            prior.exclusion_table(data),
            data.batch,
            cell,
            pbc,
            num_graphs=get_num_graphs(data),
            cutoff=float(neighbor_list["rcut"]),
            **self.arguments(prior, data),
        )
        data.out[prior.name] = {"energy": energy * neighbor_list["valid"]}
        return data


@flash_path_for(FastCutoffRepulsion)
class FastCutoffRepulsionFlash(FastCutoffFlash):
    """Flash path of :class:`~mlcg.nn.prior.repulsion.FastCutoffRepulsion`."""

    op = staticmethod(flash_fast_cutoff_repulsion)

    def arguments(self, prior, data: AtomicData) -> dict:
        return {"sigma": prior.sigma}


@flash_path_for(FastCutoffExpRepulsion)
class FastCutoffExpRepulsionFlash(FastCutoffFlash):
    """Flash path of
    :class:`~mlcg.nn.prior.repulsion.FastCutoffExpRepulsion`."""

    op = staticmethod(flash_fast_cutoff_exp_repulsion)

    def arguments(self, prior, data: AtomicData) -> dict:
        return {"alpha": prior.alpha, "r_0": prior.r_0}


class PolynomialFlash(PriorFlash):
    """Flash path of the :class:`~mlcg.nn.prior.polynomial.Polynomial`
    priors: the per-type tables of the prior, or the per-interaction
    buffers of a specialised one."""

    def arguments(self, prior, data: AtomicData) -> dict:
        if hasattr(prior, "v_0"):
            return {"ks": prior.ks, "v_0": prior.v_0}
        return {"ks": prior.ks.t(), "v_0": prior.v_0s}


@flash_path_for(QuarticBonds)
class QuarticBondsFlash(PolynomialFlash):
    """Flash path of :class:`~mlcg.nn.prior.polynomial.QuarticBonds`."""

    op = staticmethod(flash_quartic_bonds)

    def arguments(self, prior, data: AtomicData) -> dict:
        x_0 = prior.x_0 if hasattr(prior, "x_0") else prior.x_0s
        return {**super().arguments(prior, data), "x_0": x_0}


@flash_path_for(QuarticAngles)
class QuarticAnglesFlash(PolynomialFlash):
    """Flash path of :class:`~mlcg.nn.prior.polynomial.QuarticAngles`."""

    op = staticmethod(flash_quartic_angles)


@flash_path_for(QuarticRawAngles)
class QuarticRawAnglesFlash(QuarticAnglesFlash):
    """Flash path of :class:`~mlcg.nn.prior.polynomial.QuarticRawAngles`."""

    op = staticmethod(flash_quartic_angles_raw)


@flash_path_for(RestrictedQuartic)
class RestrictedQuarticFlash(PriorFlash):
    """Flash path of
    :class:`~mlcg.nn.prior.restricted_bending.RestrictedQuartic`."""

    op = staticmethod(flash_restricted_quartic)

    def arguments(self, prior, data: AtomicData) -> dict:
        names = ("a", "b", "c", "d", "k", "v_0")
        return {name: getattr(prior, name) for name in names}
