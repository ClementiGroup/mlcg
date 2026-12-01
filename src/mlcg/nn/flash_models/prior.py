"""
Flash paths of the priors of :mod:`mlcg.nn.prior`
(:class:`~mlcg.nn.flash_models.FlashPath`): one fused energy op per prior
class that has one.
"""

from ...data import AtomicData, get_num_graphs
from ..kernels.models.prior import (
    flash_dihedral,
    flash_harmonic_angles,
    flash_harmonic_bonds,
    flash_repulsion,
)
from ..prior import (
    Dihedral,
    GeneralAngles,
    GeneralBonds,
    HarmonicAngles,
    HarmonicBonds,
    Repulsion,
)
from .path import FlashPath, flash_path_for


class PriorFlash(FlashPath):
    """Flash path of a prior: its energy from the fused op ``op``, with the
    arguments its family builds in :meth:`arguments` from the parameters of
    ``data2parameters`` (per-type tables or the per-interaction buffers of
    a specialised prior). The ops have no periodic cell shifts, so periodic
    data runs the standard path."""

    op = None

    def handles(self, data: AtomicData) -> bool:
        return data.get("pbc") is None or data.get("cell") is None

    def arguments(self, prior, data: AtomicData) -> dict:
        raise NotImplementedError

    def forward(self, prior, data: AtomicData) -> AtomicData:
        neighbor_list = data.neighbor_list[prior.name]
        energy = self.op(
            data.pos,
            data.atom_types,
            neighbor_list["index_mapping"],
            neighbor_list["mapping_batch"],
            num_graphs=get_num_graphs(data),
            **self.arguments(prior, data),
        )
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


@flash_path_for(Repulsion)
class RepulsionFlash(PriorFlash):
    """Flash path of :class:`~mlcg.nn.prior.repulsion.Repulsion`."""

    op = staticmethod(flash_repulsion)

    def arguments(self, prior, data: AtomicData) -> dict:
        return {"sigma": prior.sigma}
