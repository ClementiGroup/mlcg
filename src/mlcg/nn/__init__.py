from .gradients import GradientsOut, SumOut, NeighborSharingSumOut, EnergyOut
from .schnet import (
    SchNet,
    StandardSchNet,
    RBFRegularizedSchNet,
)
from .noise_schnet import (
    NoiseEmbedSchNet,
)
from .radial_basis import GaussianBasis, ExpNormalBasis, SkewedMuGaussianBasis
from .cutoff import CosineCutoff, IdentityCutoff
from .losses import (
    ForceMSE,
    ForceRMSE,
    Loss,
    EnergyMSE,
    VarianceRegularizedMSE,
    DistributionMatchingMSE,
)
from .prior import (
    Harmonic,
    HarmonicAngles,
    HarmonicBonds,
    Repulsion,
    Dihedral,
    Polynomial,
    QuarticAngles,
    QuarticRawAngles,
    QuarticBonds,
)
from .mlp import MLP, TypesMLP
from .attention import ExactAttention, FavorAttention, Nonlocalinteractionblock
from .pyg_forward_compatibility import (
    get_refreshed_cfconv_layer,
    get_refreshed_painninteracition_layer,
    refresh_module_,
    load_and_adapt_old_checkpoint,
    fixed_pyg_inspector,
)
from .painn import PaiNN, StandardPaiNN, RBFRegularizedPaiNN
from .mace import MACE, StandardMACE, RBFRegularizedMACE, refresh_oeq_conv_
from .so3krates import So3krates, StandardSo3krates
from .lr_scheduler import CustomStepLR
from .utils import sparsify_prior_module, desparsify_prior_module
from .allegro import StandardAllegro
from .flash_models import (
    FlashPath,
    enable_flash_kernels,
    flash_of,
    flash_path_for,
    optimize_for_inference,
)

# the flash paths of the classes above register themselves on import
from .flash_models import prior as _flash_prior, schnet as _flash_schnet
from .kernels import RadiusCSR, csr_from_edge_index
from .training import optimize_for_training, CompiledTraining

__all__ = [
    "optimize_for_training",
    "CompiledTraining",
    "GradientsOut",
    "SumOut",
    "NeighborSharingSumOut",
    "EnergyOut",
    "SchNet",
    "StandardSchNet",
    "RBFRegularizedSchNet",
    "NoiseEmbedSchNet",
    "GaussianBasis",
    "ExpNormalBasis",
    "SkewedMuGaussianBasis",
    "FilteredExpNormalBasis",
    "FilteredGaussianBasis",
    "CosineCutoff",
    "IdentityCutoff",
    "ForceMSE",
    "ForceRMSE",
    "Loss",
    "EnergyMSE",
    "VarianceRegularizedMSE",
    "DistributionMatchingMSE",
    "Harmonic",
    "HarmonicAngles",
    "HarmonicBonds",
    "Repulsion",
    "Dihedral",
    "Polynomial",
    "QuarticAngles",
    "MLP",
    "TypesMLP",
    "Attention",
    "Residual",
    "Residual_MLP",
    "ResidualStack",
    "ExactAttention",
    "FavorAttention",
    "Nonlocalinteractionblock",
    "get_refreshed_cfconv_layer",
    "get_refreshed_painninteracition_layer",
    "refresh_module_",
    "load_and_adapt_old_checkpoint",
    "fixed_pyg_inspector",
    "sparsify_prior_module",
    "desparsify_prior_module",
    "PaiNN",
    "StandardPaiNN",
    "RBFRegularizedPaiNN",
    "MACE",
    "StandardMACE",
    "refresh_oeq_conv_",
    "ScaleShiftMACE",
    "StandardScaleShiftMACE",
    "So3krates",
    "StandardSo3krates",
    "CustomStepLR",
    "StandardAllegro",
    "FlashPath",
    "enable_flash_kernels",
    "flash_of",
    "flash_path_for",
    "optimize_for_inference",
    "RadiusCSR",
    "csr_from_edge_index",
]
