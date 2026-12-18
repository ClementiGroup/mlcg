# Written by Claude Fable 5.2 (claude-fable-5-2), an AI model by Anthropic.
"""Fixtures shared by the tests: devices, precisions, test systems and the
plain MLCG reference runs (see ``helpers.py``)."""

from copy import deepcopy

import pytest
import torch

pytest.importorskip("torch_sim")

import helpers


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="needs CUDA"
            ),
        ),
    ]
)
def device(request) -> str:
    return request.param


@pytest.fixture(params=[torch.float32, torch.float64], ids=["float32", "float64"])
def dtype(request) -> torch.dtype:
    return request.param


@pytest.fixture(scope="session")
def _prior_system():
    return helpers.prior_system()


@pytest.fixture(scope="session")
def _schnet_system():
    return helpers.schnet_system()


@pytest.fixture
def prior_system(_prior_system) -> helpers.System:
    """``(model, configurations)``: a prior-only model and five replicas
    with velocities, as float64 on the CPU. A copy, free to modify."""
    return deepcopy(_prior_system)


@pytest.fixture
def schnet_system(_schnet_system) -> helpers.System:
    """As ``prior_system``, with a small SchNet added to the priors."""
    return deepcopy(_schnet_system)


@pytest.fixture(params=["prior", "schnet"])
def system(request) -> helpers.System:
    """Each of the test systems in turn."""
    return request.getfixturevalue(f"{request.param}_system")


@pytest.fixture
def mlcg_langevin_steps(tmp_path):
    """:func:`helpers.mlcg_langevin_steps`, writing under ``tmp_path``."""

    def run(model, configurations, **kwargs):
        return helpers.mlcg_langevin_steps(
            model, configurations, filename=str(tmp_path / "steps"), **kwargs
        )

    return run


@pytest.fixture
def mlcg_langevin_simulate(tmp_path):
    """:func:`helpers.mlcg_langevin_simulate`, writing under ``tmp_path``."""

    def run(model, configurations, **kwargs):
        return helpers.mlcg_langevin_simulate(
            model, configurations, filename=str(tmp_path / "simulate"), **kwargs
        )

    return run
