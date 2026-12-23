# Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""Trajectories with MLCG's inference optimizations and specialized priors:
torch-sim with an ``MLCGModel`` against ``LangevinSimulation`` with the same
options (E6 and E8 of the plan)."""

import pytest
import torch
from torch_sim.recording import every, in_memory, per_atom

from mlcg_to_torchsim import MLCGModel, run_langevin

RUN = dict(dt=0.005, beta=1.25, friction=1.0, seed=7)
# what the comparison of the unoptimized trajectories allows (E3); in
# float64 the rounding of the unit conversion (E4)
TOLERANCE = {torch.float32: 1e-5, torch.float64: 1e-9}

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"
)


def positions_of_run(wrapper, configurations, n_steps):
    """The positions after every step, ``[n_steps, n_atoms, 3]``."""
    log = in_memory(
        every(1, per_atom(lambda state: state.positions, name="positions"))
    )
    run_langevin(
        wrapper, configurations, n_steps=n_steps, trajectory=log, **RUN
    )
    replicas = [
        torch.as_tensor(samples["positions"][1])[1:].cpu()
        for samples in log.results
    ]
    return torch.cat(replicas, dim=1)


@needs_cuda
@pytest.mark.filterwarnings("ignore:Synchronization debug mode")
@pytest.mark.parametrize(
    "optimize",
    [{"compile": False}, {"compile": False, "cuda_graph": False}, {}],
    ids=["graph", "flash", "all"],
)
@pytest.mark.parametrize(
    "name, dtype",
    [
        ("prior", torch.float32),
        ("prior", torch.float64),
        # mlcg's flash kernel of the SchNet filter fails in float64
        ("schnet", torch.float32),
    ],
    ids=["prior-float32", "prior-float64", "schnet-float32"],
)
def test_optimized_trajectory_is_mlcgs(
    request, mlcg_langevin_steps, name, dtype, optimize
):
    """E6: both engines run the same kernels, so they stay together as the
    unoptimized ones do."""
    # as mlcg's tests of torch.compile
    torch._functorch.config.donated_buffer = False
    model, configurations = request.getfixturevalue(f"{name}_system")
    expected = mlcg_langevin_steps(
        model,
        configurations,
        n_steps=20,
        device="cuda",
        dtype=dtype,
        optimize=optimize,
        **RUN,
    )["positions"]
    wrapper = MLCGModel.from_configurations(
        model, configurations, device="cuda", dtype=dtype, optimize=optimize
    )
    actual = positions_of_run(wrapper, configurations, 20)
    torch.testing.assert_close(
        actual, expected, rtol=0.0, atol=TOLERANCE[dtype]
    )


def test_specialized_priors_trajectory_is_mlcgs(
    system, device, mlcg_langevin_steps
):
    """E8: condensing the priors changes the trajectory of plain MLCG by
    rounding only."""
    model, configurations = system
    expected = mlcg_langevin_steps(
        model,
        configurations,
        n_steps=20,
        device=device,
        dtype=torch.float64,
        **RUN,
    )["positions"]
    wrapper = MLCGModel.from_configurations(
        model,
        configurations,
        specialize_priors=True,
        device=device,
        dtype=torch.float64,
    )
    actual = positions_of_run(wrapper, configurations, 20)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-5)
