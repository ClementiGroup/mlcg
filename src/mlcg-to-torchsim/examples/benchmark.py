# Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""Time per Langevin step of an MLCG model: torch_sim.integrate with an
MLCGModel against mlcg's own LangevinBenchmark, same model, replicas and
optimizations. The two run in turn, timed in chunks after a warm-up; the
median chunk is compared. A difference below the printed spread is noise.

Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""

import argparse
import json
import statistics
import tempfile
import time
from copy import deepcopy
from typing import List

import torch
import torch_sim as ts

from mlcg.mol_utils import _ASE_prior_model, _get_initial_data
from mlcg.nn import (
    CosineCutoff,
    GaussianBasis,
    GradientsOut,
    StandardSchNet,
    SumOut,
)
from mlcg.simulation.langevin import LangevinBenchmark
from mlcg_to_torchsim import (
    MLCGModel,
    atomic_data_to_state,
    integrate_arguments,
)

DT, BETA, FRICTION, SEED = 0.004, 1.0, 1.0, 0


def build_system(n_replicas: int):
    """A SchNet of the usual size on top of priors, for a 10 bead molecule."""
    built = _ASE_prior_model(sum_out=False)
    torch.manual_seed(SEED)
    schnet = GradientsOut(
        StandardSchNet(
            rbf_layer=GaussianBasis(cutoff=CosineCutoff(0, 5), num_rbf=64),
            cutoff=CosineCutoff(0, 5),
            output_hidden_layer_widths=[128, 64],
            hidden_channels=128,
            embedding_size=10,
            num_filters=128,
            num_interactions=2,
        ),
        targets=["forces"],
    )
    built["model"][schnet.name] = schnet
    replica = _get_initial_data()(built["molecule"], built["neighbor_lists"])[0]
    return SumOut(built["model"]), [
        deepcopy(replica) for _ in range(n_replicas)
    ]


class ChunkTimer:
    """A ``stop_when`` of ``torch_sim.integrate`` that never stops: it is
    called on the initial state and after every step, and reads the clock at
    the ends of the chunks, with the device synchronized."""

    def __init__(self, warmup: int, chunk: int, device: str):
        self.warmup, self.chunk, self.device = warmup, chunk, device
        self.step, self.times = 0, []

    def __call__(self, state) -> bool:
        past = self.step - self.warmup
        if past >= 0 and past % self.chunk == 0:
            if self.device == "cuda":
                torch.cuda.synchronize()
            self.times.append(time.perf_counter())
        self.step += 1
        return False

    def ms_per_step(self) -> List[float]:
        return [
            1e3 * (end - start) / self.chunk
            for start, end in zip(self.times, self.times[1:])
        ]


def time_torchsim(model, configurations, options, optimize) -> List[float]:
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=options.device, optimize=optimize
    )
    state = atomic_data_to_state(configurations, device=options.device)
    state.rng = SEED
    timer = ChunkTimer(options.warmup, options.chunk, options.device)
    ts.integrate(
        state,
        wrapper,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=options.warmup + options.chunks * options.chunk,
        stop_when=timer,
        **integrate_arguments(dt=DT, beta=BETA, friction=FRICTION),
    )
    return timer.ms_per_step()


def time_mlcg(model, configurations, options, optimize) -> List[float]:
    n_steps = options.warmup + options.chunks * options.chunk
    with tempfile.TemporaryDirectory() as directory:
        simulation = LangevinBenchmark(
            friction=FRICTION,
            dt=DT,
            n_timesteps=n_steps,
            save_interval=n_steps,
            timesteps_burnout=options.warmup,
            chunk_steps=options.chunk,
            random_seed=SEED,
            device=options.device,
            optimize=optimize,
            filename=f"{directory}/run",
        )
        simulation.attach_model_and_configurations(
            deepcopy(model), deepcopy(configurations), BETA
        )
        simulation.simulate()
    return simulation.results["chunk_ms_per_step"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default=default_device
    )
    parser.add_argument("--replicas", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=200)
    parser.add_argument(
        "--chunks", type=int, default=5, help="timed chunks of each run"
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="runs of each engine, in turn"
    )
    parser.add_argument(
        "--optimize",
        type=json.loads,
        default=None,
        help="""null, "auto" or a dict, as JSON: '{"compile": false}'""",
    )
    options = parser.parse_args()

    model, configurations = build_system(options.replicas)
    # in turn, so that what else runs on the machine slows both alike
    results = {"torch-sim": [], "MLCG": []}
    for _ in range(options.repeats):
        for name, run in (("torch-sim", time_torchsim), ("MLCG", time_mlcg)):
            results[name] += run(
                model, configurations, options, options.optimize
            )
    print(
        f"{options.replicas} replicas of 10 beads, {options.device}, "
        f"optimize={options.optimize}"
    )
    for name, chunks in results.items():
        median = statistics.median(chunks)
        print(
            f"{name:9s} {median:.3f} ms/step "
            f"({min(chunks):.3f}-{max(chunks):.3f}), "
            f"{1e3 / median:.0f} steps/s"
        )
    ratio = statistics.median(results["torch-sim"]) / statistics.median(
        results["MLCG"]
    )
    print(f"torch-sim / MLCG: {ratio:.3f}")


if __name__ == "__main__":
    main()
