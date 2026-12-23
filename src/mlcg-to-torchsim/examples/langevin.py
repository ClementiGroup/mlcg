# Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""Langevin dynamics of an MLCG model with torch-sim, written to one HDF5
file per replica.

Without --model and --configurations it runs a small prior-only model of
ethylamine that ships with mlcg.

Written by Claude Opus 5.6 (claude-opus-5-6), an AI model by Anthropic.
"""

import argparse
from pathlib import Path

import torch
from torch_sim import TorchSimTrajectory
from torch_sim.recording import every, frames, quantities, to_file

from mlcg.mol_utils import _ASE_prior_model, _get_initial_data
from mlcg_to_torchsim import MLCGModel, run_langevin


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", help="MLCG model saved with torch.save")
    parser.add_argument(
        "--configurations",
        help="list of AtomicData, one per replica, saved with torch.save",
    )
    parser.add_argument("--output", default="langevin", help="directory")
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--friction", type=float, default=1.0)
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--optimize",
        choices=["auto"],
        help="MLCG's inference optimizations (default: none)",
    )
    arguments = parser.parse_args()
    if (arguments.model is None) != (arguments.configurations is None):
        parser.error("--model and --configurations go together")
    return arguments


def main() -> None:
    arguments = parse_arguments()
    if arguments.model is None:
        built = _ASE_prior_model()
        model = built["model"]
        configurations = _get_initial_data()(
            built["molecule"], built["neighbor_lists"]
        )
    else:
        # whole Python objects: only load files you trust
        model = torch.load(arguments.model, weights_only=False)
        configurations = torch.load(
            arguments.configurations, weights_only=False
        )

    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    files = [output / f"replica_{i}.h5" for i in range(len(configurations))]
    trajectory = to_file(
        files,
        frames(every=arguments.save_interval),
        every(arguments.save_interval, quantities.potential_energy),
    )

    wrapper = MLCGModel.from_configurations(
        model,
        configurations,
        device=arguments.device,
        optimize=arguments.optimize,
    )
    state = run_langevin(
        wrapper,
        configurations,
        dt=arguments.dt,
        beta=arguments.beta,
        friction=arguments.friction,
        n_steps=arguments.n_steps,
        seed=arguments.seed,
        trajectory=trajectory,
    )

    # calc_kT and not a temperature in kelvin: the units are the model's
    print("kT of each replica after the last step:", state.calc_kT().tolist())
    with TorchSimTrajectory(files[0], mode="r") as saved:
        positions = saved.get_array("positions")
    print(f"{files[0]}: positions of shape {positions.shape}")


if __name__ == "__main__":
    main()
