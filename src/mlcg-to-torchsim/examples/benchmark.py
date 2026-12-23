"""Time per Langevin step of an MLCG model, with torch-sim and with MLCG, as
a function of the molecule size and the number of replicas.

The model is the trained SchNet of NTL9 in mlcg's tests, with its priors. The
molecules are a fragment of NTL9 (fewer than 39 beads) or copies of it side by
side (multiples of 39), with the repulsion between all pairs of beads.

Three loops take turns in chunks of steps, so that a change of the clocks or
the load of the machine falls on all of them:

  mlcg          the loop of LangevinSimulation.simulate
  ts_integrate  torch_sim.integrate, what run_langevin calls
  ts_step       torch-sim's step function in a plain loop

One call of torch_sim.integrate spans the measurement, so its start-up is not
part of the times. Nothing is saved to disk by either engine.

"""

import argparse
import gc
import json
import math
import os
import statistics
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch_sim as ts

from mlcg.data import AtomicData
from mlcg.data._keys import MASS_KEY, VELOCITY_KEY
from mlcg.neighbor_list.neighbor_list import make_neighbor_list
from mlcg.pl.utils import merge_priors_and_checkpoint
from mlcg.simulation.langevin import LangevinSimulation
from mlcg_to_torchsim import (
    MLCGModel,
    atomic_data_to_state,
    integrate_arguments,
)

DT, BETA, FRICTION, SEED = 0.004, 1.437770096538915, 1.0, 0
CHECKPOINTS = (
    Path(__file__).resolve().parents[3] / "tests/continuity/model_ckpts"
)
OPTIMIZE = {"none": None, "fast": {"compile": False}}


def load_model() -> torch.nn.Module:
    return merge_priors_and_checkpoint(
        str(CHECKPOINTS / "schnet_ntl9_5b.ckpt"),
        str(CHECKPOINTS / "prior_ntl9_5b.pt"),
    )


def build_molecule(n_beads: int) -> AtomicData:
    """A fragment of NTL9, or copies of it as one molecule."""
    protein = torch.load(
        CHECKPOINTS / "structures_ntl9_5b.pt", weights_only=False
    )[0]
    size = len(protein.pos)
    if n_beads > size and n_beads % size:
        raise ValueError(f"beads: at most {size}, or a multiple of it")
    kept = min(n_beads, size)
    copies = max(n_beads // size, 1)
    # side by side, 5 beyond the extent of the protein
    shift = protein.pos[:, 0].max() - protein.pos[:, 0].min() + 5.0
    positions = protein.pos[:kept].repeat(copies, 1)
    positions[:, 0] += shift * torch.arange(copies).repeat_interleave(kept)

    neighbor_lists = {}
    for name, neighbor_list in protein.neighbor_list.items():
        mapping = neighbor_list["index_mapping"]
        mapping = mapping[:, (mapping < kept).all(0)]
        mapping = torch.cat([mapping + kept * c for c in range(copies)], 1)
        if name == "non_bonded":
            pairs = torch.triu_indices(n_beads, n_beads, 1)
            between = pairs[0] // kept != pairs[1] // kept
            mapping = torch.cat([mapping, pairs[:, between]], 1)
        neighbor_lists[name] = make_neighbor_list(name, len(mapping), mapping)
    return AtomicData.from_points(
        pos=positions,
        atom_types=protein.atom_types[:kept].repeat(copies),
        masses=protein.masses[:kept].repeat(copies),
        neighborlist=neighbor_lists,
    )


def build_replicas(molecule: AtomicData, n_replicas: int):
    """Copies of the molecule with their own velocities at ``BETA``."""
    generator = torch.Generator().manual_seed(SEED)
    # float32, as the run: MLCG does not cast given velocities
    scale = (1.0 / (BETA * molecule[MASS_KEY])).sqrt()[:, None].float()
    replicas = []
    for _ in range(n_replicas):
        replica = deepcopy(molecule)
        replica[VELOCITY_KEY] = scale * torch.randn(
            molecule.pos.shape, generator=generator
        )
        replicas.append(replica)
    return replicas


def measure(model, configurations, optimize, device, options) -> dict:
    def synchronize():
        if device == "cuda":
            torch.cuda.synchronize()

    # MLCG, stepped as `simulate` does
    directory = tempfile.TemporaryDirectory()
    simulation = LangevinSimulation(
        friction=FRICTION,
        dt=DT,
        n_timesteps=1,
        save_interval=1,
        random_seed=SEED,
        device=device,
        optimize=deepcopy(optimize),
        filename=f"{directory.name}/run",
    )
    simulation.attach_model_and_configurations(
        deepcopy(model), deepcopy(configurations), BETA
    )
    simulation._set_up_simulation()
    data = deepcopy(simulation.initial_data).to(simulation.device)
    simulation.compile_model(data)
    _, forces = simulation.calculate_potential_and_forces(data)

    def mlcg(n_steps):
        nonlocal data, forces
        for _ in range(n_steps):
            data, _, forces = simulation.timestep(data, forces)
            data.out = {}

    # torch-sim's step function
    wrapper = MLCGModel.from_configurations(
        model, configurations, device=device, optimize=deepcopy(optimize)
    )
    start = atomic_data_to_state(configurations, device=device)
    start.rng = SEED
    kT = torch.tensor(1.0 / BETA, device=device)
    dt = torch.tensor(DT, device=device)
    gamma = torch.tensor(FRICTION, device=device)
    state = ts.nvt_langevin_init(start.clone(), wrapper, kT=kT)

    def ts_step(n_steps):
        nonlocal state
        for _ in range(n_steps):
            state = ts.nvt_langevin_step(
                state, wrapper, dt=dt, kT=kT, gamma=gamma
            )

    # warm up, then size the chunks
    for loop in (mlcg, ts_step):
        loop(options.warmup)
    synchronize()
    begin = time.perf_counter()
    mlcg(20)
    synchronize()
    chunk = max(
        10, math.ceil(options.chunk_s * 20 / (time.perf_counter() - begin))
    )

    times = {"mlcg": [], "ts_integrate": [], "ts_step": []}

    def timed(name, loop):
        synchronize()
        begin = time.perf_counter()
        loop(chunk)
        synchronize()
        times[name].append(1e3 * (time.perf_counter() - begin) / chunk)

    calls, chunk_start = 0, 0.0

    def take_turns(_) -> bool:
        """The ``stop_when`` of ``integrate``, called after every step: at
        the end of a chunk the other loops take their turn. Never stops."""
        nonlocal calls, chunk_start
        past = calls - options.warmup
        calls += 1
        if past >= 0 and past % chunk == 0:
            synchronize()
            now = time.perf_counter()
            if past > 0:
                times["ts_integrate"].append(1e3 * (now - chunk_start) / chunk)
            if past < options.rounds * chunk:
                timed("mlcg", mlcg)
                timed("ts_step", ts_step)
            synchronize()
            chunk_start = time.perf_counter()
        return False

    final = ts.integrate(
        start,
        wrapper,
        integrator=ts.Integrator.nvt_langevin,
        n_steps=options.warmup + options.rounds * chunk,
        stop_when=take_turns,
        **integrate_arguments(dt=DT, beta=BETA, friction=FRICTION),
    )
    directory.cleanup()
    velocities = data[VELOCITY_KEY]
    kinetic = (data[MASS_KEY][:, None] * velocities**2).mean().item()
    return {
        "chunk_steps": chunk,
        "ms_per_step": {k: statistics.median(v) for k, v in times.items()},
        "chunks": times,
        # both engines still simulate at the right temperature
        "beta_kT": {
            "mlcg": BETA * kinetic,
            "ts_integrate": BETA * final.calc_kT().mean().item(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], default=default_device
    )
    parser.add_argument(
        "--beads", type=int, nargs="+", default=[10, 39, 78, 156, 312]
    )
    parser.add_argument(
        "--replicas", type=int, nargs="+", default=[1, 10, 100, 1000]
    )
    parser.add_argument(
        "--optimize",
        choices=list(OPTIMIZE),
        nargs="+",
        default=list(OPTIMIZE),
        help="fast: flash kernels, and a CUDA graph on a GPU",
    )
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument(
        "--chunk-s", type=float, default=0.25, help="length of a chunk"
    )
    parser.add_argument("--warmup", type=int, default=50, help="steps")
    parser.add_argument("--output", help="JSON file for the results")
    options = parser.parse_args()

    model = load_model()
    results = []
    print("optimize beads replicas |  mlcg  integrate  step  ms/step | ratio")
    for optimize in options.optimize:
        for n_beads in options.beads:
            molecule = build_molecule(n_beads)
            for n_replicas in options.replicas:
                row = {
                    "optimize": optimize,
                    "beads": n_beads,
                    "replicas": n_replicas,
                }
                label = f"{optimize:8s} {n_beads:5d} {n_replicas:8d} |"
                try:
                    row |= measure(
                        model,
                        build_replicas(molecule, n_replicas),
                        OPTIMIZE[optimize],
                        options.device,
                        options,
                    )
                except torch.OutOfMemoryError:
                    row["error"] = "out of memory"
                    print(label, "out of memory", flush=True)
                else:
                    ms = row["ms_per_step"]
                    row["load"] = os.getloadavg()[0]
                    print(
                        label,
                        f"{ms['mlcg']:7.3f} {ms['ts_integrate']:7.3f} "
                        f"{ms['ts_step']:7.3f} | "
                        f"{ms['ts_integrate'] / ms['mlcg']:.3f}",
                        f"  beta*kT {row['beta_kT']['mlcg']:.2f} "
                        f"{row['beta_kT']['ts_integrate']:.2f}",
                        flush=True,
                    )
                results.append(row)
                gc.collect()
                if options.device == "cuda":
                    torch.cuda.empty_cache()
    if options.output:
        Path(options.output).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
