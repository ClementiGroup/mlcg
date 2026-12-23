# mlcg-to-torchsim

Run [MLCG](https://github.com/ClementiGroup/mlcg) models with the
[torch-sim](https://github.com/TorchSim/torch-sim) molecular dynamics engine.
Langevin trajectories are those of MLCG's own `LangevinSimulation`, up to
rounding, and MLCG's inference optimizations can be used.

## Installation

In an environment that has mlcg and torch-sim (0.7.0 or later), from the root
of the mlcg repository:

```bash
pip install --no-deps ./src/mlcg-to-torchsim
```

## Example

`model` is an MLCG model, and `configurations` a list of `AtomicData`, one per
replica, as for an MLCG simulation. They must have masses.

```python
from torch_sim.recording import every, frames, quantities, to_file
from mlcg_to_torchsim import MLCGModel, run_langevin

wrapper = MLCGModel.from_configurations(
    model, configurations, device="cuda", optimize="auto"
)
state = run_langevin(
    wrapper,
    configurations,
    dt=0.004,
    beta=1.6774,      # or a list, one value per replica
    friction=1.0,
    n_steps=100_000,
    seed=0,
    trajectory=to_file(
        [f"replica_{i}.h5" for i in range(len(configurations))],
        frames(every=100),
        every(100, quantities.potential_energy),
    ),
)
# continue the run
state = run_langevin(
    wrapper, state, dt=0.004, beta=1.6774, friction=1.0, n_steps=100_000
)
```

`run_nve` does the same at constant energy. A complete script is in
`examples/langevin.py`; it runs without arguments on a small test molecule.

`optimize` is that of the MLCG simulations: `None`, `"auto"`, or a dict with
the keys `flash`, `compile` and `cuda_graph`.
`from_configurations(..., specialize_priors=True)` condenses the priors, as
`specialize_priors` does there.

## Units

MLCG has no fixed units: `dt`, `beta`, `friction` and the masses only have to
be consistent with the energy and length of the model. `run_langevin` and
`run_nve` take these values as they are.

`torch_sim.integrate` instead takes kelvin and picoseconds, and converts them
from metal units. To call it yourself, for example with another integrator,
get its arguments from `integrate_arguments`:

```python
import torch_sim as ts
from mlcg_to_torchsim import atomic_data_to_state, integrate_arguments

state = atomic_data_to_state(configurations, device="cuda")
state.rng = 0
state = ts.integrate(
    state,
    wrapper,
    integrator=ts.Integrator.nvt_langevin,
    n_steps=1000,
    **integrate_arguments(dt=0.004, beta=1.6774, friction=1.0),
)
```

which are

```
timestep    = dt / MetalUnits.time
temperature = 1 / (beta * MetalUnits.temperature)
gamma       = friction * MetalUnits.time
```

What torch-sim reports in kelvin, such as `quantities.temperature`, is
converted in the same way and is not a physical temperature. `state.calc_kT()`
is in the units of the model, to compare with `1 / beta`.

## Same trajectory as MLCG

With the same seed and the same initial velocities, `run_langevin` gives the
trajectory of `LangevinSimulation(random_seed=seed)`. To know when to expect
that:

- **Initial velocities.** Put `velocities` in the configurations. Without
  them both engines sample at `beta`, but from different random streams.
- **Precision.** In float64 the two stay together to about 1e-14 over 50
  steps, in float32 to about 1e-5 over 20 steps. The dynamics are chaotic, so
  long trajectories separate, as two float32 runs of MLCG on a GPU do.
- **`beta` in float64.** MLCG rounds `beta` to float32 even in a float64 run,
  this package does not. Unless float32 holds the value exactly, the
  trajectories differ by a relative 1e-8 or so.
- **NVE.** torch-sim removes the centre-of-mass momentum of every replica at
  the start, also from given velocities.

## Limitations

- **Fixed topology.** An `MLCGModel` is built for one list of replicas: their
  atom types, neighbor lists and order. A state of another system raises
  `ValueError`, and torch-sim's autobatching is refused.
- **No periodic systems.** Configurations with a cell or `pbc` raise
  `NotImplementedError`.
- **No stress**, so no constant pressure dynamics.
- **No overdamped dynamics**, which torch-sim does not have.
- **One `beta` per replica in very long runs.** `torch_sim.integrate` stores
  the temperature of every step and replica: 8 GB in float64 for 1e7 steps of
  100 replicas. Split such a run into several calls.
- mlcg's flash kernels for SchNet do not compile in float64. Use float32, or
  `optimize={"flash": False}`.

## Tests and benchmark

From this directory, with pytest installed:

```bash
python -m pytest
python examples/benchmark.py --help
```

The benchmark compares the time per step with that of MLCG's own simulation.
