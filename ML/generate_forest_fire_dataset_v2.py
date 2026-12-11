"""Generate grouped Forest Fire outcomes for direct final-grid prediction.

Run with ``python ML/generate_forest_fire_dataset_v2.py --help`` for options.
Each partition stores uint8 X arrays [N, 1, H, W], uint8 Y arrays [N, K, H, W],
and simulation_seeds arrays [N, K]. Labels are 0=EMPTY, 1=TREE, 2=FIRE.
The scalar ``metadata`` array contains JSON and requires no pickle to load.
"""

import argparse
import json
import sys
from numbers import Integral
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from Automata.ForestFire import ForestFire

DEFAULT_OUTPUT = Path(__file__).with_name("forest_fire_dataset_v2.npz")


def simulate_n_steps(
    initial_grid: np.ndarray,
    steps: int = 6,
    p_grow: float = 0.04,
    p_lightning: float = 0.005,
    sim_seed: int | None = None,
) -> np.ndarray:
    """Simulate a fresh copy of the input for a fixed number of steps."""
    automaton = ForestFire(
        grid=initial_grid.copy(),
        p_grow=p_grow,
        p_lightning=p_lightning,
        seed=sim_seed,
    )
    for _ in range(steps):
        automaton.step()
    return automaton.get_grid()


def _validate_parameters(
    num_samples, grid_size, steps, seed, outcomes_per_initial, p_grow, p_lightning
) -> None:
    """Reject invalid settings before allocating arrays or simulating."""
    minimums = {
        "num_samples": (num_samples, 10),
        "grid_size": (grid_size, 2),
        "steps": (steps, 0),
        "seed": (seed, 0),
        "outcomes_per_initial": (outcomes_per_initial, 1),
    }
    for name, (value, minimum) in minimums.items():
        if not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    for name, value in (("p_grow", p_grow), ("p_lightning", p_lightning)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")


def _generate_initial_grids(
    num_samples: int, grid_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample unique grids with 45–75% tree density and 1–4 fire cells."""
    inputs = np.empty((num_samples, 1, grid_size, grid_size), dtype=np.uint8)
    seen: set[bytes] = set()
    max_attempts = num_samples * 20
    count = 0
    for _ in range(max_attempts):
        density = float(rng.uniform(0.45, 0.75))
        grid = np.where(
            rng.random((grid_size, grid_size)) < density,
            ForestFire.TREE,
            ForestFire.EMPTY,
        ).astype(np.uint8)
        fire_indices = rng.choice(
            grid_size * grid_size, size=int(rng.integers(1, 5)), replace=False
        )
        grid.flat[fire_indices] = ForestFire.FIRE
        key = grid.tobytes()
        if key in seen:
            continue
        seen.add(key)
        inputs[count, 0] = grid
        count += 1
        if count == num_samples:
            return inputs
    raise RuntimeError(
        f"Could not generate {num_samples} unique initial grids after "
        f"{max_attempts} attempts. Increase grid_size or reduce num_samples."
    )


def _generate_outcomes(
    inputs: np.ndarray,
    outcomes_per_initial: int,
    steps: int,
    p_grow: float,
    p_lightning: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample K outcomes per input, retaining duplicate final grids."""
    count, _, height, width = inputs.shape
    targets = np.empty((count, outcomes_per_initial, height, width), dtype=np.uint8)
    seeds = np.empty((count, outcomes_per_initial), dtype=np.int64)
    for index, initial in enumerate(inputs):
        seeds[index] = rng.choice(
            np.iinfo(np.int64).max, size=outcomes_per_initial, replace=False
        )
        for outcome, sim_seed in enumerate(seeds[index]):
            targets[index, outcome] = simulate_n_steps(
                initial[0], steps, p_grow, p_lightning, int(sim_seed)
            )
    return targets, seeds


def generate_dataset(
    num_samples: int = 1000,
    grid_size: int = 32,
    steps: int = 6,
    seed: int = 42,
    outcomes_per_initial: int = 10,
    p_grow: float = 0.04,
    p_lightning: float = 0.005,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> Path:
    """Save unique input groups split 80/10/10 before sampling outcomes.

    ``num_samples`` counts initial grids, so the simulator runs
    ``num_samples * outcomes_per_initial`` times. At least ten inputs and
    a grid size of two are required. Split boundaries use floor(0.8*N)
    and floor(0.9*N). Separate random streams keep inputs and partitions
    unchanged when K or the simulation parameters change.
    """
    _validate_parameters(
        num_samples,
        grid_size,
        steps,
        seed,
        outcomes_per_initial,
        p_grow,
        p_lightning,
    )
    output_path = Path(output_path)
    if output_path.suffix != ".npz":
        raise ValueError("output_path must end in .npz.")
    initial_rng, split_rng, simulation_rng = (
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
    )
    inputs = _generate_initial_grids(num_samples, grid_size, initial_rng)
    inputs = inputs[split_rng.permutation(num_samples)]
    partitions = dict(
        zip(
            ("train", "val", "test"),
            np.split(inputs, [num_samples * 8 // 10, num_samples * 9 // 10]),
        )
    )
    arrays = {}
    for name, partition in partitions.items():
        targets, seeds = _generate_outcomes(
            partition,
            outcomes_per_initial,
            steps,
            p_grow,
            p_lightning,
            simulation_rng,
        )
        arrays[f"X_{name}"] = partition
        arrays[f"Y_{name}"] = targets
        arrays[f"simulation_seeds_{name}"] = seeds
        print(f"{name}: {len(partition)} inputs, {outcomes_per_initial} outcomes each")

    metadata = {
        "format_version": 2,
        "automaton": "ForestFire",
        "grid_size": int(grid_size),
        "steps": int(steps),
        "p_grow": float(p_grow),
        "p_lightning": float(p_lightning),
        "generation_seed": int(seed),
        "outcomes_per_initial": int(outcomes_per_initial),
        "num_samples": int(num_samples),
        "split_sizes": {name: len(part) for name, part in partitions.items()},
        "cell_states": {"EMPTY": 0, "TREE": 1, "FIRE": 2},
        "tree_density_range": [0.45, 0.75],
        "initial_fire_count_range": [1, 4],
        "neighborhood": "Moore (8 neighbors)",
        "boundary": "constant empty padding",
        "numpy_version": np.__version__,
        "bit_generator": type(simulation_rng.bit_generator).__name__,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays, metadata=json.dumps(metadata))
    print(f"Saved grouped Forest Fire dataset to {output_path}")
    return output_path


def main() -> None:
    """Parse command-line options and generate the grouped dataset."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of unique initial grids (at least 10)",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=32,
        help="Square grid width and height (at least 2)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=6,
        help="Simulation horizon, not a stopping condition",
    )
    parser.add_argument("--seed", type=int, default=42, help="Dataset generation seed")
    parser.add_argument(
        "--outcomes-per-initial",
        type=int,
        default=10,
        help="Number of sampled outcomes per input",
    )
    parser.add_argument(
        "--p-grow", type=float, default=0.04, help="Probability of tree growth"
    )
    parser.add_argument(
        "--p-lightning",
        type=float,
        default=0.005,
        help="Probability of spontaneous ignition",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output .npz path",
    )
    args = parser.parse_args()
    try:
        generate_dataset(**vars(args))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
