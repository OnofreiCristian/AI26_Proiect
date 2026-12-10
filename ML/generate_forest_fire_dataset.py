import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from Automata.ForestFire import ForestFire


def simulate_n_steps(
    initial_grid: np.ndarray,
    steps: int = 6,
    p_grow: float = 0.04,
    p_lightning: float = 0.005,
    sim_seed: int | None = None,
) -> np.ndarray:
    automaton = ForestFire(
        grid=initial_grid,
        p_grow=p_grow,
        p_lightning=p_lightning,
        seed=sim_seed,
    )
    for _ in range(steps):
        automaton.step()
    return automaton.get_grid()


def generate_dataset(
    num_samples: int = 10000,
    grid_size: int = 32,
    steps: int = 6,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)

    X = np.zeros((num_samples, 1, grid_size, grid_size), dtype=np.uint8)
    Y = np.zeros((num_samples, 1, grid_size, grid_size), dtype=np.uint8)

    seen: set[bytes] = set()
    count = 0
    attempts = 0
    max_attempts = num_samples * 20

    while count < num_samples:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Nu s-au putut genera {num_samples} configurații unice după {max_attempts} încercări."
            )

        # Variem densitatea pădurii între 45% și 75% și plasăm 1-4 focare inițiale
        density = float(rng.uniform(0.45, 0.75))
        init_grid = np.where(
            rng.random((grid_size, grid_size)) < density,
            ForestFire.TREE,
            ForestFire.EMPTY,
        ).astype(np.uint8)

        num_fires = int(rng.integers(1, 5))
        fire_indices = rng.choice(grid_size * grid_size, size=num_fires, replace=False)
        init_grid[fire_indices // grid_size, fire_indices % grid_size] = ForestFire.FIRE

        # Garantăm unicitatea stării inițiale X
        grid_key = init_grid.tobytes()
        if grid_key in seen:
            continue

        seen.add(grid_key)
        X[count, 0] = init_grid
        Y[count, 0] = simulate_n_steps(
            init_grid,
            steps=steps,
            p_grow=0.04,
            p_lightning=0.005,
            sim_seed=int(rng.integers(0, 2**31 - 1)),
        )
        count += 1

    # Amestecăm aleatoriu înainte de split (80% train / 10% val / 10% test)
    perm = rng.permutation(num_samples)
    X = X[perm]
    Y = Y[perm]

    n_train = int(0.8 * num_samples)
    n_val = int(0.9 * num_samples)

    output_path = Path(__file__).resolve().parent / "forest_fire_dataset.npz"
    np.savez_compressed(
        output_path,
        X_train=X[:n_train], Y_train=Y[:n_train],
        X_val=X[n_train:n_val], Y_val=Y[n_train:n_val],
        X_test=X[n_val:], Y_test=Y[n_val:],
    )
    print(f"Dataset Forest Fire 100% unic salvat în {output_path}! (încercări: {attempts})")


if __name__ == "__main__":
    generate_dataset(num_samples=10000, grid_size=32, steps=6)