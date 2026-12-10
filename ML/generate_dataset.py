import sys
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from Automata.CrystalGrowth import CrystalGrowth


def simulate_n_steps(initial_grid: np.ndarray, steps: int = 8) -> np.ndarray:
    automaton = CrystalGrowth(grid=initial_grid)
    for _ in range(steps):
        automaton.step()
    return automaton.get_grid()


def generate_dataset(num_samples: int = 10000, grid_size: int = 32, steps: int = 8, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = np.zeros((num_samples, 1, grid_size, grid_size), dtype=np.uint8)
    Y = np.zeros((num_samples, 1, grid_size, grid_size), dtype=np.uint8)

    for i in range(num_samples):
        init_grid = np.zeros((grid_size, grid_size), dtype=np.uint8)
        num_seeds = rng.integers(1, 6)
        coords = rng.integers(8, grid_size - 8, size=(num_seeds, 2))
        init_grid[coords[:, 0], coords[:, 1]] = 1

        final_grid = simulate_n_steps(init_grid, steps=steps)
        X[i, 0] = init_grid
        Y[i, 0] = final_grid

    n_train = int(0.8 * num_samples)
    n_val = int(0.9 * num_samples)

    output_path = Path(__file__).resolve().parent / "crystal_growth_dataset.npz"
    np.savez_compressed(
        output_path,
        X_train=X[:n_train], Y_train=Y[:n_train],
        X_val=X[n_train:n_val], Y_val=Y[n_train:n_val],
        X_test=X[n_val:], Y_test=Y[n_val:],
    )
    print(f"Dataset salvat în {output_path}! X_train: {X[:n_train].shape}, Y_train: {Y[:n_train].shape}")


if __name__ == "__main__":
    generate_dataset(num_samples=10000, grid_size=32, steps=8)