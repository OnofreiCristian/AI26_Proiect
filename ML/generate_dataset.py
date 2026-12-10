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
    margin = grid_size // 4  # 8 pentru grid_size=32 -> zona centrala 16x16
    inner_size = grid_size - 2 * margin
    total_inner_cells = inner_size * inner_size

    X = np.zeros((num_samples, 1, grid_size, grid_size), dtype=np.uint8)
    Y = np.zeros((num_samples, 1, grid_size, grid_size), dtype=np.uint8)

    seen: set[bytes] = set()
    count = 0
    attempts = 0
    max_attempts = num_samples * 50

    while count < num_samples:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Nu s-au putut genera {num_samples} configuratii unice dupa {max_attempts} incercari."
            )

        init_grid = np.zeros((grid_size, grid_size), dtype=np.uint8)
        num_seeds = int(rng.integers(1, 6))

        # Extragem pozitii distincte in zona centrala
        flat_indices = rng.choice(total_inner_cells, size=num_seeds, replace=False)
        rows = margin + (flat_indices // inner_size)
        cols = margin + (flat_indices % inner_size)
        init_grid[rows, cols] = 1

        # Verificam unicitatea inainte de simulare
        grid_key = init_grid.tobytes()
        if grid_key in seen:
            continue

        seen.add(grid_key)
        X[count, 0] = init_grid
        Y[count, 0] = simulate_n_steps(init_grid, steps=steps)
        count += 1

    # Amestecam exemplele unice inainte de split ca train/val/test sa aiba aceeasi distributie
    perm = rng.permutation(num_samples)
    X = X[perm]
    Y = Y[perm]

    n_train = int(0.8 * num_samples)
    n_val = int(0.9 * num_samples)

    output_path = Path(__file__).resolve().parent / "crystal_growth_dataset.npz"
    np.savez_compressed(
        output_path,
        X_train=X[:n_train], Y_train=Y[:n_train],
        X_val=X[n_train:n_val], Y_val=Y[n_train:n_val],
        X_test=X[n_val:], Y_test=Y[n_val:],
    )
    print(f"Dataset 100% unic salvat în {output_path}! (încercări totale: {attempts})")


if __name__ == "__main__":
    generate_dataset(num_samples=10000, grid_size=32, steps=8)