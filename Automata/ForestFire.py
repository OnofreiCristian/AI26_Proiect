import numpy as np
from .Base import BaseAutomata


class ForestFire(BaseAutomata):
    EMPTY = 0
    TREE = 1
    FIRE = 2

    def __init__(
        self,
        width: int = 32,
        height: int = 32,
        grid: np.ndarray | None = None,
        p_grow: float = 0.05,
        p_lightning: float = 0.01,
        tree_density: float = 0.6,
        seed: int | None = None,
    ):
        self.p_grow = p_grow
        self.p_lightning = p_lightning
        self.tree_density = tree_density
        self.rng = np.random.default_rng(seed)

        if grid is not None:
            self.grid = np.array(grid, dtype=np.uint8, copy=True)
            self.height, self.width = self.grid.shape
        else:
            self.width = width
            self.height = height
            self.reset()

    def reset(self, grid: np.ndarray | None = None, **kwargs):
        """Resetează matricea la o configurație dată sau generează o pădure inițială aleatorie."""
        if grid is not None:
            self.grid = np.array(grid, dtype=np.uint8, copy=True)
            self.height, self.width = self.grid.shape
        else:
            rand_vals = self.rng.random((self.height, self.width))
            self.grid = np.where(rand_vals < self.tree_density, self.TREE, self.EMPTY).astype(np.uint8)
            self.grid[self.height // 2, self.width // 2] = self.FIRE

    def step(self):
        """Execută un pas stocastic pentru Forest Fire (vecinătate Moore - 8 vecini)."""
        is_fire = (self.grid == self.FIRE).astype(np.uint8)
        padded = np.pad(is_fire, pad_width=1, mode="constant", constant_values=0)

        fire_neighbors = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2]                  + padded[1:-1, 2:]
            + padded[2:, :-2]  + padded[2:, 1:-1] + padded[2:, 2:]
        )

        rand_grow = self.rng.random((self.height, self.width))
        rand_lightning = self.rng.random((self.height, self.width))

        new_grid = self.grid.copy()

        # 1. FIRE -> EMPTY
        new_grid[self.grid == self.FIRE] = self.EMPTY

        # 2. TREE -> FIRE (dacă are cel puțin un vecin FIRE sau ia foc spontan cu probabilitatea q)
        is_tree = self.grid == self.TREE
        catches_fire = is_tree & ((fire_neighbors >= 1) | (rand_lightning < self.p_lightning))
        new_grid[catches_fire] = self.FIRE

        # 3. EMPTY -> TREE (crește copac nou cu probabilitatea p)
        is_empty = self.grid == self.EMPTY
        grows_tree = is_empty & (rand_grow < self.p_grow)
        new_grid[grows_tree] = self.TREE

        self.grid = new_grid

    def get_grid(self) -> np.ndarray:
        """Returnează matricea 2D curentă."""
        return self.grid

    def save_state(self, filepath: str):
        """Salvează starea curentă și parametrii într-un fișier comprimat .npz."""
        np.savez_compressed(
            filepath,
            grid=self.grid,
            p_grow=np.array(self.p_grow, dtype=np.float32),
            p_lightning=np.array(self.p_lightning, dtype=np.float32),
        )

    def load_state(self, filepath: str):
        """Încarcă starea dintr-un fișier .npz."""
        path = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
        with np.load(path) as data:
            self.grid = data["grid"].astype(np.uint8)
            self.height, self.width = self.grid.shape
            if "p_grow" in data:
                self.p_grow = float(data["p_grow"])
            if "p_lightning" in data:
                self.p_lightning = float(data["p_lightning"])