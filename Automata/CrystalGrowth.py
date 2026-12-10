import numpy as np
from .Base import BaseAutomata


class CrystalGrowth(BaseAutomata):
    def __init__(
        self,
        width: int = 32,
        height: int = 32,
        grid: np.ndarray | None = None,
        neighbor_target: int = 1,
    ):
        self.neighbor_target = neighbor_target
        if grid is not None:
            self.grid = np.array(grid, dtype=np.uint8, copy=True)
            self.height, self.width = self.grid.shape
        else:
            self.width = width
            self.height = height
            self.reset()

    def reset(self, grid: np.ndarray | None = None, **kwargs):
        """Resetează matricea la starea inițială (un cristal în centru) sau la un grid dat."""
        if grid is not None:
            self.grid = np.array(grid, dtype=np.uint8, copy=True)
            self.height, self.width = self.grid.shape
        else:
            self.grid = np.zeros((self.height, self.width), dtype=np.uint8)
            self.grid[self.height // 2, self.width // 2] = 1

    def step(self):
        """Execută un pas determinist (celulele goale cu exact neighbor_target vecini devin cristal)."""
        padded = np.pad(self.grid, pad_width=1, mode="constant", constant_values=0)
        neighbors = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2]                  + padded[1:-1, 2:]
            + padded[2:, :-2]  + padded[2:, 1:-1] + padded[2:, 2:]
        )
        new_crystal = (self.grid == 0) & (neighbors == self.neighbor_target)
        self.grid = np.where(new_crystal, 1, self.grid).astype(np.uint8)


    def get_grid(self) -> np.ndarray:
        """Returnează matricea 2D curentă."""
        return self.grid

    def save_state(self, filepath: str):
        """Salvează starea curentă într-un fișier comprimat .npz."""
        np.savez_compressed(
            filepath,
            grid=self.grid,
            neighbor_target=np.array(self.neighbor_target, dtype=np.int32),
        )

    def load_state(self, filepath: str):
        """Încarcă starea dintr-un fișier .npz."""
        path = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
        with np.load(path) as data:
            self.grid = data["grid"].astype(np.uint8)
            self.height, self.width = self.grid.shape
            if "neighbor_target" in data:
                self.neighbor_target = int(data["neighbor_target"])