"""Check grouped datasets, reproducibility, and simulator agreement."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from Automata.ForestFire import ForestFire
from ML.generate_forest_fire_dataset_v2 import generate_dataset


class ForestFireDatasetTests(unittest.TestCase):
    """Exercise small datasets without writing generated data into the repo."""

    def setUp(self):
        """Create an isolated output directory for each test."""
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / "dataset.npz"

    def generate(self, **overrides):
        """Generate and load a small archive with pickle disabled."""
        parameters = {
            "num_samples": 20,
            "grid_size": 8,
            "steps": 6,
            "outcomes_per_initial": 4,
            "output_path": self.output,
        }
        parameters.update(overrides)
        with redirect_stdout(io.StringIO()):
            saved = generate_dataset(**parameters)
        self.assertEqual(saved, self.output)
        with np.load(saved, allow_pickle=False) as archive:
            return dict(archive)

    def test_group_shapes_labels_uniqueness_and_metadata(self):
        """Keep every initial grid unique across all three partitions."""
        data = self.generate()
        all_inputs = set()
        for split, count in (("train", 16), ("val", 2), ("test", 2)):
            inputs = data[f"X_{split}"]
            targets = data[f"Y_{split}"]
            seeds = data[f"simulation_seeds_{split}"]
            self.assertEqual(inputs.shape, (count, 1, 8, 8))
            self.assertEqual(targets.shape, (count, 4, 8, 8))
            self.assertEqual(seeds.shape, (count, 4))
            for array in (inputs, targets):
                self.assertEqual(array.dtype, np.uint8)
                self.assertTrue(np.isin(array, [0, 1, 2]).all())
            for initial, group_seeds in zip(inputs, seeds):
                key = initial.tobytes()
                self.assertNotIn(key, all_inputs)
                all_inputs.add(key)
                self.assertEqual(len(set(group_seeds)), 4)
        self.assertEqual(len(all_inputs), 20)
        metadata = json.loads(data["metadata"].item())
        for key, expected in {
            "format_version": 2,
            "grid_size": 8,
            "steps": 6,
            "p_grow": 0.04,
            "p_lightning": 0.005,
            "generation_seed": 42,
            "outcomes_per_initial": 4,
            "num_samples": 20,
            "split_sizes": {"train": 16, "val": 2, "test": 2},
        }.items():
            self.assertEqual(metadata[key], expected)

    def test_reproducibility_and_input_independence_from_k(self):
        """Fixed seeds reproduce arrays; changing K preserves partitions."""
        first = self.generate()
        second = self.generate()
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        single = self.generate(outcomes_per_initial=1)
        different = self.generate(seed=43)
        for split in ("train", "val", "test"):
            np.testing.assert_array_equal(first[f"X_{split}"], single[f"X_{split}"])
            self.assertEqual(single[f"Y_{split}"].shape[1], 1)
        self.assertFalse(np.array_equal(first["X_train"], different["X_train"]))

    def test_saved_seeds_reproduce_simulator_outputs(self):
        """Replay every small-dataset outcome using saved rule parameters."""
        data = self.generate(p_grow=0.2, p_lightning=0.1, steps=3)
        metadata = json.loads(data["metadata"].item())
        for split in ("train", "val", "test"):
            for initial, targets, seeds in zip(
                data[f"X_{split}"],
                data[f"Y_{split}"],
                data[f"simulation_seeds_{split}"],
            ):
                original = initial.copy()
                for target, seed in zip(targets, seeds):
                    automaton = ForestFire(
                        grid=initial[0],
                        seed=int(seed),
                        p_grow=metadata["p_grow"],
                        p_lightning=metadata["p_lightning"],
                    )
                    for _ in range(metadata["steps"]):
                        automaton.step()
                    np.testing.assert_array_equal(target, automaton.get_grid())
                np.testing.assert_array_equal(initial, original)

    def test_identical_outcomes_are_retained(self):
        """Deterministic settings and a zero horizon retain all K targets."""
        for steps in (0, 3):
            data = self.generate(steps=steps, p_grow=0, p_lightning=0)
            for split in ("train", "val", "test"):
                targets = data[f"Y_{split}"]
                expected = np.repeat(targets[:, :1], 4, axis=1)
                np.testing.assert_array_equal(targets, expected)
                if steps == 0:
                    np.testing.assert_array_equal(
                        targets, np.repeat(data[f"X_{split}"], 4, axis=1)
                    )

    def test_invalid_settings_do_not_create_output(self):
        """Reject invalid counts, horizons, probabilities, and paths."""
        for settings in (
            {"num_samples": 9},
            {"grid_size": 1},
            {"steps": -1},
            {"seed": -1},
            {"outcomes_per_initial": 0},
            {"steps": 1.5},
            {"p_grow": -0.1},
            {"p_lightning": 1.1},
            {"p_grow": float("nan")},
            {"output_path": self.output.with_suffix(".txt")},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.generate(**settings)
            self.assertFalse(self.output.exists())

    def test_impossible_uniqueness_request_fails(self):
        """Exhaust retries instead of looping forever on a tiny grid."""
        with self.assertRaisesRegex(RuntimeError, "unique initial grids"):
            self.generate(num_samples=100, grid_size=2)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
