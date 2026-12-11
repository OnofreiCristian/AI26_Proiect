"""Verify notebook losses and compatibility without running full training.

Run from the repository root with ``python -m unittest ML.test_train_kaggle``.
Requires NumPy, PyTorch, Matplotlib and nbformat. Tests execute the actual
notebook definitions, so the uploaded artifact is the implementation under test.
"""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import nbformat
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NOTEBOOK_PATH = Path(__file__).with_name("train_kaggle.ipynb")
NOTEBOOK = nbformat.read(NOTEBOOK_PATH, as_version=4)
API = {}
for cell in NOTEBOOK.cells:
    if cell.cell_type == "code" and set(cell.metadata.tags) & {"config", "definitions"}:
        # Execute only the trusted, local notebook under test.
        exec(compile(cell.source, str(NOTEBOOK_PATH), "exec"), API)  # noqa: S102


class NotebookTests(unittest.TestCase):
    """Cover mathematical reductions, binary parity and executable workflows."""

    @classmethod
    def setUpClass(cls):
        """Keep small CPU tests predictable and use the actual supplied files."""
        torch.set_num_threads(2)
        cls.datasets = {}
        cls.metadata = {}
        for task, spec in API["SPECS"].items():
            path = NOTEBOOK_PATH.with_name(spec["filename"])
            cls.datasets[task], cls.metadata[task] = API["load_dataset"](
                path, task, limit=8
            )

    def setUp(self):
        """Reset randomness before each check."""
        API["seed_everything"](42)

    def test_notebook_schema_and_cell_syntax(self):
        """Ensure the deliverable is an importable notebook with valid Python."""
        nbformat.validate(NOTEBOOK)
        for cell in NOTEBOOK.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(NOTEBOOK_PATH), "exec")
                self.assertEqual(cell.outputs, [])

    def test_k_one_matches_cross_entropy_and_gradient(self):
        """With one target, both reductions must equal ordinary CE."""
        labels = torch.randint(0, 3, (2, 1, 4, 4))
        logits = torch.randn(2, 3, 4, 4, requires_grad=True)
        expected = F.cross_entropy(logits, labels[:, 0])
        expected_gradient = torch.autograd.grad(expected, logits)[0]
        for reduction in ("min", "mean"):
            actual = API["GroupedCrossEntropy"](reduction)(logits, labels)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, logits)[0], expected_gradient
            )

    def test_group_order_duplicates_and_complete_grid_selection(self):
        """A per-cell mixture must not obtain zero loss from different targets."""
        logits = torch.tensor([[[[9.0, -9.0]], [[-9.0, 9.0]], [[-9.0, -9.0]]]])
        logits.requires_grad_()
        targets = torch.tensor([[[[0, 0]], [[1, 1]]]])
        candidates = torch.stack(
            [F.cross_entropy(logits, targets[:, k]) for k in range(2)]
        )
        for reduction in ("min", "mean"):
            loss_fn = API["GroupedCrossEntropy"](reduction)
            actual = loss_fn(logits, targets)
            expected = candidates.min() if reduction == "min" else candidates.mean()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual, loss_fn(logits, targets.flip(1)))
        minimum = API["GroupedCrossEntropy"]("min")
        self.assertGreater(minimum(logits, targets).item(), 8)
        torch.testing.assert_close(
            minimum(logits, targets), minimum(logits, targets.repeat(1, 2, 1, 1))
        )

    def test_mean_and_min_reduce_per_input_before_batch(self):
        """Match an explicit CE loop with a different winning target per input."""
        logits = torch.randn(3, 3, 4, 5, requires_grad=True)
        targets = torch.randint(0, 3, (3, 7, 4, 5))
        candidates = torch.stack(
            [
                F.cross_entropy(logits, targets[:, k], reduction="none").mean((1, 2))
                for k in range(7)
            ],
            dim=1,
        )
        for reduction in ("min", "mean"):
            actual = API["GroupedCrossEntropy"](reduction)(logits, targets)
            expected = (
                candidates.min(1).values.mean()
                if reduction == "min"
                else candidates.mean()
            )
            torch.testing.assert_close(actual, expected)
        minimum = API["GroupedCrossEntropy"]("min")(logits, targets)
        minimum.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_crystal_branch_matches_original_network_and_loss(self):
        """Copy the original architecture's weights and verify numerical parity."""
        old = json.loads(
            NOTEBOOK_PATH.with_name("pentru-ia-deliverable-3(1).ipynb").read_text()
        )
        original = {"torch": torch, "nn": nn}
        exec("".join(old["cells"][2]["source"]), original)  # noqa: S102
        legacy = original["CrystalNet"](hidden=8)
        model = API["AutomataNet"](hidden=8)
        model.inputs["crystal_growth"].load_state_dict(legacy.net[0].state_dict())
        for old_index, new_index in ((2, 0), (4, 2), (6, 4)):
            model.backbone[new_index].load_state_dict(
                legacy.net[old_index].state_dict()
            )
        model.outputs["crystal_growth"].load_state_dict(legacy.net[8].state_dict())
        dataset = self.datasets["crystal_growth"]["train"]
        inputs = torch.from_numpy(dataset.inputs[:3])
        targets = torch.from_numpy(dataset.targets[:3]).float()
        expected = legacy(inputs.float())
        actual = model(inputs, "crystal_growth")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            API["BCEDiceLoss"]()(actual, targets),
            original["BCEDiceLoss"]()(expected, targets),
        )
        torch.testing.assert_close(
            API["predict_labels"](actual, "crystal_growth"),
            (expected[:, 0].sigmoid() > 0.5).long(),
        )

    def test_weighted_group_loss_matches_explicit_grid_losses(self):
        """Normalize each candidate separately before selecting a whole grid."""
        logits = torch.randn(3, 3, 4, 5, requires_grad=True)
        targets = torch.randint(0, 3, (3, 10, 4, 5))
        weights = torch.tensor([1.0, 1.4, 2.4])
        candidates = torch.stack([
            torch.stack([
                F.cross_entropy(logits[b:b + 1], targets[b:b + 1, k], weight=weights)
                for k in range(10)
            ])
            for b in range(3)
        ])
        for reduction in ("min", "mean"):
            expected = candidates.min(1).values.mean() if reduction == "min" else candidates.mean()
            actual = API["GroupedCrossEntropy"](reduction, weights)(logits, targets)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual, logits, retain_graph=True)[0],
                torch.autograd.grad(expected, logits, retain_graph=True)[0],
            )

    def test_all_symmetries_preserve_group_alignment(self):
        """Transform all ten targets together without changing source tensors."""
        inputs = torch.arange(16).reshape(1, 4, 4)
        targets = inputs.repeat(10, 1, 1) + torch.arange(10)[:, None, None] * 16
        original = targets.clone()
        results = set()
        for rotation in range(4):
            for reflect in (False, True):
                x, y = API["transform_group"](inputs, targets, rotation, reflect)
                torch.testing.assert_close(y - torch.arange(10)[:, None, None] * 16, x.repeat(10, 1, 1))
                self.assertEqual(y.shape, (10, 4, 4))
                results.add(tuple(x.flatten().tolist()))
        self.assertEqual(len(results), 8)
        torch.testing.assert_close(targets, original)

    def test_checkpoint_selection_respects_crystal_gate_and_fire_classes(self):
        """A high Forest score cannot override the Crystal validation floor."""
        def rank(crystal, forest, similarity=0.77):
            return API["checkpoint_rank"]({
                "crystal_growth": {"closest_similarity": crystal, "macro_iou": 0.95},
                "forest_fire": {"closest_similarity": similarity, "macro_iou": forest},
            }, 0.985)

        self.assertGreater(rank(0.986, 0.50), rank(0.980, 0.90))
        self.assertGreater(rank(0.986, 0.55, 0.76), rank(0.990, 0.50, 0.80))
        self.assertGreater(rank(0.980, 0.40), rank(0.970, 0.80))

    def test_short_epochs_continue_loader_without_discarding_batches(self):
        """Carry a shuffled iterator between epochs and respect the step cap."""
        loaders = API["make_loaders"](self.datasets, 2, 42)
        iterators = {task: iter(parts["train"]) for task, parts in loaders.items()}
        initial_iterators = dict(iterators)
        model = API["AutomataNet"](hidden=8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        criteria = {
            "crystal_growth": API["BCEDiceLoss"](),
            "forest_fire": API["GroupedCrossEntropy"](),
        }
        for _ in range(2):
            API["train_epoch"](
                model, loaders, criteria, optimizer, "cpu",
                max_steps=1, augment_forest=True, iterators=iterators,
            )
        for task in iterators:
            self.assertIs(iterators[task], initial_iterators[task])
            self.assertEqual(iterators[task]._num_yielded, 2)

    def test_full_forest_counts_and_train_only_class_weights(self):
        """Read groups and outcomes correctly even when smoke tests slice data."""
        metadata = self.metadata["forest_fire"]
        self.assertEqual(metadata["num_initial_grids"], 1000)
        self.assertEqual(metadata["num_recorded_outcomes"], 10000)
        self.assertEqual(metadata["full_split_sizes"], {"train": 800, "val": 100, "test": 100})
        dataset = self.datasets["forest_fire"]["train"]
        counts = np.bincount(dataset.targets.ravel(), minlength=3)
        actual = API["forest_class_weights"](dataset)
        np.testing.assert_allclose(actual.numpy(), np.sqrt(counts[0] / counts), rtol=1e-6)

    def test_joint_update_reaches_both_branches_and_backbone(self):
        """Check real-data updates, shapes, categorical encoding and gradients."""
        model = API["AutomataNet"](hidden=8)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        loaders = API["make_loaders"](self.datasets, 4, 42)
        criteria = {
            "crystal_growth": API["BCEDiceLoss"](),
            "forest_fire": API["GroupedCrossEntropy"](),
        }
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        API["train_epoch"](model, loaders, criteria, optimizer, "cpu")
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertFalse(torch.equal(parameter, before[name]), name)
        fire = torch.from_numpy(self.datasets["forest_fire"]["train"].inputs[:2])
        encoded = API["encode_inputs"](fire, "forest_fire")
        torch.testing.assert_close(encoded.sum(1), torch.ones(2, 32, 32))
        torch.testing.assert_close(encoded.argmax(1), fire[:, 0].long())

    def test_closest_reference_ties_and_per_class_metrics(self):
        """Use a complete grid and deterministic first-reference tie breaking."""
        predictions = torch.tensor([[[0, 1]]])
        targets = torch.tensor([[[[0, 0]], [[1, 1]]]])
        distance, reference = API["closest_outcome"](predictions, targets)
        torch.testing.assert_close(distance, torch.tensor([0.5]))
        torch.testing.assert_close(reference, targets[:, 0])
        scores = API["class_scores"](
            torch.tensor([[2, 1, 0], [1, 2, 0], [0, 0, 0]]), ("A", "B", "C")
        )
        self.assertEqual(scores["A"]["iou"], 0.5)
        self.assertAlmostEqual(scores["A"]["f1"], 2 / 3)
        self.assertIsNone(scores["C"]["f1"])

    def test_reject_invalid_labels_and_split_leakage(self):
        """Reject scaled fire labels and reuse of a training input in validation."""
        inputs = np.zeros((2, 1, 4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            API["validate_arrays"](inputs, inputs + 2, "crystal_growth")
        with self.assertRaises(ValueError):
            API["validate_arrays"](inputs + 0.5, inputs, "forest_fire")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leak.npz"
            arrays = {
                f"{kind}_{split}": inputs[:1]
                for kind in ("X", "Y")
                for split in ("train", "val", "test")
            }
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "Repeated initial"):
                API["load_dataset"](path, "crystal_growth")

    def test_run_all_cells_joint_baseline_and_single_task_modes(self):
        """Execute notebook cells on real subsets, including plots and reloads."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cases = (
            (("crystal_growth", "forest_fire"), "min"),
            (("crystal_growth", "forest_fire"), "mean"),
            (("crystal_growth",), "min"),
            (("forest_fire",), "min"),
        )
        for tasks, reduction in cases:
            with (
                self.subTest(tasks=tasks, reduction=reduction),
                tempfile.TemporaryDirectory() as directory,
            ):
                scope = {}
                for cell in NOTEBOOK.cells:
                    if cell.cell_type != "code":
                        continue
                    with redirect_stdout(io.StringIO()):
                        exec(compile(cell.source, str(NOTEBOOK_PATH), "exec"), scope)  # noqa: S102
                    if "config" in cell.metadata.tags:
                        scope.update(
                            {
                                "TASKS": tasks,
                                "FOREST_REDUCTION": reduction,
                                "EPOCHS": 2,
                                "PATIENCE": 1,
                                "BATCH_SIZE": 4,
                                "HIDDEN": 8,
                                "USE_CPU": True,
                                "LIMIT_PER_SPLIT": 8,
                                "OUTPUT_ROOT": Path(directory),
                                "DATA_PATHS": {
                                    task: str(NOTEBOOK_PATH.with_name(spec["filename"]))
                                    for task, spec in API["SPECS"].items()
                                },
                            }
                        )
                for task in tasks:
                    for split in ("train", "val", "test"):
                        final = scope["final_metrics"][split][task]
                        self.assertEqual(final["num_inputs"], 8)
                        dataset = scope["datasets"][task][split]
                        first_prediction = scope["predict_grid"](
                            scope["restored_model"], scope["saved_info"],
                            dataset.inputs[0, 0], task,
                        )
                        np.testing.assert_array_equal(
                            first_prediction,
                            scope["final_predictions"][split][task][0, 0],
                        )
                    metrics = scope["test_metrics"][task]
                    self.assertTrue(0 <= metrics["closest_similarity"] <= 1)
                    prediction = scope["predict_grid"](
                        scope["restored_model"],
                        scope["saved_info"],
                        scope["datasets"][task]["test"].inputs[0, 0],
                        task,
                    )
                    np.testing.assert_array_equal(
                        prediction, scope["test_predictions"][task][0, 0]
                    )
                with zipfile.ZipFile(scope["archive_path"]) as archive:
                    self.assertIn("final_metrics.json", archive.namelist())
                    self.assertIn("training_history.png", archive.namelist())
                    for task in tasks:
                        self.assertIn(f"{task}_split_metrics.png", archive.namelist())
                        for split in ("train", "val", "test"):
                            self.assertIn(f"{task}_{split}_examples.png", archive.namelist())
                # Final evaluation can be repeated independently of training.
                before = json.dumps(scope["final_metrics"], sort_keys=True)
                for cell in NOTEBOOK.cells:
                    if "evaluation" in cell.metadata.tags:
                        with redirect_stdout(io.StringIO()):
                            exec(compile(cell.source, str(NOTEBOOK_PATH), "exec"), scope)
                self.assertEqual(before, json.dumps(scope["final_metrics"], sort_keys=True))
                inactive = set(API["SPECS"]) - set(tasks)
                for task in inactive:
                    with self.assertRaisesRegex(ValueError, "not trained"):
                        scope["predict_grid"](
                            scope["restored_model"],
                            scope["saved_info"],
                            np.zeros((32, 32)),
                            task,
                        )
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
