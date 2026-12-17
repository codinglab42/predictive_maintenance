from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.artifact_management import (
    activate_artifact,
    get_active_artifact,
    run_batch_inference,
)
from src.tabular_training import split_tabular_indices, train_tabular_gradient_boosting
from src.regression_training import (
    regression_metrics,
    split_regression_indices,
    train_regression_model,
)


class FakeGradientBoostingClassifier:
    def __init__(self, *args, **kwargs) -> None:
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.fitted = True
        self.X = X
        self.y = y

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "fitted") or not self.fitted:
            self.fitted = True
        return np.asarray([1.0 if float(row[0]) >= 0.5 else 0.0 for row in X])

    def save(self, path: str) -> None:
        Path(path).write_bytes(b"fake gradient boosting model")

    def load(self, path: str) -> None:
        if not Path(path).is_file():
            raise RuntimeError("model missing")
        self.fitted = True


class FakeCore:
    GradientBoostingClassifier = FakeGradientBoostingClassifier


class TabularReleaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.workspace = Path(self.temporary_directory.name) / "workspace"
        self.profile = {
            "profile_version": "0.2.0",
            "task": "classification",
            "feature_columns": ["temperature", "vibration"],
            "target_column": "failure",
            "class_mapping": {"0": 0.0, "1": 1.0},
            "group_column": "asset",
            "time_column": None,
            "excluded_columns": [],
            "missing_values": "reject",
            "label_nature": "synthetic",
            "split": {
                "strategy": "stratified_random",
                "seed": 42,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        }
        self.rows = [
            {
                "temperature": float(index),
                "vibration": float(index % 3),
                "asset": f"A-{index % 4}",
                "failure": float(index % 2),
            }
            for index in range(12)
        ]
        self.contract = {
            "contract_version": "0.2.0",
            "dataset_type": "tabular_training",
            "profile": self.profile,
            "rows": self.rows,
            "row_count": len(self.rows),
        }

    def test_stratified_split_is_reproducible_and_covers_all_rows_once(self) -> None:
        first = split_tabular_indices(self.rows, self.profile)
        second = split_tabular_indices(self.rows, self.profile)

        self.assertEqual(first, second)
        partitions = first[0] + first[1] + first[2]
        self.assertEqual(sorted(partitions), list(range(len(self.rows))))

    def test_training_persists_experiment_and_verified_artifact(self) -> None:
        with patch("src.tabular_training.load_ml_core", return_value=FakeCore()):
            result = train_tabular_gradient_boosting(
                self.contract,
                self.workspace,
                "synthetic-classification",
            )

        self.assertTrue((result.run_path / "config.json").is_file())
        self.assertTrue((result.run_path / "metrics.json").is_file())
        self.assertTrue((result.run_path / "predictions.csv").is_file())
        self.assertTrue((result.artifact_path / "model.bin").is_file())
        manifest = json.loads((result.artifact_path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["artifact_id"], result.artifact_id)
        self.assertEqual(manifest["feature_columns"], ["temperature", "vibration"])
        self.assertIn("test", manifest["metrics"])

    def test_activation_survives_reload_and_batch_inference_is_identified(self) -> None:
        with patch("src.tabular_training.load_ml_core", return_value=FakeCore()):
            trained = train_tabular_gradient_boosting(
                self.contract,
                self.workspace,
                "synthetic-classification",
            )

        reference = activate_artifact(
            self.workspace,
            trained.artifact_id,
            "synthetic-classification",
            "classification",
            "Verified synthetic test",
        )
        loaded = get_active_artifact(
            self.workspace,
            "synthetic-classification",
            "classification",
        )
        self.assertEqual(reference["artifact_id"], loaded.artifact_id)

        batch_csv = self.workspace / "batch.csv"
        batch_csv.write_text(
            "temperature,vibration\n"
            "0.25,1\n"
            "0.75,2\n",
            encoding="utf-8",
        )
        with patch("src.artifact_management.load_ml_core", return_value=FakeCore()):
            batch = run_batch_inference(
                self.workspace,
                "synthetic-classification",
                "classification",
                batch_csv,
            )

        self.assertEqual(batch.row_count, 2)
        self.assertTrue(batch.batch_path.is_file())
        lines = batch.batch_path.read_text(encoding="utf-8").splitlines()
        self.assertIn("synthetic-classification", lines[1])
        self.assertIn("GradientBoostingClassifier", lines[1])

    def test_synthetic_rul_artifact_activation_and_batch(self) -> None:
        profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "rul",
            "feature_columns": ["cycle", "temperature"],
            "target_column": "rul",
            "group_column": "asset",
            "time_column": "time",
            "excluded_columns": [],
            "missing_values": "reject",
            "label_nature": "synthetic",
            "horizon": {"unit": "cycles", "event": "failure"},
            "rul_derivation": "provided",
            "rul_tolerance": {"type": "absolute", "value": 0.0, "unit": "cycles"},
            "censored_policy": "exclude_with_count",
            "negative_rul_policy": "reject_file",
            "rul_cap": None,
            "split": {
                "strategy": "grouped_by_asset",
                "seed": 42,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        }
        rows = [
            {
                "asset": f"A{index // 3}",
                "time": index,
                "cycle": float(index),
                "temperature": float(index % 4),
                "rul": float(12 - index % 12),
            }
            for index in range(12)
        ]
        contract = {
            "contract_version": "0.3.0",
            "dataset_type": "tabular_training",
            "profile": profile,
            "rows": rows,
        }
        with patch("src.regression_training.load_ml_core", return_value=FakeCore()):
            trained = train_regression_model(
                contract,
                self.workspace,
                "synthetic-rul",
                "constant",
            )
        activate_artifact(
            self.workspace,
            trained.artifact_id,
            "synthetic-rul",
            "regression",
            "Synthetic RUL gate",
            "rul",
        )
        loaded = get_active_artifact(
            self.workspace,
            "synthetic-rul",
            "regression",
            "rul",
        )
        self.assertEqual(loaded.artifact_id, trained.artifact_id)

    def test_active_artifact_key_can_distinguish_target_type(self) -> None:
        with patch("src.tabular_training.load_ml_core", return_value=FakeCore()):
            trained = train_tabular_gradient_boosting(
                self.contract,
                self.workspace,
                "target-type-scenario",
            )

        reference = activate_artifact(
            self.workspace,
            trained.artifact_id,
            "target-type-scenario",
            "classification",
            "Binary classification target type test",
            "binary_classification",
        )

        loaded = get_active_artifact(
            self.workspace,
            "target-type-scenario",
            "classification",
            "binary_classification",
        )
        self.assertEqual(reference["artifact_id"], loaded.artifact_id)
        with self.assertRaisesRegex(ValueError, "no active artifact"):
            get_active_artifact(
                self.workspace,
                "target-type-scenario",
                "classification",
                "continuous_generic",
            )

    def test_incompatible_active_artifact_is_not_run(self) -> None:
        with patch("src.tabular_training.load_ml_core", return_value=FakeCore()):
            trained = train_tabular_gradient_boosting(
                self.contract,
                self.workspace,
                "scenario-a",
            )
        activate_artifact(
            self.workspace,
            trained.artifact_id,
            "scenario-a",
            "classification",
            "Initial activation",
        )
        with self.assertRaisesRegex(ValueError, "no active artifact"):
            get_active_artifact(self.workspace, "scenario-b", "classification")


    def test_regression_split_is_asset_disjoint_and_reproducible(self) -> None:
        profile = {
            "task": "regression",
            "target_type": "rul",
            "group_column": "asset",
            "time_column": "time",
            "split": {
                "strategy": "grouped_by_asset",
                "seed": 42,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        }
        rows = [
            {"asset": f"A{i}", "time": i * 10, "rul": float(100 - i)}
            for i in range(10)
        ]
        first = split_regression_indices(rows, profile)
        second = split_regression_indices(rows, profile)
        self.assertEqual(first, second)
        groups = [
            {rows[index]["asset"] for index in partition}
            for partition in first
        ]
        self.assertTrue(groups[0].isdisjoint(groups[1]))
        self.assertTrue(groups[0].isdisjoint(groups[2]))
        self.assertTrue(groups[1].isdisjoint(groups[2]))

    def test_rul_requires_grouped_asset_split(self) -> None:
        profile = {
            "task": "regression",
            "target_type": "rul",
            "group_column": "asset",
            "time_column": "time",
            "split": {
                "strategy": "random_iid",
                "seed": 42,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        }
        rows = [{"asset": f"A{i}", "time": i, "rul": float(i)} for i in range(6)]
        with self.assertRaisesRegex(ValueError, "grouped_by_asset"):
            split_regression_indices(rows, profile)

    def test_regression_metrics_and_constant_baseline(self) -> None:
        y_true = np.asarray([10.0, 20.0, 30.0])
        y_pred = np.asarray([12.0, 18.0, 30.0])
        metrics = regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["mae"], 4.0 / 3.0)
        self.assertAlmostEqual(metrics["bias_predicted_minus_observed"], -0.0)

    def test_synthetic_regression_training_persists_consumed_test_state(self) -> None:
        profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "rul",
            "feature_columns": ["cycle", "temperature"],
            "target_column": "rul",
            "group_column": "asset",
            "time_column": "time",
            "excluded_columns": [],
            "missing_values": "reject",
            "label_nature": "synthetic",
            "split": {
                "strategy": "grouped_by_asset",
                "seed": 42,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        }
        rows = [
            {
                "asset": f"A{index // 4}",
                "time": index,
                "cycle": float(index),
                "temperature": float(index % 5),
                "rul": float(max(0, 12 - (index % 4))),
            }
            for index in range(12)
        ]
        contract = {
            "contract_version": "0.3.0",
            "dataset_type": "tabular_training",
            "profile": profile,
            "rows": rows,
            "row_count": len(rows),
        }
        with patch("src.regression_training.load_ml_core", return_value=FakeCore()):
            result = train_regression_model(
                contract,
                self.workspace,
                "synthetic-rul",
                "constant",
            )
        self.assertEqual(result.manifest["test_set_status"], "consumed")
        self.assertEqual(result.manifest["target_type"], "rul")
        self.assertTrue((result.artifact_path / "manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
