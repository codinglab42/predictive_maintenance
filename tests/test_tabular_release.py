from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from src.application_services import list_artifacts
from src.artifact_management import (
    activate_artifact,
    get_active_artifact,
    load_verified_artifact,
    rollback_artifact,
    run_batch_inference,
)
from src.csv_import import validate_regression_profile
from src.tabular_training import split_tabular_indices, train_tabular_gradient_boosting
from src.regression_training import (
    TestSetAlreadyConsumed,
    evaluate_regression_test_set,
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


class FakeDecisionTreeRegressor:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=np.float64)

    def save(self, path: str) -> None:
        header = struct.pack("<II", 0x4C4D4C42, 2)
        Path(path).write_bytes(header + b"fake decision tree regressor")

    def load(self, path: str) -> None:
        if not Path(path).is_file():
            raise RuntimeError("model missing")


class FakeGradientBoostingRegressor(FakeDecisionTreeRegressor):
    fit_inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        type(self).fit_inputs = (X.copy(), y.copy(), X_val.copy(), y_val.copy())


class FakeRegressionCore:
    DecisionTreeRegressor = FakeDecisionTreeRegressor
    RandomForestRegressor = FakeDecisionTreeRegressor
    GradientBoostingRegressor = FakeGradientBoostingRegressor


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
            "rul_horizon_bins": [
                {"lower": 0, "upper": 6, "unit": "cycles"},
                {"lower": 6, "upper": 10, "unit": "cycles"},
            ],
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
        manifest_path = trained.artifact_path / "manifest.json"
        original_manifest = manifest_path.read_text(encoding="utf-8")
        incomplete_manifest = json.loads(original_manifest)
        incomplete_manifest.pop("horizon_definition")
        manifest_path.write_text(
            json.dumps(incomplete_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "RUL artifact metadata is incomplete or invalid"):
            activate_artifact(
                self.workspace,
                trained.artifact_id,
                "synthetic-rul",
                "regression",
                "Incomplete RUL must not be activated",
                "rul",
            )
        manifest_path.write_text(original_manifest, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no active artifact"):
            get_active_artifact(
                self.workspace,
                "synthetic-rul",
                "regression",
                "rul",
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
        batch_csv = self.workspace / "rul-batch.csv"
        batch_csv.write_text(
            "cycle,temperature\n1,20\n2,21\n",
            encoding="utf-8",
        )
        batch = run_batch_inference(
            self.workspace,
            "synthetic-rul",
            "regression",
            batch_csv,
            "rul",
        )
        batch_rows = batch.batch_path.read_text(encoding="utf-8").splitlines()
        self.assertIn("target_type", batch_rows[0])
        self.assertIn("target_unit", batch_rows[0])
        self.assertIn("predicted_value", batch_rows[0])
        self.assertIn("rul", batch_rows[1])
        self.assertIn("cycles", batch_rows[1])

        model_path = trained.artifact_path / "model.bin"
        model_path.write_bytes(
            json.dumps(
                {
                    "model_type": "constant",
                    "format_version": 99,
                    "constant_baseline": 5.0,
                }
            ).encode("utf-8")
        )
        manifest_path = trained.artifact_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(
            ValueError,
            "constant model serialization format is incompatible",
        ):
            load_verified_artifact(self.workspace, trained.artifact_id)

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
        with self.assertRaisesRegex(ValueError, "artifact task is incompatible"):
            activate_artifact(
                self.workspace,
                trained.artifact_id,
                "scenario-a",
                "regression",
                "Incompatible replacement",
                "rul",
            )
        active = get_active_artifact(
            self.workspace,
            "scenario-a",
            "classification",
            "binary_classification",
        )
        self.assertEqual(active.artifact_id, trained.artifact_id)
        with self.assertRaisesRegex(ValueError, "no active artifact"):
            get_active_artifact(self.workspace, "scenario-b", "classification")

    def test_rollback_reactivates_prior_artifact_and_appends_history(self) -> None:
        with patch("src.tabular_training.load_ml_core", return_value=FakeCore()):
            first = train_tabular_gradient_boosting(
                self.contract,
                self.workspace,
                "rollback-scenario",
            )
            second = train_tabular_gradient_boosting(
                self.contract,
                self.workspace,
                "rollback-scenario",
            )
        activate_artifact(
            self.workspace,
            first.artifact_id,
            "rollback-scenario",
            "classification",
            "Initial version",
        )
        activate_artifact(
            self.workspace,
            second.artifact_id,
            "rollback-scenario",
            "classification",
            "Replacement version",
        )

        reference = rollback_artifact(
            self.workspace,
            "rollback-scenario",
            "classification",
            "binary_classification",
            "Regression test rollback",
        )

        self.assertEqual(reference["artifact_id"], first.artifact_id)
        history = [
            json.loads(line)
            for line in (self.workspace / "artifact-activation-history.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        self.assertEqual(len(history), 3)
        self.assertEqual(history[-1]["previous_artifact_id"], second.artifact_id)
        self.assertEqual(history[-1]["new_artifact_id"], first.artifact_id)
        self.assertEqual(history[-1]["target_type"], "binary_classification")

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

    def test_chronological_split_records_shared_groups_and_time_ranges(self) -> None:
        profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "continuous_generic",
            "feature_columns": ["signal"],
            "target_column": "target",
            "target_unit": "units",
            "group_column": "asset",
            "time_column": "time",
            "missing_values": "reject",
            "label_nature": "synthetic",
            "split": {
                "strategy": "chronological",
                "seed": 42,
                "train_fraction": 0.5,
                "validation_fraction": 0.25,
                "test_fraction": 0.25,
            },
        }
        rows = [
            {
                "asset": asset,
                "time": f"2026-01-{index + 1:02d}T00:00:00Z",
                "signal": float(index),
                "target": float(index),
            }
            for index, asset in enumerate(("A", "B", "A", "B", "C", "A"))
        ]
        contract = {
            "contract_version": "0.3.0",
            "dataset_type": "tabular_training",
            "profile": profile,
            "rows": rows,
            "row_count": len(rows),
        }

        result = train_regression_model(
            contract,
            self.workspace,
            "chronological-scenario",
        )

        assignment = result.manifest["split_assignment"]
        self.assertEqual(
            assignment["shared_groups"],
            {
                "train_validation": ["B"],
                "train_test": ["A"],
                "validation_test": [],
            },
        )
        self.assertEqual(
            assignment["partitions"]["train"]["time_range"],
            {
                "kind": "datetime",
                "start": "2026-01-01T00:00:00+00:00",
                "end": "2026-01-03T00:00:00+00:00",
            },
        )
        self.assertEqual(result.config["split_assignment"], assignment)
        self.assertEqual(result.metrics["split_assignment"], assignment)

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

    def test_grouped_split_rejects_too_few_assets_and_empty_partitions(self) -> None:
        profile = {
            "task": "regression",
            "target_type": "rul",
            "group_column": "asset",
            "split": {
                "strategy": "grouped_by_asset",
                "seed": 42,
                "train_fraction": 0.6,
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
            },
        }
        rows = [{"asset": asset, "rul": 10.0} for asset in ("A", "A", "B")]
        with self.assertRaisesRegex(ValueError, "at least 3 distinct groups"):
            split_regression_indices(rows, profile)

        profile["split"] = {
            "strategy": "grouped_by_asset",
            "seed": 42,
            "train_fraction": 0.998,
            "validation_fraction": 0.001,
            "test_fraction": 0.001,
        }
        rows = [{"asset": asset, "rul": 10.0} for asset in ("A", "B", "C")]
        with self.assertRaisesRegex(ValueError, "empty partition"):
            split_regression_indices(rows, profile)

    def test_regression_metrics_and_constant_baseline(self) -> None:
        y_true = np.asarray([10.0, 20.0, 30.0])
        y_pred = np.asarray([12.0, 18.0, 30.0])
        metrics = regression_metrics(y_true, y_pred)
        self.assertAlmostEqual(metrics["mae"], 4.0 / 3.0)
        self.assertAlmostEqual(metrics["bias_predicted_minus_observed"], -0.0)

    def test_regression_training_rejects_unintegrated_model(self) -> None:
        profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "continuous_generic",
            "feature_columns": ["signal"],
            "target_column": "target",
            "target_unit": "units",
            "group_column": "asset",
            "time_column": "time",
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
            {"asset": f"A{index}", "time": index, "signal": float(index), "target": float(index)}
            for index in range(6)
        ]
        contract = {
            "contract_version": "0.3.0",
            "dataset_type": "tabular_training",
            "profile": profile,
            "rows": rows,
            "row_count": len(rows),
        }
        with patch(
            "src.regression_training.load_ml_core",
            return_value=FakeRegressionCore(),
        ):
            with self.assertRaisesRegex(ValueError, "unsupported regression model"):
                train_regression_model(
                    contract,
                    self.workspace,
                    "unintegrated-model",
                    "not_integrated",
                )

    def test_regression_training_rejects_classification_profile(self) -> None:
        profile = dict(self.contract["profile"], profile_version="0.3.0")
        contract = {**self.contract, "profile": profile}
        with self.assertRaisesRegex(ValueError, "task must be regression"):
            train_regression_model(
                contract,
                self.workspace,
                "classification-as-regression",
            )

    def test_gradient_boosting_fit_receives_only_train_and_validation(self) -> None:
        profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "continuous_generic",
            "feature_columns": ["signal"],
            "target_column": "target",
            "target_unit": "units",
            "group_column": "asset",
            "time_column": "time",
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
                "asset": f"A{index // 2}",
                "time": f"2026-01-{index + 1:02d}T00:00:00Z",
                "signal": float(index),
                "target": float(index * 10),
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
        train_indices, validation_indices, test_indices = split_regression_indices(
            rows,
            validate_regression_profile(profile),
        )
        FakeGradientBoostingRegressor.fit_inputs = None

        with patch("src.regression_training.load_ml_core", return_value=FakeRegressionCore()):
            train_regression_model(
                contract,
                self.workspace,
                "continuous-scenario",
                "gradient_boosting",
            )

        fit_inputs = FakeGradientBoostingRegressor.fit_inputs
        self.assertIsNotNone(fit_inputs)
        assert fit_inputs is not None
        X = np.asarray([[row["signal"]] for row in rows], dtype=np.float64)
        y = np.asarray([row["target"] for row in rows], dtype=np.float64)
        np.testing.assert_array_equal(fit_inputs[0], X[train_indices])
        np.testing.assert_array_equal(fit_inputs[1], y[train_indices])
        np.testing.assert_array_equal(fit_inputs[2], X[validation_indices])
        np.testing.assert_array_equal(fit_inputs[3], y[validation_indices])
        self.assertTrue(set(test_indices).isdisjoint(train_indices))
        self.assertTrue(set(test_indices).isdisjoint(validation_indices))

    def test_regression_training_defers_test_and_evaluates_it_once_on_confirmation(self) -> None:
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
            "horizon": {"unit": "cycles", "event": "terminal failure"},
            "rul_derivation": "provided",
            "rul_tolerance": {"type": "absolute", "value": 0.0, "unit": "cycles"},
            "censored_policy": "exclude_with_count",
            "negative_rul_policy": "reject_file",
            "rul_cap": 6.0,
            "rul_horizon_bins": [
                {"lower": 0, "upper": 6, "unit": "cycles"},
                {"lower": 6, "upper": 10, "unit": "cycles"},
            ],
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
                "rul": float(min(6, max(0, 12 - (index % 4)))),
                "rul_original_target": float(max(0, 12 - (index % 4))),
            }
            for index in range(12)
        ]
        contract = {
            "contract_version": "0.3.0",
            "dataset_type": "tabular_training",
            "profile": profile,
            "rows": rows,
            "row_count": len(rows),
            "validation": {
                "rejected_count": 0,
                "censored_count": 0,
                "negative_count": 0,
                "cap_count": 12,
            },
        }
        with patch("src.regression_training.load_ml_core", return_value=FakeRegressionCore()):
            result = train_regression_model(
                contract,
                self.workspace,
                "synthetic-rul",
                "random_forest",
            )
        test_set_sha256 = result.manifest["test_set_sha256"]
        reproducibility = result.metrics["reproducibility"]
        self.assertEqual(reproducibility["application_build"], "Maintora 0.3.0")
        self.assertEqual(reproducibility["engine_version"], "ml_core 4.7.0")
        self.assertTrue(reproducibility["python_version"])
        self.assertTrue(reproducibility["hardware"]["platform"])
        self.assertTrue(reproducibility["hardware"]["machine"])
        self.assertIn("logical_cpu_count", reproducibility["hardware"])
        self.assertEqual(reproducibility["seed"], 42)
        self.assertEqual(reproducibility["threads"]["training_workers"], 1)
        self.assertEqual(reproducibility["threads"]["random_forest_n_jobs"], 1)
        self.assertEqual(
            reproducibility["tolerance"],
            {
                "metrics": {"type": "relative", "value": 1e-6},
                "predictions": {
                    "type": "absolute",
                    "value": 1e-6,
                    "unit": "cycles",
                },
            },
        )
        self.assertEqual(result.config["reproducibility"], reproducibility)
        self.assertEqual(result.manifest["reproducibility"], reproducibility)
        self.assertEqual(
            json.loads((result.run_path / "metrics.json").read_text())["reproducibility"],
            reproducibility,
        )
        self.assertEqual(result.manifest["test_set_status"], "not_consumed")
        self.assertEqual(result.manifest["rul_counts"]["cap_count"], 12)
        self.assertEqual(
            result.manifest["split_assignment"]["shared_groups"],
            {
                "train_validation": [],
                "train_test": [],
                "validation_test": [],
            },
        )
        self.assertNotIn("test", result.metrics)
        self.assertIn("train_original_target", result.metrics)
        self.assertIn("validation_original_target", result.metrics)
        self.assertFalse((result.run_path / "predictions.csv").exists())
        self.assertTrue((result.run_path / "test-set.json").is_file())
        self.assertEqual(result.manifest["target_type"], "rul")
        self.assertEqual(
            result.manifest["rul_horizon_bins"],
            [
                {"lower": 0.0, "upper": 6.0, "unit": "cycles"},
                {"lower": 6.0, "upper": 10.0, "unit": "cycles"},
                {"lower": 10.0, "upper": None, "unit": "cycles"},
            ],
        )
        self.assertEqual(result.manifest["serialization_format"], "ml_core.binary")
        self.assertEqual(result.manifest["serializer_version"], 2)
        self.assertTrue((result.artifact_path / "manifest.json").is_file())
        train_diagnostics = result.metrics["train"]["rul_diagnostics"]
        self.assertIn("error_distribution", train_diagnostics)
        self.assertIn("early_errors", train_diagnostics)
        self.assertIn("late_errors", train_diagnostics)
        self.assertEqual(
            train_diagnostics["early_errors"]["sample_count"],
            result.metrics["row_counts"]["train"],
        )
        self.assertEqual(train_diagnostics["late_errors"]["sample_count"], 0)
        self.assertEqual(len(train_diagnostics["horizon_bins"]), 3)
        self.assertTrue(
            any(
                item["sample_count"] == 0 and item["metrics"] is None
                for item in train_diagnostics["horizon_bins"]
            )
        )
        self.assertNotIn("rul_horizon_coverage", result.metrics)
        self.assertNotIn("test", result.metrics)
        artifact = list_artifacts(
            self.workspace,
            "synthetic-rul",
            "regression",
        )[0]
        self.assertEqual(artifact["time_unit"], "cycles")
        self.assertEqual(artifact["target_unit"], "cycles")
        self.assertEqual(artifact["rul_derivation"], "provided")
        self.assertEqual(artifact["model_sha256"], result.manifest["model_sha256"])
        self.assertEqual(artifact["manifest_version"], "0.3.0")
        self.assertEqual(artifact["serialization_format"], "ml_core.binary")
        self.assertEqual(artifact["serializer_version"], 2)
        self.assertEqual(
            artifact["rul_horizon_bins"],
            result.manifest["rul_horizon_bins"],
        )
        self.assertEqual(artifact["feature_columns"], profile["feature_columns"])
        self.assertEqual(artifact["target_column"], profile["target_column"])
        self.assertEqual(artifact["split"], profile["split"])
        self.assertEqual(artifact["censored_policy"], profile["censored_policy"])
        self.assertEqual(
            artifact["negative_rul_policy"],
            profile["negative_rul_policy"],
        )
        self.assertEqual(artifact["metrics"], result.manifest["metrics"])
        with self.assertRaisesRegex(ValueError, "explicit confirmation"):
            evaluate_regression_test_set(
                self.workspace,
                result.run_id,
                confirmed=False,
            )

        with patch("src.regression_training.load_ml_core", return_value=FakeRegressionCore()):
            evaluation = evaluate_regression_test_set(
                self.workspace,
                result.run_id,
                confirmed=True,
            )
        self.assertEqual(evaluation.manifest["test_set_status"], "consumed")
        self.assertEqual(evaluation.manifest["test_set_sha256"], test_set_sha256)
        self.assertEqual(
            evaluation.manifest["test_set_row_count"],
            evaluation.metrics["row_counts"]["test"],
        )
        self.assertTrue(evaluation.manifest["test_set_assets"])
        self.assertTrue(evaluation.manifest["test_evaluated_at_utc"])
        self.assertEqual(evaluation.manifest["test_evaluated_model"], "random_forest")
        self.assertEqual(evaluation.manifest["reproducibility"], reproducibility)
        self.assertEqual(
            json.loads(
                (result.run_path / "test-evaluation.json").read_text()
            )["reproducibility"],
            reproducibility,
        )
        self.assertIn("test", evaluation.metrics)
        self.assertIn("test_original_target", evaluation.metrics)
        self.assertIn("rul_horizon_coverage", evaluation.metrics)
        coverage = evaluation.metrics["rul_horizon_coverage"]
        self.assertAlmostEqual(
            sum(item["dataset_coverage"] for item in coverage),
            1.0,
        )
        self.assertAlmostEqual(sum(item["test_coverage"] for item in coverage), 1.0)
        self.assertEqual(
            sum(item["test_sample_count"] for item in coverage),
            evaluation.metrics["row_counts"]["test"],
        )
        artifact_details = list_artifacts(
            self.workspace,
            "synthetic-rul",
            "regression",
        )[0]
        self.assertEqual(
            artifact_details["rul_horizon_coverage"],
            coverage,
        )
        self.assertTrue((result.run_path / "predictions.csv").is_file())

        with self.assertRaisesRegex(TestSetAlreadyConsumed, "already been consumed"):
            evaluate_regression_test_set(self.workspace, result.run_id, confirmed=True)

        manifest_path = result.artifact_path / "manifest.json"
        model_path = result.artifact_path / "model.bin"
        original_model = model_path.read_bytes()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path.write_bytes(
            struct.pack("<II", 0x4C4D4C42, 99) + original_model[8:]
        )
        manifest["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "serialization header is incompatible"):
            load_verified_artifact(self.workspace, result.artifact_id)

        model_path.write_bytes(original_model)
        manifest["model_sha256"] = hashlib.sha256(original_model).hexdigest()
        manifest["serializer_version"] = 99
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "serialization format is incompatible"):
            load_verified_artifact(self.workspace, result.artifact_id)
        manifest["serializer_version"] = 2
        manifest["rul_tolerance"] = {"type": "relative", "value": 0.01}
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "RUL artifact metadata is incomplete or invalid"):
            load_verified_artifact(self.workspace, result.artifact_id)

    def test_rul_horizon_bins_default_and_reject_gaps(self) -> None:
        profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "rul",
            "feature_columns": ["cycle"],
            "target_column": "rul",
            "group_column": "asset",
            "time_column": "time",
            "missing_values": "reject",
            "label_nature": "synthetic",
            "horizon": {"unit": "cycles", "event": "failure"},
            "rul_derivation": "provided",
            "rul_tolerance": {"type": "absolute", "value": 0, "unit": "cycles"},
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
        default_profile = validate_regression_profile(profile)
        self.assertEqual(
            default_profile["rul_horizon_bins"],
            [{"lower": 0.0, "upper": None, "unit": "cycles"}],
        )

        profile["rul_horizon_bins"] = [
            {"lower": 0, "upper": 5, "unit": "cycles"},
        ]
        self.assertEqual(
            validate_regression_profile(profile)["rul_horizon_bins"],
            [
                {"lower": 0.0, "upper": 5.0, "unit": "cycles"},
                {"lower": 5.0, "upper": None, "unit": "cycles"},
            ],
        )

        profile["rul_horizon_bins"] = [
            {"lower": 0, "upper": 5, "unit": "cycles"},
            {"lower": 6, "upper": 10, "unit": "cycles"},
        ]
        with self.assertRaisesRegex(ValueError, "contiguous"):
            validate_regression_profile(profile)


if __name__ == "__main__":
    unittest.main()
