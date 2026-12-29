from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.offline_experiments import (
    OfflineTestSetAlreadyConsumed,
    evaluate_offline_test_set,
    train_offline_experiment,
)
from src.rights_evidence import register_rights_evidence


class FakeModel:
    def __init__(self, *args, **kwargs) -> None:
        self.fitted_mean = 0.0
        self.model_type = "fake"

    def fit(self, X, y) -> None:
        self.fitted_mean = float(np.mean(y))

    def predict(self, X):
        if getattr(self, "model_type", None) == "classifier":
            return np.zeros(len(X), dtype=np.float64)
        return np.full(len(X), self.fitted_mean, dtype=np.float64)

    def save(self, path: str) -> None:
        Path(path).write_text(
            json.dumps({"model_type": "fake"}) + "\n",
            encoding="utf-8",
        )

    def load(self, path: str) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("model_type") != "fake":
            raise ValueError("invalid fake model")


class FakeClassifier(FakeModel):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.model_type = "classifier"

    def fit(self, X, y) -> None:
        self.fitted_mean = 1.0 if int(np.sum(y == 1)) >= int(np.sum(y == 0)) else 0.0

    def predict(self, X):
        return np.full(len(X), self.fitted_mean, dtype=np.float64)


class FakeCore:
    DecisionTreeRegressor = FakeModel
    RandomForestRegressor = FakeModel
    GradientBoostingRegressor = FakeModel
    GradientBoostingClassifier = FakeClassifier


class OfflineExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.workspace = self.directory / "workspace"
        (self.workspace / "datasets").mkdir(parents=True)

    def _publish_dataset(
        self,
        dataset_id: str,
        dataset_type: str,
        case_id: str,
        records: list[dict[str, object]],
        feature_columns: list[str],
    ) -> None:
        dataset_path = self.workspace / "datasets" / dataset_id
        dataset_path.mkdir()
        (dataset_path / "records.jsonl").write_text(
            "".join(
                json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )
        records_bytes = (dataset_path / "records.jsonl").read_bytes()
        import hashlib

        manifest = {
            "manifest_version": "0.4.0",
            "dataset_id": dataset_id,
            "dataset_type": dataset_type,
            "contract_version": "0.4.0",
            "contract_file": "records.jsonl",
            "contract_sha256": hashlib.sha256(records_bytes).hexdigest(),
            "import_status": "completed",
            "label_nature": "synthetic" if dataset_type == "cmapss_fd001" else "observed",
            "feature_columns": feature_columns,
        }
        (dataset_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        register_rights_evidence(
            self.workspace,
            case_id=case_id,
            action="train",
            status="verified_allowed",
            basis="test",
            conditions="test",
            attribution="test",
            source="test",
            confirmation_reason="test",
        )

    def test_cmapss_training_defers_test_and_consumes_it_once(self) -> None:
        feature_columns = ["setting_1", "sensor_1"]
        records = []
        for index in range(12):
            split = "train" if index < 6 else "validation" if index < 9 else "test"
            records.append({
                "record_id": f"train_FD001.txt:{index + 1}",
                "values": {
                    "setting_1": float(index),
                    "sensor_1": float(index * 2),
                },
                "asset_id": str(index // 4 + 1),
                "axis": {"name": "cycle", "unit": "cycles", "value": index + 1},
                "target": float(index % 5),
                "split": split,
            })
        self._publish_dataset(
            "cmapss01",
            "cmapss_fd001",
            "cmapss-fd001",
            records,
            feature_columns,
        )

        with patch("src.offline_experiments.load_ml_core", return_value=FakeCore()):
            result = train_offline_experiment(
                self.workspace,
                "cmapss01",
                "cmapss-fd001",
            )

            self.assertEqual(result.config["test_set_status"], "not_consumed")
            self.assertNotIn("test", result.metrics)
            self.assertTrue((result.run_path / "test-set.json").is_file())
            evaluation = evaluate_offline_test_set(
                self.workspace,
                result.run_id,
                confirmed=True,
            )
            self.assertIn("test", evaluation.metrics)
            with self.assertRaises(OfflineTestSetAlreadyConsumed):
                evaluate_offline_test_set(
                    self.workspace,
                    result.run_id,
                    confirmed=True,
                )

    def test_hydraulic_training_persists_validation_and_defers_test(self) -> None:
        feature_columns = ["sensor_mean"]
        records = []
        for index in range(12):
            split = "train" if index < 6 else "validation" if index < 9 else "test"
            records.append({
                "record_id": f"profile.txt:{index + 1}",
                "values": {
                    "sensor_mean": float(index),
                    "accumulator_pressure": 130 if index % 2 == 0 else 90,
                },
                "asset_id": "hydraulic-test-rig",
                "axis": {"name": "cycle", "unit": "cycles", "value": index + 1},
                "target": float(index % 2),
                "split": split,
            })
        self._publish_dataset(
            "hydraulic01",
            "hydraulic",
            "hydraulic",
            records,
            feature_columns,
        )

        with patch("src.offline_experiments.load_ml_core", return_value=FakeCore()):
            result = train_offline_experiment(
                self.workspace,
                "hydraulic01",
                "hydraulic",
            )

            self.assertEqual(result.manifest["task"], "classification")
            self.assertEqual(result.config["test_set_status"], "not_consumed")
            self.assertNotIn("test", result.metrics)


if __name__ == "__main__":
    unittest.main()
