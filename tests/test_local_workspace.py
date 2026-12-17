from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.local_workspace import (
    import_tabular_csv_to_workspace,
    import_temporal_csv_to_workspace,
    load_workspace_datasets,
)


class LocalWorkspaceImportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.source_path = self.directory / "observations.csv"
        self.source_path.write_text(
            "asset,time,signal,value,sensor\n"
            "UNIT-01,2026-01-15T10:00:00Z,temperature,20.5,SENSOR-A\n",
            encoding="utf-8",
        )
        self.mapping = {
            "asset_id": "asset",
            "timestamp": "time",
            "signal_name": "signal",
            "value": "value",
            "sensor_id": "sensor",
        }
        self.scenario = {"scenario_id": "test-line", "scenario_type": "historical"}
        self.workspace = self.directory / "workspace"

    def test_import_persists_source_contract_and_integrity_manifest(self) -> None:
        result = import_temporal_csv_to_workspace(
            self.source_path, self.mapping, self.scenario, self.workspace
        )

        stored_source = result.dataset_path / "source" / self.source_path.name
        contract_path = result.dataset_path / "contract.json"
        manifest_path = result.dataset_path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_digest = hashlib.sha256(self.source_path.read_bytes()).hexdigest()

        self.assertEqual(stored_source.read_bytes(), self.source_path.read_bytes())
        self.assertEqual(json.loads(contract_path.read_text(encoding="utf-8")), result.contract)
        self.assertEqual(manifest, result.manifest)
        self.assertEqual(manifest["dataset_id"], result.dataset_id)
        self.assertEqual(manifest["source_files"][0]["sha256"], source_digest)
        self.assertEqual(manifest["contract_sha256"], hashlib.sha256(
            contract_path.read_bytes()
        ).hexdigest())
        self.assertEqual(manifest["column_mapping"], self.mapping)
        self.assertEqual(list((self.workspace / "datasets").iterdir()), [result.dataset_path])

    def test_workspace_reloads_imports_and_rejects_modified_source_files(self) -> None:
        result = import_temporal_csv_to_workspace(
            self.source_path, self.mapping, self.scenario, self.workspace
        )

        loaded = load_workspace_datasets(self.workspace)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].dataset_id, result.dataset_id)
        self.assertEqual(loaded[0].contract, result.contract)

        stored_source = result.dataset_path / "source" / self.source_path.name
        stored_source.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source checksum mismatch"):
            load_workspace_datasets(self.workspace)

    def test_invalid_csv_does_not_create_workspace_data(self) -> None:
        self.source_path.write_text(
            "asset,time,signal,value,sensor\n", encoding="utf-8"
        )

        with self.assertRaisesRegex(ValueError, "no observation rows"):
            import_temporal_csv_to_workspace(
                self.source_path, self.mapping, self.scenario, self.workspace
            )

        self.assertFalse(self.workspace.exists())

    def test_import_persists_and_reloads_tabular_training_profile(self) -> None:
        source_path = self.directory / "training.csv"
        source_path.write_text(
            "temperature,vibration,asset,failure\n"
            "20.5,0.3,A,0\n"
            "21.0,0.8,B,1\n",
            encoding="utf-8",
        )
        profile = {
            "profile_version": "0.2.0",
            "task": "classification",
            "feature_columns": ["temperature", "vibration"],
            "target_column": "failure",
            "class_mapping": {"0": 0, "1": 1},
            "group_column": "asset",
            "time_column": None,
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

        result = import_tabular_csv_to_workspace(
            source_path, profile, self.workspace
        )
        loaded = load_workspace_datasets(self.workspace)

        self.assertEqual(result.dataset_type if hasattr(result, "dataset_type") else result.manifest["dataset_type"], "tabular_training")
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].manifest["profile"], profile)
        self.assertEqual(loaded[0].contract["row_count"], 2)

        stored_source = result.dataset_path / "source" / source_path.name
        stored_source.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "source checksum mismatch"):
            load_workspace_datasets(self.workspace)


if __name__ == "__main__":
    unittest.main()
