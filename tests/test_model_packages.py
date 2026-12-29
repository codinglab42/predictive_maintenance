from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.model_packages import export_model_package, reimport_model_package
from src.rights_evidence import register_rights_evidence


class ModelPackageTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.workspace = self.directory / "workspace"
        artifact_id = "a" * 32
        artifact_path = self.workspace / "artifacts" / artifact_id
        artifact_path.mkdir(parents=True)
        model_path = artifact_path / "model.bin"
        model_path.write_bytes(b"fake-model")
        manifest = {
            "manifest_version": "0.4.0",
            "artifact_id": artifact_id,
            "scenario_id": "cmapss-fd001",
            "case_id": "cmapss-fd001",
            "task": "regression",
            "target_type": "rul",
            "model": "DecisionTreeRegressor",
            "engine_version": "ml_core 4.7.0",
            "feature_columns": ["cycle"],
            "target_column": "target",
            "model_sha256": __import__("hashlib").sha256(model_path.read_bytes()).hexdigest(),
        }
        (artifact_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        self.artifact_id = artifact_id

    def test_export_and_reimport_preserves_integrity_without_activation(self) -> None:
        register_rights_evidence(
            self.workspace,
            case_id="cmapss-fd001",
            action="export_model",
            status="verified_allowed",
            basis="test",
            conditions="test",
            attribution="test",
            source="test",
            confirmation_reason="test",
        )
        register_rights_evidence(
            self.workspace,
            case_id="cmapss-fd001",
            action="reimport_model",
            status="verified_allowed",
            basis="test",
            conditions="test",
            attribution="test",
            source="test",
            confirmation_reason="test",
        )
        package_path = export_model_package(self.workspace, self.artifact_id)
        self.assertTrue(package_path.is_file())

        target_workspace = self.directory / "target-workspace"
        register_rights_evidence(
            target_workspace,
            case_id="cmapss-fd001",
            action="reimport_model",
            status="verified_allowed",
            basis="test",
            conditions="test",
            attribution="test",
            source="test",
            confirmation_reason="test",
        )
        result = reimport_model_package(target_workspace, package_path)

        self.assertTrue(result["available"])
        self.assertFalse(result["active"])
        imported_manifest = json.loads(
            (
                target_workspace
                / "artifacts"
                / result["artifact_id"]
                / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(imported_manifest["original_artifact_id"], self.artifact_id)
        self.assertFalse((target_workspace / "active-artifacts.json").exists())

    def test_reimport_rejects_unexpected_zip_entries(self) -> None:
        import zipfile

        bad_path = self.directory / "bad.zip"
        with zipfile.ZipFile(bad_path, "w") as package:
            package.writestr("unexpected.txt", "bad")
        with self.assertRaisesRegex(ValueError, "unexpected or missing"):
            reimport_model_package(self.workspace, bad_path)


if __name__ == "__main__":
    unittest.main()
