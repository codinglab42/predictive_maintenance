from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.dataset_adapters import (
    list_case_catalog,
    prepare_offline_import,
    publish_offline_import,
)
from src.local_workspace import load_workspace_datasets
from src.rights_evidence import register_rights_evidence


class DatasetAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.workspace = self.directory / "workspace"
        self.authorized = self.directory / "authorized"
        (self.authorized / "cmapss").mkdir(parents=True)

    def test_cmapss_adapter_requires_rights_and_publishes_after_confirmation(self) -> None:
        source = self.authorized / "cmapss" / "train_FD001.txt"
        lines = []
        for engine in range(1, 101):
            cycle_count = 207 if engine <= 31 else 206
            for cycle in range(1, cycle_count + 1):
                fields = [str(engine), str(cycle), "0", "0", "0"] + [
                    str(100 + engine + cycle + index) for index in range(21)
                ]
                lines.append(" ".join(fields) + "\n")
        source.write_text("".join(lines), encoding="utf-8")

        with self.assertRaisesRegex(PermissionError, "offline import blocked"):
            prepare_offline_import(
                self.workspace,
                authorized_root=self.authorized,
                case_id="cmapss-fd001",
            )

        register_rights_evidence(
            self.workspace,
            case_id="cmapss-fd001",
            action="import_experiment",
            status="verified_allowed",
            basis="test",
            conditions="test only",
            attribution="test",
            source="test",
            confirmation_reason="test",
        )
        status = prepare_offline_import(
            self.workspace,
            authorized_root=self.authorized,
            case_id="cmapss-fd001",
        )
        self.assertEqual(status["import_status"], "pending")
        dataset_id = status["dataset_id"]
        self.assertFalse((self.workspace / "datasets" / dataset_id).exists())

        published = publish_offline_import(
            self.workspace,
            import_id=status["import_id"],
            confirm=True,
        )

        self.assertEqual(published["import_status"], "completed")
        self.assertTrue(
            (self.workspace / "datasets" / dataset_id / "records.jsonl").is_file()
        )
        loaded = load_workspace_datasets(self.workspace)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].dataset_id, dataset_id)
        self.assertEqual(loaded[0].contract["row_count"], 20531)

    def test_catalog_reports_rights_status_separately_from_quality(self) -> None:
        catalog = list_case_catalog(self.workspace)

        self.assertEqual(
            {item["rights_evidence_status"] for item in catalog},
            {"not_verified"},
        )
        self.assertEqual(
            {item["case_id"] for item in catalog},
            {"cmapss-fd001", "hydraulic"},
        )


if __name__ == "__main__":
    unittest.main()
