from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.release_reports import export_release_report
from src.rights_evidence import register_rights_evidence


class ReleaseReportTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name) / "workspace"
        run_path = self.workspace / "experiments" / ("r" * 32)
        run_path.mkdir(parents=True)
        (run_path / "config.json").write_text(
            json.dumps({
                "config_version": "0.4.0",
                "run_id": "r" * 32,
                "dataset_id": "d" * 32,
                "case_id": "cmapss-fd001",
                "scenario_id": "cmapss-e2e",
                "task": "regression",
                "target_type": "rul",
                "model": "DecisionTreeRegressor",
                "engine_version": "ml_core 4.7.0",
                "feature_columns": ["cycle"],
                "split_assignment": {"train": 6, "validation": 2, "test": 2},
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (run_path / "metrics.json").write_text(
            json.dumps({
                "test_set_status": "consumed",
                "validation": {"mae": 1.0},
                "baseline_validation": {"mae": 2.0},
                "test": {"selected": {"mae": 1.2}},
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.run_id = "r" * 32

    def test_report_export_is_blocked_without_rights(self) -> None:
        with self.assertRaisesRegex(PermissionError, "report export blocked"):
            export_release_report(self.workspace, self.run_id, "json")

    def test_json_and_html_reports_are_offline_and_readable(self) -> None:
        register_rights_evidence(
            self.workspace,
            case_id="cmapss-fd001",
            action="export_report",
            status="verified_allowed",
            basis="test",
            conditions="test",
            attribution="test",
            source="test",
            confirmation_reason="test",
        )
        json_bytes, json_type = export_release_report(
            self.workspace,
            self.run_id,
            "json",
        )
        html_bytes, html_type = export_release_report(
            self.workspace,
            self.run_id,
            "html",
        )
        document = json.loads(json_bytes)
        self.assertEqual(document["report_type"], "training_evaluation")
        self.assertEqual(document["case_id"], "cmapss-fd001")
        self.assertEqual(json_type, "application/json")
        self.assertEqual(html_type, "text/html")
        self.assertIn(b"<html>", html_bytes)
        self.assertIn(b"Exploratory evaluation", html_bytes)


if __name__ == "__main__":
    unittest.main()
