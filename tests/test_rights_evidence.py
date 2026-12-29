from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.rights_evidence import (
    check_rights_action,
    load_rights_evidence,
    register_rights_evidence,
)


class RightsEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.workspace = Path(self.temporary_directory.name) / "workspace"

    def test_missing_evidence_blocks_action_as_not_verified(self) -> None:
        result = check_rights_action(
            self.workspace,
            case_id="cmapss-fd001",
            action="train",
        )

        self.assertFalse(result["allowed"])
        self.assertEqual(result["rights_evidence_status"], "not_verified")

    def test_allowed_evidence_is_persistent_and_can_be_superseded(self) -> None:
        first = register_rights_evidence(
            self.workspace,
            case_id="cmapss-fd001",
            action="train",
            status="verified_allowed",
            basis="published_terms",
            conditions="CC BY 4.0 attribution",
            attribution="NASA",
            source="official dataset card",
            confirmation_reason="Manual confirmation on local workstation",
        )
        allowed = check_rights_action(
            self.workspace,
            case_id="cmapss-fd001",
            action="train",
        )

        self.assertTrue(allowed["allowed"])
        self.assertEqual(load_rights_evidence(self.workspace)[-1]["rights_evidence_id"], first["rights_evidence_id"])

        register_rights_evidence(
            self.workspace,
            case_id="cmapss-fd001",
            action="train",
            status="not_allowed",
            basis="terms_changed",
            conditions="No commercial use",
            attribution="NASA",
            source="official terms",
            confirmation_reason="Terms reviewed",
        )
        blocked = check_rights_action(
            self.workspace,
            case_id="cmapss-fd001",
            action="train",
        )

        self.assertFalse(blocked["allowed"])
        self.assertEqual(blocked["rights_evidence_status"], "not_allowed")
        history = (
            self.workspace / "rights" / "history.jsonl"
        ).read_text(encoding="utf-8")
        self.assertIn(first["rights_evidence_id"], history)

    def test_evidence_document_checksum_is_verified_on_load(self) -> None:
        register_rights_evidence(
            self.workspace,
            case_id="hydraulic",
            action="import_experiment",
            status="verified_allowed",
            basis="published_terms",
            conditions="CC BY 4.0 attribution",
            attribution="UCI",
            source="official dataset card",
            confirmation_reason="Manual confirmation",
        )
        evidence_path = self.workspace / "rights" / "evidence.json"
        document = json.loads(evidence_path.read_text(encoding="utf-8"))
        document["evidence"][0]["conditions"] = "changed"
        evidence_path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_rights_evidence(self.workspace)


if __name__ == "__main__":
    unittest.main()
