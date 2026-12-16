from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.dashboard_contract import normalize_dashboard_contract


FIXTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data/samples/dashboard-synthetic.json"
)


class DashboardContractTests(unittest.TestCase):
    def test_synthetic_scenario_keeps_valid_records_and_reports_invalid_ones(self) -> None:
        document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

        normalized = normalize_dashboard_contract(document)

        self.assertEqual(len(normalized["assets"]), 3)
        self.assertEqual(normalized["assets"][-1]["asset_id"], "VALVE-03")
        self.assertEqual(len(normalized["observations"]), 14)
        self.assertEqual(normalized["validation"]["rejected_count"], 1)
        self.assertEqual(
            normalized["validation"]["rejected_by_reason"],
            [
                {
                    "record_type": "observation",
                    "reason": "missing_or_invalid_value",
                    "count": 1,
                }
            ],
        )
        self.assertEqual(normalized["validation"]["unsupported_results_count"], 1)

    def test_calibration_reference_and_dangling_alert_link_are_not_invented(self) -> None:
        document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

        normalized = normalize_dashboard_contract(document)

        pump_score = next(
            result for result in normalized["results"]
            if result.get("result_id") == "pump-score-1"
        )
        scenario_alert = next(
            alert for alert in normalized["alerts"]
            if alert["alert_id"] == "scenario-alert-1"
        )
        self.assertEqual(pump_score["calibration_status"], "unknown")
        self.assertTrue(scenario_alert["source_result_unavailable"])
        self.assertEqual(normalized["validation"]["notice_count"], 2)

    def test_scope_and_global_timeline_errors_reject_only_invalid_records(self) -> None:
        document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        document["observations"].extend(
            [
                {
                    "asset_id": "MISSING",
                    "signal_name": "temperature",
                    "value": 20,
                    "timestamp": "2026-01-15T10:00:00Z",
                },
                {
                    "asset_id": "CONV-02",
                    "signal_name": "vibration_rms",
                    "value": 0.3,
                    "timestamp": "2026-01-15T10:04:00Z",
                },
            ]
        )

        normalized = normalize_dashboard_contract(document)

        self.assertEqual(len(normalized["assets"]), 3)
        self.assertEqual(normalized["validation"]["rejected_count"], 3)
        reasons = {
            entry["reason"]: entry["count"]
            for entry in normalized["validation"]["rejected_by_reason"]
        }
        self.assertEqual(reasons["unknown_asset_id"], 1)
        self.assertEqual(reasons["timestamp_outside_scenario_timeline"], 1)

    def test_scenario_without_time_axis_can_keep_untimed_records(self) -> None:
        document = {
            "contract_version": "0.1.0",
            "scenario": {
                "scenario_id": "static-example",
                "scenario_type": "simulated",
                "timeline": {"kind": "none", "timestamps": []},
            },
            "assets": [{"asset_id": "UNIT-01"}],
            "observations": [
                {"asset_id": "UNIT-01", "signal_name": "temperature", "value": 20}
            ],
            "results": [
                {
                    "scope": "asset",
                    "asset_id": "UNIT-01",
                    "output_type": "score",
                    "output": 0.4,
                }
            ],
            "alerts": [
                {
                    "alert_id": "notice-1",
                    "scope": "asset",
                    "asset_id": "UNIT-01",
                    "alert_type": "review",
                    "criterion": "example",
                }
            ],
        }

        normalized = normalize_dashboard_contract(document)

        self.assertEqual(len(normalized["observations"]), 1)
        self.assertEqual(len(normalized["results"]), 1)
        self.assertEqual(len(normalized["alerts"]), 1)
        self.assertEqual(normalized["validation"]["rejected_count"], 0)

    def test_contract_version_is_required_and_unknown_versions_are_rejected(self) -> None:
        document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        document.pop("contract_version")
        with self.assertRaisesRegex(ValueError, "contract_version"):
            normalize_dashboard_contract(document)

        document["contract_version"] = "0.3.0"
        with self.assertRaisesRegex(ValueError, "unsupported dashboard contract version"):
            normalize_dashboard_contract(document)

    def test_v2_requires_all_collections(self) -> None:
        document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        document["contract_version"] = "0.2.0"
        document.pop("alerts")

        with self.assertRaisesRegex(ValueError, "missing required collections: alerts"):
            normalize_dashboard_contract(document)

    def test_v2_sensor_and_observation_ids_extend_duplicate_key(self) -> None:
        timestamp = "2026-01-15T10:00:00Z"
        document = {
            "contract_version": "0.2.0",
            "scenario": {
                "scenario_id": "sensor-example",
                "scenario_type": "simulated",
                "timeline": {"kind": "global", "timestamps": [timestamp]},
            },
            "assets": [{"asset_id": "UNIT-01"}],
            "observations": [
                {
                    "asset_id": "UNIT-01",
                    "signal_name": "temperature",
                    "timestamp": timestamp,
                    "value": 20,
                    "sensor_id": "SENSOR-A",
                },
                {
                    "asset_id": "UNIT-01",
                    "signal_name": "temperature",
                    "timestamp": timestamp,
                    "value": 21,
                    "sensor_id": "SENSOR-B",
                },
                {
                    "asset_id": "UNIT-01",
                    "signal_name": "temperature",
                    "timestamp": timestamp,
                    "value": 22,
                    "sensor_id": "SENSOR-A",
                    "observation_id": "READING-2",
                },
                {
                    "asset_id": "UNIT-01",
                    "signal_name": "temperature",
                    "timestamp": timestamp,
                    "value": 23,
                    "sensor_id": "SENSOR-A",
                    "observation_id": "READING-2",
                },
            ],
            "results": [],
            "alerts": [],
        }

        normalized = normalize_dashboard_contract(document)

        self.assertEqual(len(normalized["observations"]), 3)
        self.assertEqual(
            normalized["validation"]["rejected_by_reason"],
            [
                {
                    "record_type": "observation",
                    "reason": "duplicate_observation",
                    "count": 1,
                }
            ],
        )

    def test_v1_duplicate_key_does_not_change_with_new_identifier_fields(self) -> None:
        document = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        duplicate = dict(document["observations"][0])
        duplicate["sensor_id"] = "SECOND-SENSOR"
        duplicate["observation_id"] = "SECOND-READING"
        document["observations"].append(duplicate)

        normalized = normalize_dashboard_contract(document)

        self.assertEqual(len(normalized["observations"]), 14)
        self.assertEqual(
            next(
                item["count"]
                for item in normalized["validation"]["rejected_by_reason"]
                if item["reason"] == "duplicate_observation"
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
