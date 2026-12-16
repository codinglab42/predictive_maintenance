from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.csv_import import (
    MAX_CSV_BYTES,
    MAX_CSV_DATA_ROWS,
    import_temporal_observations_csv,
)


class TemporalCsvImportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.directory = Path(self.temporary_directory.name)
        self.mapping = {
            "asset_id": "machine",
            "timestamp": "time",
            "signal_name": "sensor",
            "value": "reading",
        }
        self.scenario = {"scenario_id": "test-line", "scenario_type": "historical"}

    def _write_csv(self, content: str) -> Path:
        path = self.directory / "observations.csv"
        path.write_text(content, encoding="utf-8")
        return path

    def test_imports_explicit_columns_and_optional_sensor_identifiers(self) -> None:
        path = self._write_csv(
            "\ufeffmachine,time,sensor,reading,source,unused\n"
            "UNIT-01,2026-01-15T10:00:00Z,temperature,20.5,SENSOR-A,ignored\n"
            "UNIT-01,2026-01-15T10:00:00Z,temperature,21.5,SENSOR-B,ignored\n"
        )
        mapping = {
            **self.mapping,
            "sensor_id": "source",
        }

        document = import_temporal_observations_csv(path, mapping, self.scenario)

        self.assertEqual(document["contract_version"], "0.2.0")
        self.assertEqual(document["assets"], [{"asset_id": "UNIT-01"}])
        self.assertEqual(len(document["observations"]), 2)
        self.assertEqual(document["observations"][0]["sensor_id"], "SENSOR-A")
        self.assertNotIn("unused", document["observations"][0])
        self.assertEqual(document["validation"]["rejected_count"], 0)

    def test_naive_timestamp_requires_and_records_declared_convention(self) -> None:
        path = self._write_csv(
            "machine,time,sensor,reading\n"
            "UNIT-01,2026-01-15T10:00:00,temperature,20.5\n"
        )
        with self.assertRaisesRegex(ValueError, "timezone_convention"):
            import_temporal_observations_csv(path, self.mapping, self.scenario)

        document = import_temporal_observations_csv(
            path,
            self.mapping,
            self.scenario,
            timezone_convention="Europe/Rome",
        )

        self.assertEqual(
            document["scenario"]["timestamp_timezone_convention"], "Europe/Rome"
        )
        self.assertEqual(
            document["observations"][0]["timestamp"], "2026-01-15T10:00:00"
        )

    def test_duplicate_observations_are_counted_by_the_contract_validator(self) -> None:
        path = self._write_csv(
            "machine,time,sensor,reading\n"
            "UNIT-01,2026-01-15T10:00:00Z,temperature,20.5\n"
            "UNIT-01,2026-01-15T10:00:00Z,temperature,20.7\n"
        )

        document = import_temporal_observations_csv(path, self.mapping, self.scenario)

        self.assertEqual(len(document["observations"]), 1)
        self.assertEqual(
            document["validation"]["rejected_by_reason"],
            [
                {
                    "record_type": "observation",
                    "reason": "duplicate_observation",
                    "count": 1,
                }
            ],
        )

    def test_rejects_missing_mapping_and_invalid_values(self) -> None:
        path = self._write_csv(
            "machine,time,sensor,reading\n"
            "UNIT-01,2026-01-15,temperature,nan\n"
        )
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            import_temporal_observations_csv(
                path, {"asset_id": "machine"}, self.scenario
            )
        with self.assertRaisesRegex(ValueError, "time component"):
            import_temporal_observations_csv(path, self.mapping, self.scenario)

        path = self._write_csv(
            "machine,time,sensor,reading\n"
            "UNIT-01,2026-01-15T10:00:00Z,temperature,nan\n"
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            import_temporal_observations_csv(path, self.mapping, self.scenario)

    def test_rejects_csv_over_size_and_row_limits(self) -> None:
        oversized_path = self.directory / "oversized.csv"
        oversized_path.write_bytes(b"x" * (MAX_CSV_BYTES + 1))
        with self.assertRaisesRegex(ValueError, "byte limit"):
            import_temporal_observations_csv(
                oversized_path, self.mapping, self.scenario
            )

        rows_path = self.directory / "too-many-rows.csv"
        with rows_path.open("w", encoding="utf-8") as target:
            target.write("machine,time,sensor,reading\n")
            target.writelines(
                "UNIT-01,2026-01-15T10:00:00Z,temperature,20\n"
                for _ in range(MAX_CSV_DATA_ROWS + 1)
            )
        with self.assertRaisesRegex(ValueError, "row data limit"):
            import_temporal_observations_csv(rows_path, self.mapping, self.scenario)


if __name__ == "__main__":
    unittest.main()
