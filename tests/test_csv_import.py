from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.csv_import import (
    MAX_CSV_BYTES,
    MAX_CSV_DATA_ROWS,
    MAX_TABULAR_FEATURES,
    import_tabular_training_csv,
    import_temporal_observations_csv,
    validate_regression_profile,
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


class RegressionCsvImportTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)
        self.profile = {
            "profile_version": "0.3.0",
            "task": "regression",
            "target_type": "rul",
            "feature_columns": ["cycle", "temperature"],
            "target_column": "rul",
            "group_column": "asset",
            "time_column": "time",
            "event_time_column": "event_time",
            "excluded_columns": [],
            "missing_values": "reject",
            "label_nature": "synthetic",
            "horizon": {"unit": "seconds", "event": "terminal failure"},
            "rul_derivation": "provided",
            "rul_tolerance": {"type": "absolute", "value": 0.0, "unit": "seconds"},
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

    def test_imports_provided_rul_profile(self) -> None:
        path = self.directory / "rul.csv"
        path.write_text(
            "cycle,temperature,asset,time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,10\n"
            "2,21,B,2026-01-01T00:10:00Z,8\n",
            encoding="utf-8",
        )
        document = import_tabular_training_csv(path, self.profile)
        self.assertEqual(document["contract_version"], "0.3.0")
        self.assertEqual(document["row_count"], 2)
        self.assertEqual(document["rows"][0]["rul"], 10.0)

    def test_rejects_random_split_for_rul(self) -> None:
        path = self.directory / "rul.csv"
        path.write_text(
            "cycle,temperature,asset,time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,10\n",
            encoding="utf-8",
        )
        profile = dict(self.profile)
        profile["split"] = dict(profile["split"], strategy="random_iid")
        with self.assertRaisesRegex(ValueError, "grouped_by_asset"):
            import_tabular_training_csv(path, profile)

    def test_rejects_negative_rul(self) -> None:
        path = self.directory / "rul.csv"
        path.write_text(
            "cycle,temperature,asset,time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,-1\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "negative RUL"):
            import_tabular_training_csv(path, self.profile)

    def test_derived_rul_censor_negative_and_cap_counts(self) -> None:
        profile = dict(
            self.profile,
            rul_derivation="derived",
            rul_tolerance={"type": "absolute", "value": 1.0, "unit": "seconds"},
            censored_policy="exclude_with_count",
            negative_rul_policy="drop_and_count",
            rul_cap=1800,
        )
        path = self.directory / "rul-derived.csv"
        path.write_text(
            "cycle,temperature,asset,time,event_time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,2026-01-01T01:00:00Z,3600.5\n"
            "2,21,B,2026-01-02T00:00:00Z,,\n"
            "3,22,C,2026-01-03T01:00:00Z,2026-01-03T00:00:00Z,\n"
            "4,23,D,2026-01-04T00:00:00Z,2026-01-04T00:10:00Z,600\n",
            encoding="utf-8",
        )

        document = import_tabular_training_csv(path, profile)

        self.assertEqual(document["row_count"], 2)
        self.assertEqual(document["rows"][0]["rul"], 1800.0)
        self.assertEqual(document["rows"][0]["rul_original_target"], 3600.0)
        self.assertEqual(document["rows"][1]["rul"], 600.0)
        self.assertEqual(document["rows"][1]["rul_original_target"], 600.0)
        self.assertEqual(
            document["validation"],
            {
                "rejected_count": 2,
                "censored_count": 1,
                "negative_count": 1,
                "cap_count": 1,
            },
        )

    def test_derived_rul_rejects_inconsistent_targets_and_censored_rows(self) -> None:
        profile = dict(
            self.profile,
            rul_derivation="derived",
            rul_tolerance={"type": "absolute", "value": 1.0, "unit": "seconds"},
        )
        path = self.directory / "rul-derived.csv"
        path.write_text(
            "cycle,temperature,asset,time,event_time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,2026-01-01T01:00:00Z,3598\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "inconsistent with event_time"):
            import_tabular_training_csv(path, profile)

        path.write_text(
            "cycle,temperature,asset,time,event_time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,,\n",
            encoding="utf-8",
        )
        rejecting_profile = dict(profile, censored_policy="reject_file")
        with self.assertRaisesRegex(ValueError, "contains censored RUL data"):
            import_tabular_training_csv(path, rejecting_profile)

    def test_rul_tolerance_must_be_absolute_and_match_target_unit(self) -> None:
        path = self.directory / "rul.csv"
        path.write_text(
            "cycle,temperature,asset,time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,10\n",
            encoding="utf-8",
        )
        for tolerance in (
            {"type": "relative", "value": 0.01},
            {"type": "absolute", "value": 1.0, "unit": "cycles"},
        ):
            with self.subTest(tolerance=tolerance):
                profile = dict(self.profile, rul_tolerance=tolerance)
                with self.assertRaisesRegex(ValueError, "rul_tolerance"):
                    import_tabular_training_csv(path, profile)

    def test_rul_metadata_columns_are_rejected_as_features(self) -> None:
        path = self.directory / "rul.csv"
        path.write_text(
            "cycle,temperature,asset,time,event_time,rul\n"
            "1,20,A,2026-01-01T00:00:00Z,2026-01-01T01:00:00Z,3600\n",
            encoding="utf-8",
        )
        for feature in ("asset", "time", "rul", "event_time"):
            with self.subTest(feature=feature):
                profile = dict(
                    self.profile,
                    feature_columns=[feature],
                    rul_derivation="derived",
                )
                with self.assertRaisesRegex(ValueError, "feature|distinct"):
                    import_tabular_training_csv(path, profile)

    def test_regression_profile_requires_target_horizon_unit_and_split(self) -> None:
        for field, message in (
            ("target_column", "target_column"),
            ("horizon", "horizon"),
            ("split", "split configuration"),
        ):
            with self.subTest(field=field):
                profile = dict(self.profile)
                profile.pop(field)
                with self.assertRaisesRegex(ValueError, message):
                    validate_regression_profile(profile)

        generic_profile = dict(
            self.profile,
            target_type="continuous_generic",
            horizon="not_applicable",
            target_unit="seconds",
        )
        generic_profile.pop("target_unit")
        with self.assertRaisesRegex(ValueError, "target_unit"):
            validate_regression_profile(generic_profile)


class TabularCsvImportTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary_directory = TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        self.directory = Path(temporary_directory.name)
        self.profile = {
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

    def _write_csv(self, content: str) -> Path:
        path = self.directory / "training.csv"
        path.write_text(content, encoding="utf-8")
        return path

    def test_imports_explicit_numeric_features_and_target(self) -> None:
        path = self._write_csv(
            "temperature,vibration,asset,failure,notes\n"
            "20.5,0.3,A,0,ignored\n"
            "21.0,0.8,B,1,ignored\n"
        )

        document = import_tabular_training_csv(path, self.profile)

        self.assertEqual(document["dataset_type"], "tabular_training")
        self.assertEqual(document["row_count"], 2)
        self.assertEqual(document["rows"][0]["temperature"], 20.5)
        self.assertEqual(document["rows"][1]["failure"], 1.0)
        self.assertNotIn("notes", document["rows"][0])

    def test_rejects_missing_values_non_numeric_features_and_missing_columns(self) -> None:
        path = self._write_csv(
            "temperature,vibration,asset,failure\n"
            "20.5,,A,0\n"
        )
        with self.assertRaisesRegex(ValueError, "missing feature"):
            import_tabular_training_csv(path, self.profile)

        path = self._write_csv(
            "temperature,vibration,asset,failure\n"
            "hot,0.3,A,0\n"
        )
        with self.assertRaisesRegex(ValueError, "non-numeric feature"):
            import_tabular_training_csv(path, self.profile)

        path = self._write_csv("temperature,asset,failure\n20.5,A,0\n")
        with self.assertRaisesRegex(ValueError, "missing profile columns"):
            import_tabular_training_csv(path, self.profile)

    def test_requires_explicit_valid_profile_and_feature_limit(self) -> None:
        profile = dict(self.profile)
        profile["feature_columns"] = [
            f"feature_{index}" for index in range(MAX_TABULAR_FEATURES + 1)
        ]
        with self.assertRaisesRegex(ValueError, "feature limit"):
            import_tabular_training_csv(self._write_csv("unused\n1\n"), profile)

        profile = dict(self.profile)
        profile["split"] = dict(self.profile["split"], seed=-1)
        with self.assertRaisesRegex(ValueError, "seed"):
            import_tabular_training_csv(self._write_csv("unused\n1\n"), profile)

        profile = dict(self.profile)
        profile["split"] = dict(
            self.profile["split"],
            train_fraction=0.5,
            validation_fraction=0.5,
            test_fraction=0.5,
        )
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            import_tabular_training_csv(self._write_csv("unused\n1\n"), profile)


if __name__ == "__main__":
    unittest.main()
