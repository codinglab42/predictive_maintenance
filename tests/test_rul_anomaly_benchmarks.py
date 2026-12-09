import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rul = load_script("benchmark_cmapss_rul")
anomaly = load_script("benchmark_synthetic_anomaly")


class TestRulAnomalyBenchmarks(unittest.TestCase):
    def test_rul_error_directions_and_undefined_magnitudes(self):
        metrics = rul.regression_metrics([10, 10, 10], [12, 7, 10])
        self.assertEqual((metrics["overestimated"], metrics["underestimated"], metrics["exact"]),
                         (1, 1, 1))
        self.assertAlmostEqual(metrics["mae"], 5 / 3)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(13 / 3))
        self.assertEqual(metrics["mean_overestimation"], 2)
        self.assertEqual(metrics["mean_underestimation"], 3)
        self.assertAlmostEqual(metrics["mean_signed_error"], -1 / 3)
        self.assertIsNone(rul.regression_metrics([1], [1])["mean_overestimation"])
        with self.assertRaises(ValueError):
            rul.regression_metrics([1], [np.nan])

    def test_rul_bands_include_boundaries_and_report_empty_band(self):
        bands = rul.rul_band_metrics([1, 30, 31, 60, 61, 90, 91],
                                     [2, 29, 33, 60, 62, 90, 89])
        self.assertEqual([bands[name]["samples"] for name in bands], [2, 2, 2, 1])
        self.assertEqual(bands["1-30"]["overestimated"], 1)
        self.assertEqual(bands["1-30"]["underestimated"], 1)
        self.assertEqual(bands["91+"]["mean_signed_error"], -2)
        self.assertIn("undefined", rul.rul_band_metrics([30], [31])["31-60"])
        with self.assertRaises(ValueError):
            rul.rul_band_metrics([0], [1])

    def test_rul_baseline_fits_only_training_and_preserves_predictions(self):
        samples = [
            {"asset": asset, "time": i, "split": split, "rul": target, "features": [float(i)]}
            for i, (asset, split, target) in enumerate([
                ("train:1", "train", 1), ("train:1", "train", 3),
                ("train:2", "validation", 100), ("test:1", "test", 500),
            ])
        ]

        class FakeRegressor:
            def __init__(self, **options):
                pass

            def fit(self, X, y):
                np.testing.assert_array_equal(y, [1, 3])

            def predict(self, X):
                return np.full(len(X), 4.0)

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(rul.ml, "DecisionTreeRegressor", FakeRegressor), \
                patch.object(rul.ml, "RandomForestRegressor", FakeRegressor):
            output = Path(directory) / "run"
            report = rul.evaluate(samples, {"limitations": []}, output, 42)
            self.assertEqual(report["models"]["constant"]["results"]["test"]["mae"], 498)
            with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["constant"], "")
            self.assertEqual(float(rows[-1]["constant"]), 2)
            self.assertEqual(float(rows[-1]["decision_tree"]), 4)

    def test_alarm_selection_budget_and_event_matching(self):
        rows = [{"asset": asset, "cycle": 0, "prediction_time": step}
                for asset in (0, 1) for step in range(4, 63)]
        scores = np.zeros(len(rows))
        scores[0] = 10
        scores[41 - 4] = 4
        scores[59 + 41 - 4] = 3
        threshold = anomaly.select_alarm_threshold(rows, scores, budget=1 / 74)
        self.assertEqual(threshold, 3)
        metrics = anomaly.alarm_metrics(rows, scores, threshold)
        self.assertEqual((metrics["events"], metrics["detected"], metrics["missed"]), (2, 2, 0))
        self.assertEqual(metrics["false_alarm_starts"], 1)
        self.assertEqual(metrics["healthy_steps"], 74)
        self.assertEqual(metrics["mean_detection_delay_steps"], 0)
        no_alarm = anomaly.alarm_metrics(rows, scores, None)
        self.assertEqual(no_alarm["missed"], 2)
        self.assertIsNone(no_alarm["mean_detection_delay_steps"])
        restricted = anomaly.select_alarm_threshold(rows, scores, budget=0)
        self.assertGreater(restricted, 10)

    def test_alarm_before_onset_does_not_match_and_missing_rows_fail(self):
        rows = [{"asset": 0, "cycle": 0, "prediction_time": step} for step in range(4, 63)]
        scores = np.zeros(len(rows))
        scores[40 - 4:42 - 4] = 1
        metrics = anomaly.alarm_metrics(rows, scores, 0.5)
        self.assertEqual(metrics["false_alarm_starts"], 1)
        self.assertEqual(metrics["missed"], 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            anomaly.alarm_metrics(rows[1:], scores[1:], 0.5)

    def test_isolation_forest_uses_healthy_training_and_validation_threshold(self):
        samples = []
        for cycle in range(3):
            start = cycle * anomaly.CYCLE_LENGTH
            for step in range(4, 63):
                samples.append({
                    "asset": 0, "cycle": cycle, "window_start": start + step - 4,
                    "prediction_time": start + step,
                    "failure_time": start + 63, "mean": float(step),
                })
        splits = [("train", "validation", "test")[row["cycle"]] for row in samples]

        class FakeForest:
            def __init__(self, **options):
                self.options = options

            def fit(self, X):
                np.testing.assert_array_equal(X[:, 0], np.arange(4, 41))

            def anomaly_score(self, X):
                return X[:, 0] / 100

        thresholds = []
        original_selection = anomaly.select_alarm_threshold

        def checked_selection(rows, scores):
            self.assertTrue(all(row["cycle"] == 1 for row in rows))
            thresholds.append(scores.copy())
            return original_selection(rows, scores)

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(anomaly, "generate_samples", return_value=samples), \
                patch.object(anomaly, "assign_splits", return_value=splits), \
                patch.object(anomaly, "validate_splits"), \
                patch.object(anomaly.ml, "IsolationForest", FakeForest), \
                patch.object(anomaly, "select_alarm_threshold", checked_selection):
            output = Path(directory) / "run"
            report = anomaly.run_one(output, 42)
            for result in report["scenarios"].values():
                self.assertIn("isolation_forest", result["results"]["test"])
                self.assertIn("isolation_forest_threshold", result)
            with (output / "observed_assets.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(float(rows[0]["isolation_forest_score"]), 0.04)
            self.assertEqual(rows[0]["isolation_forest_above_threshold"], "")
            self.assertEqual(len(thresholds), 4)


if __name__ == "__main__":
    unittest.main()
