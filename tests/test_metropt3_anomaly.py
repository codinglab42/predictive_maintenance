import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("metropt3", SCRIPTS / "benchmark_metropt3_anomaly.py")
metro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metro)

W = metro.WINDOW_SECONDS


class TestMetroPT3Anomaly(unittest.TestCase):
    def test_windows_drop_sparse_bins_and_compute_statistics(self):
        columns = len(metro.ANALOG) + len(metro.DIGITAL)
        full = np.arange(0, 600, 10)
        sparse = 600 + np.arange(0, 100, 10)
        timestamps = np.r_[full, sparse]
        values = np.ones((len(timestamps), columns))
        values[:len(full), 0] = np.where(np.arange(len(full)) % 2, 3.0, 1.0)
        starts, features, counts = metro.make_windows(timestamps, values)
        self.assertEqual(starts.tolist(), [0])
        self.assertEqual(counts.tolist(), [60])
        self.assertAlmostEqual(features[0, 0], 2.0)
        self.assertAlmostEqual(features[0, len(metro.ANALOG)], 1.0)
        with self.assertRaises(ValueError):
            metro.make_windows([0, 0], np.ones((2, columns)))

    def test_alarm_requires_contiguous_confirmation(self):
        starts = np.array([0, 1, 2, 4, 5, 6, 7]) * W
        scores = np.array([1, 1, 0, 1, 1, 1, 1], dtype=float)
        self.assertEqual(metro.alarm_episodes(starts, scores, 1.0).tolist(), [5])
        starts = np.array([0, 1, 2, 3, 4]) * W
        self.assertEqual(metro.alarm_episodes(starts, np.ones(5), 1.0).tolist(), [2])
        self.assertEqual(len(metro.alarm_episodes(starts, np.ones(5), None)), 0)

    def test_labels_zones_and_splits(self):
        begin, end = metro.EVENTS[2][1], metro.EVENTS[2][2]
        starts = np.array([metro.TRAIN_END - W, metro.TRAIN_END, begin - 3 * 3600,
                           begin - 25 * 3600, end + 3600, end + 73 * 3600], dtype=np.int64)
        splits, zones = metro.label_windows(starts)
        self.assertEqual(splits.tolist()[:2], ["train", "validation"])
        self.assertEqual(zones.tolist(), ["healthy", "healthy", "event", "healthy", "excluded", "healthy"])

    def test_metrics_and_budget_threshold_ignore_event_labels(self):
        starts = np.arange(0, 60) * W
        zones = np.array(["healthy"] * 60, dtype=object)
        scores = np.zeros(60)
        scores[10:13] = 5.0
        healthy_days = 60 * W / 86400
        metrics = metro.alarm_metrics(starts, scores, zones, 5.0, events=())
        self.assertEqual(metrics["false_alarm_starts"], 1)
        self.assertAlmostEqual(metrics["false_alarms_per_healthy_day"], 1 / healthy_days)
        threshold = metro.select_threshold(starts, scores, zones, budget=0.0)
        self.assertGreater(threshold, 5.0)
        self.assertEqual(metro.select_threshold(starts, scores, zones, budget=10 / healthy_days), 0.0)

    def test_event_detection_counts_lead_and_delay(self):
        name, begin, end = metro.EVENTS[3]
        starts = np.arange(begin // W - 100, begin // W + 20) * W
        splits, zones = metro.label_windows(starts)
        scores = np.zeros(len(starts))
        scores[np.flatnonzero(starts >= begin)[:3]] = 2.0
        result = metro.alarm_metrics(starts, scores, zones, 1.0)
        self.assertEqual((result["events"], result["detected"], result["false_alarm_starts"]), (1, 1, 0))
        self.assertAlmostEqual(result["per_event"][0]["first_alarm_hours_from_report_start"], 0.5)

    def test_cooldown_merges_nearby_confirmations(self):
        starts = np.arange(0, 40) * W
        scores = np.zeros(40)
        scores[[2, 3, 4, 20, 21, 22, 36, 37, 38]] = 1.0
        self.assertEqual(metro.alarm_episodes(starts, scores, 1.0).tolist(), [4, 22, 38])
        self.assertEqual(metro.alarm_episodes(starts, scores, 1.0, cooldown=6 * 3600).tolist(), [4])
        self.assertEqual(metro.alarm_episodes(starts, scores, 1.0, cooldown=24 * W).tolist(), [4, 38])

    def test_operating_states_and_duty_budget(self):
        names = metro.feature_names()
        features = np.zeros((3, len(names)))
        features[:, names.index("Motor_current_mean")] = [0.2, 4.0, 7.0]
        features[:, names.index("DV_eletric_mean")] = [0.0, 0.1, 0.9]
        self.assertEqual(metro.operating_states(None, features).tolist(), ["off", "offloaded", "loaded"])
        starts = np.arange(100) * W
        zones = np.array(["healthy"] * 100, dtype=object)
        scores = np.arange(100, dtype=float)
        threshold = metro.select_threshold_v2(starts, scores, zones, budget=1e9, duty=0.05)
        self.assertEqual(threshold, 95.0)

    def test_v3_features_rates_and_reference_has_no_future(self):
        n = metro.ANALOG, metro.DIGITAL
        columns = len(n[0]) + len(n[1])
        timestamps = np.arange(360) * 10
        values = np.zeros((360, columns))
        tp3 = values[:, metro.ANALOG.index("TP3")]
        loaded = values[:, len(metro.ANALOG) + metro.DIGITAL.index("DV_eletric")]
        current = values[:, metro.ANALOG.index("Motor_current")]
        values[:, metro.ANALOG.index("Oil_temperature")] = 50.0
        loaded[120:240] = 1.0
        current[120:240] = 7.0
        tp3[:] = 9.0
        tp3[120:240] = 9.0 + np.arange(120) * 0.01
        starts, features, counts = metro.make_windows_v3(timestamps, values)
        row = dict(zip(metro.V3_FEATURES, features[0]))
        self.assertEqual(starts.tolist(), [0])
        self.assertAlmostEqual(row["loaded_fraction"], 1 / 3)
        self.assertAlmostEqual(row["motor_on_fraction"], 1 / 3)
        self.assertAlmostEqual(row["load_cycles_per_hour"], 1.0)
        self.assertAlmostEqual(row["motor_current_when_on"], 7.0)
        self.assertAlmostEqual(row["TP3_change_per_hour_loaded"], 0.001 * 3600)
        self.assertAlmostEqual(row["TP3_change_per_hour_motor_off"], 0.0)
        values[:, metro.ANALOG.index("Motor_current")] = 7.0
        self.assertTrue(np.isnan(metro.make_windows_v3(timestamps, values)[1][0, 6]))
        hours = np.arange(0, 200) * 3600
        zones = np.array(["healthy"] * 200, dtype=object)
        mask = metro.reference_mask(hours, zones, 100 * 3600)
        self.assertEqual((int(hours[mask].min()), int(hours[mask].max())), (0, 99 * 3600))

    def test_chance_rate_and_informative_rule(self):
        hours = np.arange(0, 100) * 3600
        zones = np.array(["healthy"] * 100, dtype=object)
        rate = metro.chance_detection_rate(hours, zones, [50 * 3600], 3600)
        self.assertGreater(rate, 0.0)
        self.assertLess(rate, 0.1)
        good = {"above_threshold_fraction_healthy": 0.01, "event_to_healthy_alarm_ratio": 6.0,
                "detected": 1, "false_alarms_per_healthy_day": 0.2}
        self.assertTrue(metro.informative_v3(good))
        self.assertFalse(metro.informative_v3({**good, "event_to_healthy_alarm_ratio": 4.0}))


if __name__ == "__main__":
    unittest.main()
