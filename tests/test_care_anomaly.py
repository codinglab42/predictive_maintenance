import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("care", SCRIPTS / "benchmark_care_anomaly.py")
care = importlib.util.module_from_spec(spec)
spec.loader.exec_module(care)


class TestCareAnomaly(unittest.TestCase):
    def test_trailing_mean_has_no_warmup_values(self):
        out = care.trailing_mean(np.arange(6.0), window=3)
        self.assertTrue(np.isnan(out[:2]).all())
        np.testing.assert_allclose(out[2:], [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(np.isnan(care.trailing_mean([1.0, 2.0], window=3)).all())

    def test_blocks_are_contiguous_and_cover_non_normal_rows(self):
        normal = np.array([False, True, True, False, True, True, True, True, False, True])
        block = care.block_of_rows(normal, blocks=2)
        self.assertTrue((np.diff(block) >= 0).all())
        self.assertEqual(block[0], 0)
        self.assertEqual(block[-1], 1)
        self.assertEqual(set(block[normal]), {0, 1})

    def test_episodes_need_enough_consecutive_alarm_rows(self):
        alarm = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1], dtype=bool)
        ids = np.arange(100, 111)
        self.assertEqual(care.alarm_episodes(alarm, ids, episode_rows=3), [(103, 105), (107, 110)])

    def test_detection_needs_overlap_with_event_window_and_reports_lead(self):
        ids = np.arange(0, 400)
        smoothed = np.full(400, 0.1)
        smoothed[150:300] = 2.0
        status = np.zeros(400, dtype=int)
        event = {"start_id": 200, "end_id": 350}
        outcome = care.dataset_outcome(smoothed, ids, status, 1.0, event)
        self.assertTrue(outcome["detected"])
        self.assertAlmostEqual(outcome["lead_hours"], 50 * 10 / 60)
        early = care.dataset_outcome(smoothed, ids, status, 1.0, {"start_id": 320, "end_id": 380})
        self.assertFalse(early["detected"])
        self.assertTrue(early["any_episode"])

    def test_ratio_and_verdict_follow_the_fixed_rule(self):
        self.assertTrue(care.ratio_ok(0.1, 0.0))
        self.assertFalse(care.ratio_ok(0.0, 0.0))
        self.assertFalse(care.ratio_ok(0.4, 0.1))
        self.assertEqual(care.verdict(0.9, 0.7, 0.1, 0.3, 0.01), "positive_evidence")
        self.assertEqual(care.verdict(0.9, 0.7, 0.3, 0.3, 0.01), "inconclusive")
        self.assertEqual(care.verdict(0.6, 0.7, 0.1, 0.3, 0.01), "no_skill")
        self.assertEqual(care.verdict(0.9, 0.1, 0.2, 0.3, 0.01), "no_skill")


if __name__ == "__main__":
    unittest.main()
