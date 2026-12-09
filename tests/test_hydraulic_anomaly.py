import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("hydraulic", SCRIPTS / "benchmark_hydraulic_anomaly.py")
hyd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hyd)


class TestHydraulicAnomaly(unittest.TestCase):
    def test_auc_handles_ties_and_order(self):
        self.assertEqual(hyd.auc([1, 2, 3], [4, 5]), 1.0)
        self.assertEqual(hyd.auc([4, 5], [1, 2]), 0.0)
        self.assertEqual(hyd.auc([1, 1], [1, 1]), 0.5)

    def test_cycle_features_follow_sensor_order(self):
        cycles = [np.array([[1.0, 3.0], [2.0, 2.0]]) * (i + 1) for i in range(len(hyd.SENSORS))]
        features = hyd.cycle_features(cycles)
        self.assertEqual(features.shape, (2, len(hyd.feature_names())))
        np.testing.assert_allclose(features[0, :4], [2.0, 1.0, 1.0, 3.0])
        np.testing.assert_allclose(features[1, 4:8], [4.0, 0.0, 4.0, 4.0])

    def test_group_split_never_shares_a_group_and_keeps_both_classes(self):
        group_ids = np.arange(20)
        anomalous = {g: g >= 6 for g in group_ids}
        for seed in range(5):
            assignment = hyd.split_groups(group_ids, anomalous, seed)
            self.assertEqual(set(assignment), set(range(20)))
            for flag in (False, True):
                parts = {assignment[g] for g in group_ids if anomalous[g] == flag}
                self.assertEqual(parts, {"train", "validation", "test"})

    def test_conditions_define_groups(self):
        profile = np.array([[100, 100, 0, 130], [100, 100, 0, 130], [20, 100, 0, 130]])
        groups = hyd.condition_groups(profile)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_out_of_fold_scores_cover_only_pooled_cycles_and_hold_out_groups(self):
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(12), 5)
        features = rng.normal(size=(60, 4))
        pooled = groups < 10
        scores = hyd.out_of_fold_scores(features, groups, pooled, seed=1)
        for values in scores.values():
            self.assertFalse(np.isnan(values[pooled]).any())
            self.assertTrue(np.isnan(values[~pooled]).all())

    def test_verdict_follows_the_fixed_rule(self):
        self.assertEqual(hyd.verdict([0.9, 0.85], [0.05, 0.1]), "detected")
        self.assertEqual(hyd.verdict([0.9, 0.85], [0.05, 0.2]), "inconclusive")
        self.assertEqual(hyd.verdict([0.6, 0.62], [0.05, 0.05]), "no_separation")


if __name__ == "__main__":
    unittest.main()
