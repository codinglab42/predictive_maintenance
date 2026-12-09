import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_nasa_robustness.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("evaluate_nasa_robustness", SCRIPT)
assert spec is not None and spec.loader is not None
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class TestNasaRobustness(unittest.TestCase):
    def test_warmup_is_excluded_and_baselines_do_not_use_future(self):
        samples = [
            {"asset": asset, "time": i, "label": int(i >= 3), "split": split,
             "features": [float(i), 5, 5, 5, 5, 5]}
            for asset, split in (("a", "train"), ("b", "test")) for i in range(5)
        ]
        raw, _ = analysis.prepare_ims(samples, False, warmup=2)
        normalized, baseline = analysis.prepare_ims(samples, True, warmup=2)
        self.assertEqual([(r["asset"], r["time"]) for r in raw],
                         [(r["asset"], r["time"]) for r in normalized])
        self.assertEqual(normalized[0]["features"], [3.0, 0, 0, 0, 0, 0])
        self.assertEqual(baseline["a"]["zero_std_features"], list(analysis.FEATURES[1:]))
        changed = [{**row, "features": [10000.0, *row["features"][1:]]}
                   if row["time"] == 4 else row for row in samples]
        changed_normalized, changed_baseline = analysis.prepare_ims(changed, True, warmup=2)
        self.assertEqual(baseline, changed_baseline)
        self.assertEqual(normalized[0], changed_normalized[0])

    def test_raw_cache_comparison_covers_each_bearing_and_detects_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = []
            for series in analysis.SERIES:
                folder = root / series
                folder.mkdir()
                columns = 8 if series == "1st_test" else 4
                signal = np.column_stack([np.array([-2.0, 1.0, 3.0]) + i
                                          for i in range(columns)])
                for day in (1, 2, 3):
                    np.savetxt(folder / f"2004.01.0{day}.00.00.00", signal)
                    for bearing in range(1, 5):
                        selected = (signal[:, (bearing - 1) * 2:bearing * 2]
                                    if columns == 8 else signal[:, bearing - 1:bearing])
                        features = np.mean([analysis.channel_features(selected[:, i])
                                            for i in range(selected.shape[1])], axis=0)
                        samples.append({"asset": f"{series}_bearing_{bearing}",
                                        "time": f"2004-01-0{day} 00:00:00",
                                        "features": features.tolist()})
            checks = analysis.check_raw_samples(samples, root)
            self.assertEqual(len(checks), 36)
            self.assertTrue(all(item["matches"] for item in checks))
            samples[0]["features"][0] += 1
            self.assertFalse(all(item["matches"] for item in analysis.check_raw_samples(samples, root)))
            (root / "2nd_test" / "2004.01.01.00.00.00").unlink()
            with self.assertRaisesRegex(ValueError, "timestamp sets differ"):
                analysis.check_raw_samples(samples, root)

    def test_proxy_episode_counts_only_start_and_not_crossing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "asset", "time", "split", "label", "forest_prediction", "forest_score"])
                writer.writeheader()
                for i, (label, prediction) in enumerate([(0, 1), (1, 1), (1, 0), (1, 1)]):
                    writer.writerow({"asset": "a", "time": i, "split": "test",
                                     "label": label, "forest_prediction": prediction,
                                     "forest_score": prediction})
            result = analysis.proxy_episodes(path, ["forest"])
            self.assertEqual(result["a"]["forest"]["episode_starts_in_proxy_negative"], 1)
            self.assertEqual(result["a"]["forest"]["episode_starts_in_proxy_positive"], 1)


if __name__ == "__main__":
    unittest.main()
