import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_nasa_classification.py"
sys.path.insert(0, str(SCRIPT.parent))
spec = importlib.util.spec_from_file_location("benchmark_nasa_classification", SCRIPT)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class TestNasaClassificationBenchmark(unittest.TestCase):
    def test_cmapss_labels_grouped_validation_and_official_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = np.array([[unit, cycle, *([unit + cycle] * 24)]
                              for unit in range(1, 11) for cycle in range(1, 11)])
            test = np.array([[unit, cycle, *([unit + cycle] * 24)]
                             for unit in (1, 2) for cycle in range(1, 5)])
            np.savetxt(root / "train_FD001.txt", train)
            np.savetxt(root / "test_FD001.txt", test)
            np.savetxt(root / "RUL_FD001.txt", [3, 20])
            samples, metadata = benchmark.load_cmapss(root, 5, 42)
            groups = {
                split: {row["asset"] for row in samples if row["split"] == split}
                for split in ("train", "validation", "test")
            }
            self.assertFalse(groups["train"] & groups["validation"])
            self.assertEqual(len(groups["validation"]), 2)
            validation = [row for row in samples if row["split"] == "validation"]
            self.assertEqual(len(validation), 2)
            self.assertTrue(all(row["rul"] == 10 - row["time"] for row in validation))
            self.assertTrue(all(row["time"] < 10 for row in samples if row["split"] == "train"))
            official = [row for row in samples if row["split"] == "test"]
            self.assertEqual([row["rul"] for row in official], [3, 20])
            self.assertEqual([row["label"] for row in official], [1, 0])
            self.assertEqual([row["time"] for row in official], [4, 4])
            self.assertEqual(len(metadata["inputs_sha256"]), 3)

            np.savetxt(root / "RUL_FD001.txt", [3])
            with self.assertRaisesRegex(ValueError, "one positive integer"):
                benchmark.load_cmapss(root, 5, 42)

    def test_ims_partitions_are_chronological_and_bearing_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def save(path, series):
                failed = {"1st_test": {3, 4}, "2nd_test": {1}, "3rd_test": {3}}
                rows = [(f"{name}_bearing_{bearing}", f"2004-01-{day:02d} 00:00:0{step}",
                         int(bearing in failed[name] and step == 3))
                        for name, day in series.items() for bearing in range(1, 5)
                        for step in range(4)]
                assets = np.array([row[0] for row in rows])
                timestamps = np.array([row[1] for row in rows])
                labels = np.array([row[2] for row in rows])
                np.savez(path, features=np.ones((len(labels), 6)), labels=labels,
                         bearing_ids=assets, timestamps=timestamps)

            save(root / "ims_train_features.npz", {"1st_test": 1, "3rd_test": 3})
            save(root / "ims_test_features.npz", {"2nd_test": 2})
            samples, _ = benchmark.load_ims(root)
            groups = benchmark.validate_groups(samples)
            self.assertEqual(groups["train"], [f"1st_test_bearing_{i}" for i in range(1, 5)])
            self.assertEqual(groups["validation"], [f"2nd_test_bearing_{i}" for i in range(1, 5)])
            self.assertEqual(groups["test"], [f"3rd_test_bearing_{i}" for i in range(1, 5)])
            path = root / "ims_test_features.npz"
            with np.load(path) as cache:
                arrays = {key: cache[key] for key in cache.files}
            arrays["labels"][0] = 1
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "proxy labels"):
                benchmark.load_ims(root)
            save(root / "ims_test_features.npz", {"2nd_test": 4})
            with self.assertRaisesRegex(ValueError, "chronologically"):
                benchmark.load_ims(root)

    def test_evaluation_uses_validation_threshold_and_preserves_test_labels(self) -> None:
        samples = []
        for split, scores, labels in (
            ("train", [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]),
            ("validation", [0.2, 0.8], [0, 1]),
            ("test", [0.4, 0.7], [0, 1]),
        ):
            for index, (score, label) in enumerate(zip(scores, labels)):
                samples.append({"asset": split, "time": index, "split": split,
                                "rul": None, "label": label, "features": [score]})

        def fake_scores(name, X_train, y_train, X_eval, seed):
            return X_eval[:, 0], 0.0, 0.0

        with tempfile.TemporaryDirectory() as directory, patch.object(
            benchmark, "model_scores", side_effect=fake_scores
        ):
            output = Path(directory) / "control"
            report = benchmark.evaluate(samples, {"dataset": "fixture"}, output, 42, True)
            self.assertEqual(report["models"]["decision_tree"]["threshold"], 0.8)
            self.assertEqual(report["models"]["decision_tree"]["results"]["test"]["f1"], 0.0)
            with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            for row, sample in zip(rows, samples):
                self.assertEqual(int(row["label"]), sample["label"])
                if row["split"] != "train":
                    self.assertEqual(row["training_label"], "")
            self.assertEqual(sum(int(row["training_label"]) for row in rows
                                 if row["split"] == "train"), 2)


if __name__ == "__main__":
    unittest.main()
