import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_predictive_maintenance.py"
spec = importlib.util.spec_from_file_location("benchmark_predictive_maintenance", SCRIPT)
assert spec is not None and spec.loader is not None
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class TestPredictiveMaintenanceBenchmark(unittest.TestCase):
    def test_engine_repository_metadata_distinguishes_unavailable_and_present(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(benchmark, "ML_PROJECT_ROOT", root):
                self.assertEqual(benchmark.engine_metadata()["status"],
                                 "sibling engine Git repository not available")
                (root / ".git").mkdir()
                with patch.object(benchmark, "git_output", side_effect=["revision", "status"]) as git:
                    metadata = benchmark.engine_metadata()
                self.assertEqual(metadata["revision"], "revision")
                self.assertEqual(metadata["git_status"], "status")
                self.assertEqual(git.call_args_list[0].kwargs["repository"], root)

    def test_synthetic_datasets_are_distinct_and_reproducible(self) -> None:
        gradual = benchmark.generate_samples(42, "gradual")
        shifted = benchmark.generate_samples(42, "regime_shift")
        self.assertEqual(shifted, benchmark.generate_samples(42, "regime_shift"))
        self.assertNotEqual([row["mean"] for row in gradual],
                            [row["mean"] for row in shifted])
        self.assertEqual([row["label"] for row in gradual],
                         [row["label"] for row in shifted])
        with self.assertRaises(ValueError):
            benchmark.generate_samples(42, "unknown")

    def test_splits_respect_assets_cycles_and_label_availability(self) -> None:
        samples = benchmark.generate_samples(42)
        for scenario in ("observed_assets", "unseen_assets"):
            splits = benchmark.assign_splits(samples, scenario, 42)
            groups = {
                split: {row["asset"] for row, assigned in zip(samples, splits)
                        if assigned == split}
                for split in ("train", "validation", "test")
            }
            if scenario == "unseen_assets":
                self.assertFalse(groups["train"] & groups["validation"])
                self.assertFalse(groups["train"] & groups["test"])
                self.assertFalse(groups["validation"] & groups["test"])
            else:
                self.assertEqual(groups["train"], groups["test"])

            for row, split in zip(samples, splits):
                cycle_start = row["cycle"] * benchmark.CYCLE_LENGTH
                self.assertGreaterEqual(row["window_start"], cycle_start)
                self.assertLessEqual(row["target_end"], row["failure_time"])
                self.assertEqual(
                    row["label"],
                    int(row["failure_time"] <= row["prediction_time"] + benchmark.HORIZON),
                )
                if split == "train":
                    self.assertLess(row["label_available"], 192)
                elif split == "validation":
                    self.assertGreaterEqual(row["window_start"], 192)
                    self.assertLess(row["label_available"], 256)
                elif split == "test":
                    self.assertGreaterEqual(row["window_start"], 256)

    def test_average_precision_ties_and_undefined_metrics(self) -> None:
        labels = np.array([1, 0, 1])
        scores = np.array([0.9, 0.9, 0.1])
        result = benchmark.classification_metrics(labels, scores, 0.9)
        self.assertAlmostEqual(result["average_precision"], 7 / 12)
        self.assertEqual(result["confusion"], {"tp": 1, "fp": 1, "fn": 1, "tn": 0})
        self.assertEqual(benchmark.select_threshold(labels, scores), 0.1)
        empty_predictions = benchmark.classification_metrics([0, 0], [0.1, 0.2], 0.9)
        self.assertIsNone(empty_predictions["precision"])
        self.assertIsNone(empty_predictions["recall"])
        self.assertIsNone(empty_predictions["f1"])
        self.assertIsNone(empty_predictions["average_precision"])
        self.assertIn("average_precision", empty_predictions["undefined"])
        with self.assertRaises(ValueError):
            benchmark.select_threshold([0, 0], [0.1, 0.2])

    def test_threshold_matches_brute_force_with_ties(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(20):
            labels = np.r_[0, 1, rng.integers(0, 2, 48)]
            scores = rng.integers(0, 8, len(labels)).astype(float) / 8
            candidates = np.unique(scores)[::-1]
            f1 = [benchmark.classification_metrics(labels, scores, threshold)["f1"]
                  for threshold in candidates]
            self.assertEqual(benchmark.select_threshold(labels, scores),
                             candidates[np.argmax(f1)])

    def test_leakage_checks_reject_crossing_cutoffs_and_asset_groups(self) -> None:
        samples = benchmark.generate_samples(42)
        splits = benchmark.assign_splits(samples, "observed_assets", 42, train_cycles=2)
        benchmark.validate_splits(samples, splits, "observed_assets", 2)
        bad_splits = splits.copy()
        bad_splits[next(i for i, split in enumerate(splits) if split == "validation")] = "train"
        with self.assertRaisesRegex(ValueError, "training cutoff"):
            benchmark.validate_splits(samples, bad_splits, "observed_assets", 2)

        splits = benchmark.assign_splits(samples, "unseen_assets", 42, train_cycles=2)
        train_asset = next(row["asset"] for row, split in zip(samples, splits) if split == "train")
        test_index = next(i for i, (row, split) in enumerate(zip(samples, splits))
                          if row["asset"] == train_asset and row["cycle"] == 3
                          and split == "excluded")
        bad_splits = splits.copy()
        bad_splits[test_index] = "test"
        with self.assertRaisesRegex(ValueError, "share assets"):
            benchmark.validate_splits(samples, bad_splits, "unseen_assets", 2)

    def test_training_label_shuffle_preserves_each_cycle_and_evaluation_labels(self) -> None:
        samples = benchmark.generate_samples(42)
        splits = benchmark.assign_splits(samples, "unseen_assets", 42, train_cycles=2)
        original = benchmark.training_labels(samples, splits, 42, False)
        shuffled = benchmark.training_labels(samples, splits, 42, True)
        np.testing.assert_array_equal(
            shuffled, benchmark.training_labels(samples, splits, 42, True)
        )
        self.assertTrue(np.any(shuffled != original))
        groups = {}
        for index, (row, split) in enumerate(zip(samples, splits)):
            if split == "train":
                groups.setdefault((row["asset"], row["cycle"]), []).append(index)
            else:
                self.assertEqual(shuffled[index], original[index])
        for indices in groups.values():
            self.assertEqual(sum(shuffled[indices]), sum(original[indices]))

    def test_repeated_runs_report_paired_results(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "suite"
            summary = benchmark.run_repeated_benchmark(output, [42, 43], dataset="regime_shift")
            self.assertEqual(summary["seeds"], [42, 43])
            self.assertEqual(summary["dataset"], "regime_shift")
            for train_cycles in (2, 3):
                for seed in (42, 43):
                    base = output / f"train-cycles-{train_cycles}" / f"seed-{seed}"
                    original = json.loads((base / "original" / "report.json").read_text())
                    shuffled = json.loads((base / "shuffled" / "report.json").read_text())
                    self.assertEqual(original["dataset"], "regime_shift")
                    self.assertEqual(shuffled["dataset"], "regime_shift")
                    self.assertEqual(original["generator"]["samples_sha256"],
                                     shuffled["generator"]["samples_sha256"])
                    for scenario in ("observed_assets", "unseen_assets"):
                        result = summary["results"][str(train_cycles)][scenario]["random_forest"]["f1"]
                        pair = next(row for row in result["per_seed"] if row["seed"] == seed)
                        original_f1 = original["scenarios"][scenario]["models"]["random_forest"]["results"]["test"]["f1"]
                        shuffled_f1 = shuffled["scenarios"][scenario]["models"]["random_forest"]["results"]["test"]["f1"]
                        self.assertEqual(pair["original"], original_f1)
                        self.assertEqual(pair["shuffled"], shuffled_f1)
                        self.assertAlmostEqual(pair["difference"], original_f1 - shuffled_f1)
                        self.assertEqual(result["summary"]["difference"]["defined"], 2)
            self.assertTrue((output / "summary.json").is_file())
            with self.assertRaises(ValueError):
                benchmark.run_repeated_benchmark(Path(directory) / "duplicates", [42, 42])

    def test_run_saves_reproducible_predictions_and_validation_thresholds(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            report = benchmark.run_benchmark(first, 42)
            repeated = benchmark.run_benchmark(second, 42)
            self.assertEqual(report["generator"]["samples_sha256"],
                             repeated["generator"]["samples_sha256"])
            for scenario in ("observed_assets", "unseen_assets"):
                with (first / f"{scenario}.csv").open(newline="", encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual((first / f"{scenario}.csv").read_bytes(),
                                 (second / f"{scenario}.csv").read_bytes())
                for name, result in report["scenarios"][scenario]["models"].items():
                    validation = [row for row in rows if row["split"] == "validation"]
                    threshold = benchmark.select_threshold(
                        [int(row["label"]) for row in validation],
                        [float(row[f"{name}_score"]) for row in validation],
                    )
                    self.assertEqual(result["threshold"], threshold)
                    self.assertEqual(result["results"],
                                     repeated["scenarios"][scenario]["models"][name]["results"])
            with (first / "report.json").open(encoding="utf-8") as file:
                self.assertEqual(json.load(file)["seed"], 42)
            with self.assertRaises(FileExistsError):
                benchmark.run_benchmark(first, 42)


if __name__ == "__main__":
    unittest.main()
