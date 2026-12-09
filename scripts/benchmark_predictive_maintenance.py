"""Reproducible synthetic failure-classification benchmark."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml_core_loader import ML_PROJECT_ROOT, load_ml_core


ml = load_ml_core()
ASSETS = 12
CYCLES = 5
CYCLE_LENGTH = 64
WINDOW = 5
HORIZON = 4
DATASETS = ("gradual", "regime_shift")
MODELS = {
    "constant": {},
    "decision_tree": {"max_depth": 4, "min_samples_leaf": 4},
    "random_forest": {
        "n_estimators": 24,
        "max_depth": 6,
        "min_samples_leaf": 4,
        "n_jobs": 1,
    },
}


def generate_samples(seed, dataset="gradual"):
    """Generate independent run-to-failure cycles with asset-specific offsets."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown synthetic dataset: {dataset}")
    rng = np.random.default_rng(seed)
    samples = []
    for asset in range(ASSETS):
        offset = rng.normal(0.0, 0.25)
        for cycle in range(CYCLES):
            scale = rng.uniform(0.8, 1.2)
            progress = np.arange(CYCLE_LENGTH) / (CYCLE_LENGTH - 1)
            if dataset == "gradual":
                signal = offset + scale * np.maximum(progress - 0.65, 0) ** 2 * 4
                signal += rng.normal(0.0, 0.13, CYCLE_LENGTH)
            else:
                regime = np.where((np.arange(CYCLE_LENGTH) // 12 + cycle) % 2, 0.65, -0.25)
                onset = rng.uniform(0.45, 0.70)
                degradation = scale * np.maximum(progress - onset, 0) ** 1.5 * 3
                noise = rng.normal(0.0, 0.24, CYCLE_LENGTH)
                spikes = (rng.random(CYCLE_LENGTH) < 0.06) * rng.normal(0.85, 0.2, CYCLE_LENGTH)
                signal = offset + regime + degradation + noise + spikes
            start = cycle * CYCLE_LENGTH
            failure = start + CYCLE_LENGTH - 1
            for step in range(WINDOW - 1, CYCLE_LENGTH - 1):
                timestamp = start + step
                window = signal[step - WINDOW + 1 : step + 1]
                samples.append(
                    {
                        "asset": asset,
                        "cycle": cycle,
                        "window_start": timestamp - WINDOW + 1,
                        "prediction_time": timestamp,
                        "target_end": min(timestamp + HORIZON, failure),
                        "failure_time": failure,
                        "label_available": min(timestamp + HORIZON, failure),
                        "label": int(failure <= timestamp + HORIZON),
                        "mean": float(np.mean(window)),
                        "slope": float(window[-1] - window[0]),
                    }
                )
    return samples


def assign_splits(samples, scenario, seed, train_cycles=3):
    if not 1 <= train_cycles <= CYCLES - 2:
        raise ValueError("train_cycles must leave one validation and one test cycle")

    def time_split(cycle):
        if cycle < train_cycles:
            return "train"
        if cycle == train_cycles:
            return "validation"
        if cycle == train_cycles + 1:
            return "test"
        return "excluded"

    if scenario == "observed_assets":
        return [time_split(row["cycle"]) for row in samples]
    if scenario == "unseen_assets":
        assets = np.random.default_rng(seed).permutation(ASSETS)
        groups = {
            int(asset): split
            for split, group in (("train", assets[:8]),
                                 ("validation", assets[8:10]),
                                 ("test", assets[10:]))
            for asset in group
        }
        return [
            groups[row["asset"]]
            if groups[row["asset"]] == time_split(row["cycle"])
            else "excluded"
            for row in samples
        ]
    raise ValueError(f"Unknown scenario: {scenario}")


def validate_splits(samples, splits, scenario, train_cycles):
    """Reject inconsistent temporal intervals, events, or asset assignments."""
    if len(samples) != len(splits) or not samples:
        raise ValueError("Samples and split assignments must have the same nonzero length")
    if scenario not in ("observed_assets", "unseen_assets"):
        raise ValueError(f"Unknown scenario: {scenario}")
    if not 1 <= train_cycles <= CYCLES - 2:
        raise ValueError("Invalid training cutoff")
    assets = {name: set() for name in ("train", "validation", "test")}
    events = {}
    seen = set()
    for row, split in zip(samples, splits):
        if split not in (*assets, "excluded"):
            raise ValueError(f"Unknown split: {split}")
        asset, cycle = row["asset"], row["cycle"]
        event = (asset, cycle)
        observation = (asset, row["prediction_time"])
        start = cycle * CYCLE_LENGTH
        failure = start + CYCLE_LENGTH - 1
        prediction = row["prediction_time"]
        target_end = min(prediction + HORIZON, failure)
        if (not 0 <= asset < ASSETS or not 0 <= cycle < CYCLES
                or observation in seen
                or not start + WINDOW - 1 <= prediction < failure
                or row["window_start"] != prediction - WINDOW + 1
                or row["failure_time"] != failure
                or row["target_end"] != target_end
                or row["label_available"] != target_end
                or row["label"] != int(failure <= prediction + HORIZON)):
            raise ValueError(f"Invalid or duplicate sample interval: {observation}")
        seen.add(observation)
        if split == "excluded":
            continue
        assets[split].add(asset)
        if event in events and events[event] != split:
            raise ValueError(f"Failure event crosses splits: {event}")
        events[event] = split
        if split == "train" and row["label_available"] >= train_cycles * CYCLE_LENGTH:
            raise ValueError("Training label is unavailable at the training cutoff")
        if split == "validation" and (
            row["window_start"] < train_cycles * CYCLE_LENGTH
            or row["label_available"] >= (train_cycles + 1) * CYCLE_LENGTH
        ):
            raise ValueError("Validation interval crosses a cutoff")
        if split == "test" and row["window_start"] < (train_cycles + 1) * CYCLE_LENGTH:
            raise ValueError("Test interval crosses the selection cutoff")
    if any(not group for group in assets.values()):
        raise ValueError("Train, validation and test must all contain samples")
    if scenario == "unseen_assets":
        if (assets["train"] & assets["validation"] or assets["train"] & assets["test"]
                or assets["validation"] & assets["test"]):
            raise ValueError("Unseen-asset splits share assets")
    elif not (assets["validation"] | assets["test"]) <= assets["train"]:
        raise ValueError("Observed assets require training history")


def training_labels(samples, splits, seed, shuffle):
    labels = np.array([row["label"] for row in samples], dtype=float)
    if shuffle:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 4099]))
        groups = {}
        for index, (row, split) in enumerate(zip(samples, splits)):
            if split == "train":
                groups.setdefault((row["asset"], row["cycle"]), []).append(index)
        for indices in groups.values():
            labels[indices] = rng.permutation(labels[indices])
    return labels


def classification_metrics(labels, scores, threshold):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.size == 0 or labels.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be nonempty matching vectors")
    if (not np.all(np.isin(labels, [0, 1])) or not np.all(np.isfinite(scores))
            or not np.isfinite(threshold)):
        raise ValueError("Labels must be binary; scores and threshold must be finite")
    predictions = scores >= threshold
    tp = int(np.sum(predictions & (labels == 1)))
    fp = int(np.sum(predictions & (labels == 0)))
    fn = int(np.sum(~predictions & (labels == 1)))
    tn = int(np.sum(~predictions & (labels == 0)))
    positives = tp + fn
    negatives = tn + fp
    undefined = {}

    def ratio(name, numerator, denominator):
        if denominator == 0:
            undefined[name] = "zero denominator"
            return None
        return numerator / denominator

    precision = ratio("precision", tp, tp + fp)
    recall = ratio("recall", tp, positives)
    f1 = ratio("f1", 2 * tp, 2 * tp + fp + fn)
    curve = []
    average_precision = None
    if not positives or not negatives:
        undefined["average_precision"] = "both classes are required"
    else:
        order = np.argsort(-scores, kind="stable")
        sorted_scores = scores[order]
        sorted_labels = labels[order]
        cumulative_positive = np.cumsum(sorted_labels)
        group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
        previous_recall = 0.0
        average_precision = 0.0
        for end in group_ends:
            point_recall = float(cumulative_positive[end] / positives)
            point_precision = float(cumulative_positive[end] / (end + 1))
            average_precision += (point_recall - previous_recall) * point_precision
            curve.append(
                {
                    "threshold": float(sorted_scores[end]),
                    "precision": point_precision,
                    "recall": point_recall,
                }
            )
            previous_recall = point_recall
    return {
        "samples": int(labels.size),
        "positive": positives,
        "negative": negatives,
        "prevalence": positives / labels.size,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "average_precision": average_precision,
        "pr_curve": curve,
        "undefined": undefined,
    }


def select_threshold(labels, scores):
    """Maximize validation F1; prefer the highest threshold when tied."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Validation labels and finite scores must be matching vectors")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Validation must contain both classes to select a threshold")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    true_positives = np.cumsum(sorted_labels)[group_ends]
    f1 = 2 * true_positives / (group_ends + 1 + np.sum(labels))
    return float(sorted_scores[group_ends[np.argmax(f1)]])


def model_scores(name, X_train, y_train, X_eval, seed):
    if name == "constant":
        start = time.perf_counter()
        probability = float(np.mean(y_train))
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        scores = np.full(len(X_eval), probability)
    else:
        options = dict(MODELS[name], random_state=seed)
        model = (ml.DecisionTreeClassifier(**options) if name == "decision_tree"
                 else ml.RandomForestClassifier(**options))
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        positive = np.flatnonzero(np.asarray(model.classes_) == 1)
        if len(positive) != 1:
            raise ValueError(f"{name}: training must contain the positive class")
        start = time.perf_counter()
        scores = model.predict_proba(X_eval)[:, positive[0]]
    inference_seconds = time.perf_counter() - start
    return scores, fit_seconds, inference_seconds


def git_output(*args, repository=ROOT):
    return subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def engine_metadata():
    if not (ML_PROJECT_ROOT / ".git").exists():
        return {"status": "sibling engine Git repository not available"}
    return {
        "status": "sibling repository; may not match the loaded binding",
        "revision": git_output("rev-parse", "HEAD", repository=ML_PROJECT_ROOT),
        "git_status": git_output("status", "--short", repository=ML_PROJECT_ROOT),
    }


def build_metadata(binding):
    cache = binding.parent.parent / "CMakeCache.txt"
    if not cache.is_file():
        return {"status": "CMake cache not found beside binding build", "options": None}
    names = {
        "CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CXX_FLAGS_DEBUG",
        "BUILD_SHARED_LIBS", "BUILD_PYTHON_BINDINGS", "USE_OPENMP", "USE_PCH",
    }
    options = {}
    for line in cache.read_text(encoding="utf-8").splitlines():
        if "=" not in line or ":" not in line:
            continue
        key, value = line.split("=", 1)
        name = key.split(":", 1)[0]
        if name in names:
            options[name] = value
    return {
        "status": "current CMake cache; may not match the compiled binary",
        "cache_path": str(cache),
        "options": options,
    }


def run_benchmark(output_dir, seed, train_cycles=3, shuffle_training_labels=False,
                  dataset="gradual"):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown synthetic dataset: {dataset}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    samples = generate_samples(seed, dataset)
    fields = list(samples[0])
    X = np.array([[row["mean"], row["slope"]] for row in samples])
    y = np.array([row["label"] for row in samples], dtype=float)
    binding = Path(ml.__file__).resolve()
    report = {
        "scope": "synthetic failure classification; not industrial validation",
        "dataset": dataset,
        "seed": seed,
        "train_cycles": train_cycles,
        "training_labels": (
            "shuffled within each training asset-cycle using SeedSequence([seed, 4099])"
            if shuffle_training_labels else "original"
        ),
        "generator": {
            "assets": ASSETS, "cycles_per_asset": CYCLES,
            "cycle_length": CYCLE_LENGTH, "window": WINDOW, "horizon": HORIZON,
            "generator_source": "scripts/benchmark_predictive_maintenance.py",
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "samples_sha256": hashlib.sha256(
                json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "failure": "last step of each independent cycle",
            "target": "failure in (prediction_time, prediction_time + horizon]",
            "label_availability": "horizon end or observed failure, whichever is earlier",
            "excluded_windows": "first four steps lack history; failure step is not a prediction",
        },
        "split_rules": {
            "observed_assets": "all assets: earlier cycles train, next validation, next test",
            "unseen_assets": "seeded 8/2/2 asset groups; earlier cycles train, next validation, next test; other cycles excluded",
            "intervals": "inclusive feature bounds, target interval (prediction_time, target_end]",
            "purge": "windows and targets are restricted to a cycle; failure events do not cross splits",
            "cutoffs": {"train_before": train_cycles * CYCLE_LENGTH,
                        "validation_before": (train_cycles + 1) * CYCLE_LENGTH},
        },
        "features": ["mean", "slope"],
        "preprocessing": "none; features use only the current five-step window",
        "selection": "maximum validation F1; highest score threshold on ties",
        "models": MODELS,
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"),
            "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(),
            "python": sys.version,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "binding_path": str(binding),
            "binding_sha256": hashlib.sha256(binding.read_bytes()).hexdigest(),
            "build": build_metadata(binding),
        },
        "scenarios": {},
    }
    for scenario in ("observed_assets", "unseen_assets"):
        splits = assign_splits(samples, scenario, seed, train_cycles)
        validate_splits(samples, splits, scenario, train_cycles)
        split_array = np.array(splits)
        train = split_array == "train"
        fit_y = training_labels(samples, splits, seed, shuffle_training_labels)
        evaluation = (split_array == "validation") | (split_array == "test")
        eval_indices = np.flatnonzero(evaluation)
        eval_assets = np.array([samples[i]["asset"] for i in eval_indices])
        scenario_report = {
            "asset_ids": {
                split: sorted({row["asset"] for row, assigned in zip(samples, splits)
                               if assigned == split})
                for split in ("train", "validation", "test")
            },
            "excluded_samples": int(np.sum(split_array == "excluded")),
            "training_samples": int(np.sum(train)),
            "training_positives": int(np.sum(y[train])),
            "models": {},
        }
        prediction_rows = {int(i): {} for i in eval_indices}
        for name in MODELS:
            scores, fit_seconds, inference_seconds = model_scores(
                name, X[train], fit_y[train], X[evaluation], seed
            )
            eval_splits = split_array[evaluation]
            eval_y = y[evaluation]
            validation = eval_splits == "validation"
            threshold = select_threshold(eval_y[validation], scores[validation])
            results = {}
            for split in ("validation", "test"):
                mask = eval_splits == split
                results[split] = classification_metrics(eval_y[mask], scores[mask], threshold)
                results[split]["per_asset"] = {
                    str(asset): classification_metrics(
                        eval_y[mask & (eval_assets == asset)],
                        scores[mask & (eval_assets == asset)],
                        threshold,
                    )
                    for asset in scenario_report["asset_ids"][split]
                }
            for index, score in zip(eval_indices, scores):
                prediction_rows[int(index)][f"{name}_score"] = float(score)
                prediction_rows[int(index)][f"{name}_prediction"] = int(score >= threshold)
            scenario_report["models"][name] = {
                "threshold": threshold,
                "fit_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "inference_batch_size": int(np.sum(evaluation)),
                "timing_scope": (
                    "single fit and one batched score computation; "
                    "no warm-up or repetitions"
                ),
                "results": results,
            }
        with (output_dir / f"{scenario}.csv").open("x", newline="", encoding="utf-8") as file:
            score_fields = [item for name in MODELS for item in
                            (f"{name}_score", f"{name}_prediction")]
            writer = csv.DictWriter(file, fieldnames=fields + ["split", "training_label"] + score_fields)
            writer.writeheader()
            for index, (row, split) in enumerate(zip(samples, splits)):
                writer.writerow({
                    **row, "split": split,
                    "training_label": int(fit_y[index]) if split == "train" else "",
                    **prediction_rows.get(index, {}),
                })
        report["scenarios"][scenario] = scenario_report
    with (output_dir / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return report


def run_repeated_benchmark(output_dir, seeds, dataset="gradual"):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    if dataset not in DATASETS:
        raise ValueError(f"Unknown synthetic dataset: {dataset}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "seeds": seeds,
        "dataset": dataset,
        "training_cycles": [2, 3],
        "description": (
            "Paired original and training-label permutation runs; "
            "seed changes data, model RNG and unseen-asset grouping. "
            "Splits overlap and are not independent confidence samples."
        ),
        "results": {},
    }
    for train_cycles in (2, 3):
        runs = {}
        for seed in seeds:
            base = output_dir / f"train-cycles-{train_cycles}" / f"seed-{seed}"
            runs[seed] = {
                condition: run_benchmark(
                    base / condition, seed, train_cycles=train_cycles,
                    shuffle_training_labels=(condition == "shuffled"),
                    dataset=dataset,
                )
                for condition in ("original", "shuffled")
            }
        cutoff_summary = {}
        for scenario in ("observed_assets", "unseen_assets"):
            cutoff_summary[scenario] = {}
            for name in MODELS:
                metrics_summary = {}
                for metric in ("precision", "recall", "f1", "average_precision"):
                    per_seed = []
                    for seed in seeds:
                        values = {
                            condition: runs[seed][condition]["scenarios"][scenario]
                            ["models"][name]["results"]["test"][metric]
                            for condition in ("original", "shuffled")
                        }
                        delta = (values["original"] - values["shuffled"]
                                 if all(value is not None for value in values.values())
                                 else None)
                        per_seed.append({"seed": seed, **values, "difference": delta})
                    aggregates = {}
                    for key in ("original", "shuffled", "difference"):
                        defined = [row[key] for row in per_seed if row[key] is not None]
                        aggregates[key] = {
                            "defined": len(defined),
                            "undefined": len(per_seed) - len(defined),
                            "mean": float(np.mean(defined)) if defined else None,
                            "min": float(min(defined)) if defined else None,
                            "max": float(max(defined)) if defined else None,
                        }
                    metrics_summary[metric] = {"per_seed": per_seed, "summary": aggregates}
                cutoff_summary[scenario][name] = metrics_summary
        summary["results"][str(train_cycles)] = cutoff_summary
    with (output_dir / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for CSV predictions and JSON report")
    parser.add_argument("--dataset", choices=DATASETS, default="gradual",
                        help="synthetic signal generator (default: gradual)")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=None, help="single-run seed (default: 42)")
    seeds.add_argument("--seeds", type=int, nargs="+",
                       help="paired repeated runs with original and shuffled training labels")
    args = parser.parse_args()
    if args.seeds is not None:
        run_repeated_benchmark(args.output_dir, args.seeds, dataset=args.dataset)
    else:
        run_benchmark(args.output_dir, 42 if args.seed is None else args.seed,
                      dataset=args.dataset)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
