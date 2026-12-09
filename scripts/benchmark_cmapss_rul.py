"""Exploratory C-MAPSS FD001 remaining useful life regression."""

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from benchmark_nasa_classification import file_hash, load_cmapss
from benchmark_predictive_maintenance import build_metadata, engine_metadata, git_output, ml


MODELS = {
    "constant": {},
    "decision_tree": {"max_depth": 4, "min_samples_leaf": 4},
    "random_forest": {"n_estimators": 24, "max_depth": 6,
                      "min_samples_leaf": 4, "n_jobs": 1},
}


def regression_metrics(target, prediction):
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if (target.ndim != 1 or not target.size or target.shape != prediction.shape
            or not np.isfinite(target).all() or not np.isfinite(prediction).all()):
        raise ValueError("Targets and predictions must be nonempty matching finite vectors")
    error = prediction - target
    over, under = error[error > 0], -error[error < 0]
    return {
        "samples": len(target),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mean_signed_error": float(np.mean(error)),
        "overestimated": len(over), "underestimated": len(under),
        "exact": int(np.sum(error == 0)),
        "mean_overestimation": float(np.mean(over)) if len(over) else None,
        "mean_underestimation": float(np.mean(under)) if len(under) else None,
    }


def rul_band_metrics(target, prediction):
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if (target.ndim != 1 or not target.size or target.shape != prediction.shape
            or not np.isfinite(target).all() or not np.isfinite(prediction).all()
            or np.any(target <= 0)):
        raise ValueError("RUL targets must be positive and match finite predictions")
    bands = {}
    for name, lower, upper in (("1-30", 0, 30), ("31-60", 30, 60),
                               ("61-90", 60, 90), ("91+", 90, np.inf)):
        selected = (target > lower) & (target <= upper)
        bands[name] = (
            regression_metrics(target[selected], prediction[selected]) if selected.any()
            else {"samples": 0, "undefined": "no observations in this RUL band"}
        )
    return bands


def evaluate(samples, metadata, output_dir, seed):
    splits = np.array([row["split"] for row in samples])
    assets = {split: {row["asset"] for row in samples if row["split"] == split}
              for split in ("train", "validation", "test")}
    if (any(not group for group in assets.values())
            or assets["train"] & assets["validation"]
            or assets["train"] & assets["test"]
            or assets["validation"] & assets["test"]):
        raise ValueError("RUL partitions must contain disjoint engine groups")
    output_dir.mkdir(parents=True, exist_ok=False)
    X = np.asarray([row["features"] for row in samples], dtype=float)
    y = np.asarray([row["rul"] for row in samples], dtype=float)
    train, evaluation = splits == "train", splits != "train"
    eval_indices = np.flatnonzero(evaluation)
    binding = Path(ml.__file__).resolve()
    report = {
        **metadata,
        "target": "uncapped remaining cycles to failure; positive before failure",
        "seed": seed,
        "preprocessing": "none",
        "selection": "fixed model settings; no tuning or selection on the test",
        "model_options": MODELS,
        "asset_ids": {split: sorted(group) for split, group in assets.items()},
        "training_samples": int(np.sum(train)),
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"),
            "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(),
            "script_sha256": file_hash(Path(__file__)),
            "loader_sha256": file_hash(Path(__file__).with_name("benchmark_nasa_classification.py")),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "binding_sha256": file_hash(binding), "binding_path": str(binding),
            "build": build_metadata(binding),
        },
        "models": {},
    }
    predictions = {}
    for name, options in MODELS.items():
        start = time.perf_counter()
        if name == "constant":
            model = float(np.mean(y[train]))
        else:
            constructor = ml.DecisionTreeRegressor if name == "decision_tree" else ml.RandomForestRegressor
            model = constructor(**options, random_state=seed)
            model.fit(X[train], y[train])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        result = (np.full(len(eval_indices), model) if name == "constant"
                  else np.asarray(model.predict(X[evaluation]), dtype=float))
        inference_seconds = time.perf_counter() - start
        if result.shape != (len(eval_indices),) or not np.isfinite(result).all():
            raise ValueError(f"{name} returned invalid RUL predictions")
        predictions[name] = dict(zip(eval_indices, result))
        metrics = {}
        for split in ("validation", "test"):
            mask = splits[evaluation] == split
            metrics[split] = regression_metrics(y[evaluation][mask], result[mask])
            metrics[split]["by_rul_band"] = rul_band_metrics(y[evaluation][mask], result[mask])
        report["models"][name] = {
            "results": metrics, "fit_seconds": fit_seconds,
            "inference_seconds": inference_seconds, "inference_batch_size": len(eval_indices),
            "timing_scope": "single fit and batched inference without warm-up or repetitions",
        }
    with (output_dir / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["asset", "time", "split", "rul", *MODELS])
        writer.writeheader()
        for index, row in enumerate(samples):
            record = {key: row[key] for key in ("asset", "time", "split", "rul")}
            if index in predictions["constant"]:
                record.update({name: predictions[name][index] for name in MODELS})
            writer.writerow(record)
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def run(data_dir, output_dir, seeds):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = {"seeds": seeds, "models": {}, "limitations": [
        "Exploratory only: the official test was previously inspected and is reused across seeds.",
        "Validation prefixes use offline failure times and an artificial RUL distribution.",
        "The training target weights all observed training cycles, not each engine equally.",
        "C-MAPSS engines have no shared calendar; training failures are assumed observed.",
    ]}
    runs = []
    for seed in seeds:
        samples, metadata = load_cmapss(Path(data_dir), 30, seed)
        runs.append(evaluate(samples, metadata, output_dir / f"seed-{seed}", seed))
    for name in MODELS:
        per_seed = [{"seed": seed, **run["models"][name]["results"]["test"]}
                    for seed, run in zip(seeds, runs)]
        summary["models"][name] = {
            "per_seed": per_seed,
            **{metric: {"mean": float(np.mean([row[metric] for row in per_seed])),
                        "min": float(min(row[metric] for row in per_seed)),
                        "max": float(max(row[metric] for row in per_seed))}
               for metric in ("mae", "rmse")},
        }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.seeds)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
