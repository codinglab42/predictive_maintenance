"""Exploratory C-MAPSS and IMS classification with held-out assets."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from benchmark_predictive_maintenance import (
    MODELS,
    build_metadata,
    classification_metrics,
    engine_metadata,
    git_output,
    ml,
    model_scores,
    select_threshold,
)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_cmapss_matrix(path):
    rows = np.loadtxt(path, dtype=float, ndmin=2)
    if rows.shape[1] != 26 or not np.isfinite(rows).all():
        raise ValueError(f"{path}: expected 26 finite columns")
    if np.any(rows[:, :2] < 1) or not np.equal(rows[:, :2], np.floor(rows[:, :2])).all():
        raise ValueError(f"{path}: unit and cycle must be positive integers")
    ids = rows[:, 0].astype(int)
    units = np.unique(ids)
    if not np.array_equal(units, np.arange(1, len(units) + 1)):
        raise ValueError(f"{path}: expected contiguous one-based unit IDs")
    trajectories = {}
    for unit in units:
        trajectory = rows[ids == unit]
        if not np.array_equal(trajectory[:, 1], np.arange(1, len(trajectory) + 1)):
            raise ValueError(f"{path}: unit {unit} has missing or unordered cycles")
        trajectories[int(unit)] = trajectory
    return trajectories


def load_cmapss(data_dir, horizon, seed):
    if horizon < 1:
        raise ValueError("C-MAPSS horizon must be at least one cycle")
    paths = [data_dir / name for name in
             ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")]
    train_units = read_cmapss_matrix(paths[0])
    test_units = read_cmapss_matrix(paths[1])
    test_rul = np.loadtxt(paths[2], dtype=float, ndmin=1)
    if (test_rul.ndim != 1 or len(test_rul) != len(test_units)
            or not np.isfinite(test_rul).all() or np.any(test_rul <= 0)
            or not np.equal(test_rul, np.floor(test_rul)).all()):
        raise ValueError("FD001 test RUL must contain one positive integer per test unit")
    if len(train_units) < 10:
        raise ValueError("FD001 requires at least ten training units for grouped validation")
    rng = np.random.default_rng(seed)
    unit_ids = np.array(sorted(train_units))
    validation_ids = set(rng.permutation(unit_ids)[:len(unit_ids) // 5].tolist())
    samples = []
    for unit, trajectory in train_units.items():
        final_cycle = int(trajectory[-1, 1])
        if unit in validation_ids:
            offset = int(rng.integers(1, min(125, final_cycle - 1) + 1))
            chosen = trajectory[final_cycle - offset - 1]
            samples.append({
                "asset": f"train:{unit}", "time": int(chosen[1]),
                "split": "validation", "rul": offset,
                "label": int(offset <= horizon), "features": chosen[2:].tolist(),
            })
        else:
            for row in trajectory[:-1]:
                rul = final_cycle - int(row[1])
                samples.append({
                    "asset": f"train:{unit}", "time": int(row[1]),
                    "split": "train", "rul": rul,
                    "label": int(rul <= horizon), "features": row[2:].tolist(),
                })
    for unit, trajectory in test_units.items():
        rul = int(test_rul[unit - 1])
        row = trajectory[-1]
        samples.append({
            "asset": f"test:{unit}", "time": int(row[1]), "split": "test",
            "rul": rul, "label": int(rul <= horizon), "features": row[2:].tolist(),
        })
    metadata = {
        "dataset": "NASA C-MAPSS FD001, simulated engines",
        "source": "https://data.nasa.gov/dataset/ceb8f72f-39d2-4a09-981e-cf913648f20e",
        "inputs_sha256": {path.name: file_hash(path) for path in paths},
        "target": f"RUL <= {horizon} cycles, evaluated only before failure",
        "features": "3 operating settings and 21 sensor values at prediction cycle",
        "split": (
            "80% of official training engines for fit; 20% held out for validation. "
            "One retrospectively truncated point per validation engine, with RUL drawn "
            "uniformly from 1..min(125, last_cycle-1); official test last point only."
        ),
        "limitations": [
            "Validation prefix selection uses known eventual failure times offline and is not an operational sampling policy.",
            "RUL sampling distribution is artificial and may differ from official test.",
            "Simulated engines have no shared calendar; the fleet split assumes training failures are already observed.",
            "The same official test is reused across seeds and may have been used in earlier analyses.",
            "Future prediction on an already observed engine is not evaluated: its eventual failure label is unavailable at an earlier training cutoff.",
        ],
    }
    return samples, metadata


def load_ims(data_dir):
    paths = [data_dir / name for name in ("ims_train_features.npz", "ims_test_features.npz")]
    samples = []
    series_split = {"1st_test": "train", "2nd_test": "validation", "3rd_test": "test"}
    failed_bearings = {
        "1st_test": {3, 4}, "2nd_test": {1}, "3rd_test": {3},
    }
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            required = {"features", "labels", "bearing_ids", "timestamps"}
            if not required.issubset(archive.files):
                raise ValueError(f"{path}: missing required feature arrays")
            features = np.asarray(archive["features"], dtype=float)
            labels = np.asarray(archive["labels"])
            assets = np.asarray(archive["bearing_ids"]).astype(str)
            timestamps = np.asarray(archive["timestamps"]).astype(str)
        if (features.ndim != 2 or features.shape[1] != 6
                or not np.isfinite(features).all()
                or any(array.ndim != 1 or len(array) != len(features)
                       for array in (labels, assets, timestamps))
                or not np.isin(labels, [0, 1]).all()):
            raise ValueError(f"{path}: invalid feature or label arrays")
        for feature, label, asset, timestamp in zip(features, labels, assets, timestamps):
            series = asset.split("_bearing_")[0]
            if series not in series_split:
                raise ValueError(f"Unknown IMS bearing identifier: {asset}")
            samples.append({
                "asset": asset, "time": timestamp, "split": series_split[series],
                "rul": None, "label": int(label), "features": feature.tolist(),
            })
    by_asset = {}
    for sample in samples:
        by_asset.setdefault(sample["asset"], []).append(sample)
    for series, failed in failed_bearings.items():
        for bearing in range(1, 5):
            asset = f"{series}_bearing_{bearing}"
            if asset not in by_asset:
                raise ValueError(f"IMS bearing missing from caches: {asset}")
            labels = [row["label"] for row in by_asset[asset]]
            first_positive = int(len(labels) * 0.75)
            expected = [int(bearing in failed and i >= first_positive)
                        for i in range(len(labels))]
            if labels != expected:
                raise ValueError(f"IMS proxy labels differ from the documented policy: {asset}")
    if len(by_asset) != 12:
        raise ValueError("IMS caches contain unexpected bearing identifiers")
    for asset, rows in by_asset.items():
        timestamps = [np.datetime64(row["time"], "s") for row in rows]
        if np.any(np.isnat(timestamps)) or np.any(np.diff(timestamps) <= np.timedelta64(0, "s")):
            raise ValueError(f"IMS bearing {asset} has invalid or unordered timestamps")
    for series in series_split:
        reference = [row["time"] for row in by_asset[f"{series}_bearing_1"]]
        for bearing in range(2, 5):
            if [row["time"] for row in by_asset[f"{series}_bearing_{bearing}"]] != reference:
                raise ValueError(f"IMS timestamps differ between bearings in {series}")
    bounds = {}
    for split in ("train", "validation", "test"):
        times = [np.datetime64(row["time"], "s") for row in samples if row["split"] == split]
        if not times:
            raise ValueError(f"IMS {split} split is empty")
        bounds[split] = min(times), max(times)
    if not (bounds["train"][1] < bounds["validation"][0]
            and bounds["validation"][1] < bounds["test"][0]):
        raise ValueError("IMS experiment timestamps are not chronologically separated")
    metadata = {
        "dataset": "NASA IMS Bearing laboratory data",
        "source": "https://data.nasa.gov/dataset/ims-bearings",
        "inputs_sha256": {path.name: file_hash(path) for path in paths},
        "target": "existing proxy labels: final 25% of failed-bearing test; otherwise 0",
        "features": "cached RMS, standard deviation, kurtosis, skewness, peak-to-peak and crest factor",
        "split": "1st_test train, 2nd_test validation, 3rd_test test",
        "limitations": [
            "Labels use retrospective knowledge of eventual failure and the end of each experiment; they do not represent verified onset times.",
            "The existing cached features are used as supplied; their extraction from raw vibration was not independently reproduced.",
            "Nonfailed bearings are only observed until the experiment ends; their future is censored.",
            "Only three experiments and four documented failed bearings are available; test has one failed bearing.",
            "Bearings within an experiment share conditions and are not independent experiments.",
            "The test experiment was used in earlier exploratory work and must not be treated as a fresh confirmatory holdout.",
            "Future prediction on the same bearing is not evaluated because proxy labels depend on the eventual outcome.",
        ],
    }
    return samples, metadata


def validate_groups(samples):
    assets = {split: {row["asset"] for row in samples if row["split"] == split}
              for split in ("train", "validation", "test")}
    if any(not group for group in assets.values()):
        raise ValueError("Every partition must contain assets")
    if (assets["train"] & assets["validation"] or assets["train"] & assets["test"]
            or assets["validation"] & assets["test"]):
        raise ValueError("Asset groups overlap across partitions")
    for split in ("train", "validation"):
        labels = {row["label"] for row in samples if row["split"] == split}
        if labels != {0, 1}:
            raise ValueError(f"{split} must contain both classes")
    return {key: sorted(value) for key, value in assets.items()}


def shuffled_train_labels(samples, seed):
    labels = np.array([row["label"] for row in samples], dtype=float)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4099]))
    groups = {}
    for index, row in enumerate(samples):
        if row["split"] == "train":
            groups.setdefault(row["asset"], []).append(index)
    for indices in groups.values():
        labels[indices] = rng.permutation(labels[indices])
    return labels


def evaluate(samples, metadata, output_dir, seed, shuffled):
    output_dir.mkdir(parents=True, exist_ok=False)
    assets = validate_groups(samples)
    X = np.array([row["features"] for row in samples], dtype=float)
    y = np.array([row["label"] for row in samples], dtype=float)
    splits = np.array([row["split"] for row in samples])
    fit_y = shuffled_train_labels(samples, seed) if shuffled else y
    train = splits == "train"
    evaluation = splits != "train"
    indices = np.flatnonzero(evaluation)
    eval_assets = np.array([samples[i]["asset"] for i in indices])
    predictions = {int(i): {} for i in indices}
    binding = Path(ml.__file__).resolve()
    report = {
        **metadata,
        "seed": seed,
        "training_labels": "shuffled within each training asset" if shuffled else "original",
        "asset_ids": assets,
        "training_samples": int(np.sum(train)),
        "training_positives": int(np.sum(y[train])),
        "preprocessing": "none; no asset baseline or learned scaler",
        "selection": "maximum validation F1; highest score threshold on ties",
        "model_options": MODELS,
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"),
            "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(),
            "benchmark_sha256": file_hash(Path(__file__)),
            "shared_scoring_sha256": file_hash(
                Path(__file__).with_name("benchmark_predictive_maintenance.py")
            ),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "binding_path": str(binding), "binding_sha256": file_hash(binding),
            "build": build_metadata(binding),
        },
        "models": {},
    }
    for name in MODELS:
        scores, fit_seconds, inference_seconds = model_scores(
            name, X[train], fit_y[train], X[evaluation], seed
        )
        eval_y, eval_splits = y[evaluation], splits[evaluation]
        valid = eval_splits == "validation"
        threshold = select_threshold(eval_y[valid], scores[valid])
        metrics = {}
        for split in ("validation", "test"):
            mask = eval_splits == split
            metrics[split] = classification_metrics(eval_y[mask], scores[mask], threshold)
            metrics[split]["per_asset"] = {
                asset: classification_metrics(
                    eval_y[mask & (eval_assets == asset)],
                    scores[mask & (eval_assets == asset)], threshold,
                )
                for asset in assets[split]
            }
        for index, score in zip(indices, scores):
            predictions[int(index)][f"{name}_score"] = float(score)
            predictions[int(index)][f"{name}_prediction"] = int(score >= threshold)
        report["models"][name] = {
            "threshold": threshold, "results": metrics,
            "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
            "inference_batch_size": len(indices),
            "timing_scope": "single fit and batched scoring, no warm-up or repetitions",
        }
    with (output_dir / "predictions.csv").open("x", encoding="utf-8", newline="") as stream:
        score_fields = [field for name in MODELS for field in
                        (f"{name}_score", f"{name}_prediction")]
        writer = csv.DictWriter(stream, fieldnames=[
            "asset", "time", "split", "rul", "label", "training_label", *score_fields
        ])
        writer.writeheader()
        for index, row in enumerate(samples):
            writer.writerow({
                **{key: row[key] for key in ("asset", "time", "split", "rul", "label")},
                "training_label": int(fit_y[index]) if train[index] else "",
                **predictions.get(index, {}),
            })
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def run(data_dir, output_dir, dataset, seeds, horizon):
    if dataset not in ("cmapss", "ims"):
        raise ValueError(f"Unknown dataset: {dataset}")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    runs = {}
    for seed in seeds:
        samples, metadata = (load_cmapss(data_dir, horizon, seed) if dataset == "cmapss"
                             else load_ims(data_dir))
        validate_groups(samples)
        runs[seed] = {
            condition: evaluate(samples, metadata, output_dir / f"seed-{seed}" / condition,
                                seed, condition == "shuffled")
            for condition in ("original", "shuffled")
        }
    summary = {
        "dataset": dataset, "seeds": seeds,
        "limitations": metadata["limitations"],
        "note": "Descriptive paired results; reused test sets and overlapping splits are not independent.",
        "models": {},
    }
    for name in MODELS:
        summary["models"][name] = {}
        for metric in ("precision", "recall", "f1", "average_precision"):
            paired = []
            for seed in seeds:
                original = runs[seed]["original"]["models"][name]["results"]["test"][metric]
                shuffled = runs[seed]["shuffled"]["models"][name]["results"]["test"][metric]
                paired.append({
                    "seed": seed, "original": original, "shuffled": shuffled,
                    "difference": original - shuffled if original is not None and shuffled is not None else None,
                })
            aggregates = {}
            for key in ("original", "shuffled", "difference"):
                defined = [row[key] for row in paired if row[key] is not None]
                aggregates[key] = {
                    "defined": len(defined), "undefined": len(paired) - len(defined),
                    "mean": float(np.mean(defined)) if defined else None,
                    "min": float(min(defined)) if defined else None,
                    "max": float(max(defined)) if defined else None,
                }
            summary["models"][name][metric] = {"per_seed": paired, "summary": aggregates}
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cmapss", "ims"), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--horizon", type=int, default=30, help="C-MAPSS RUL horizon in cycles")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.dataset, args.seeds, args.horizon)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
