"""Exploratory IMS robustness analysis and C-MAPSS validation sensitivity."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmark_nasa_classification import evaluate, file_hash, load_ims


FEATURES = ("rms", "standard_deviation", "kurtosis", "skewness", "peak_to_peak", "crest_factor")
SERIES = ("1st_test", "2nd_test", "3rd_test")
WARMUP = 30


def channel_features(signal):
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or len(signal) < 2 or not np.isfinite(signal).all():
        raise ValueError("Invalid IMS vibration channel")
    centered = signal - np.mean(signal)
    std = float(np.sqrt(np.mean(centered * centered)))
    rms = float(np.sqrt(np.mean(signal * signal)))
    standardized = centered / std if std else np.zeros_like(centered)
    return np.array([rms, std, np.mean(standardized ** 4) - 3 if std else 0,
                     np.mean(standardized ** 3), np.ptp(signal),
                     np.max(np.abs(signal)) / rms if rms else 0])


def check_raw_samples(samples, raw_dir):
    """Compare the first, middle and last acquisitions in each experiment."""
    rows = {(row["asset"], str(np.datetime64(row["time"], "s"))): row for row in samples}
    checks = []
    for series in SERIES:
        paths = sorted(path for path in (raw_dir / series).rglob("*")
                       if path.is_file() and not path.name.startswith("."))
        if not paths:
            raise ValueError(f"No raw acquisitions in {raw_dir / series}")
        parsed = {}
        for path in paths:
            name = path.name[:-4] if path.name.lower().endswith(".txt") else path.name
            timestamp = datetime.strptime(name, "%Y.%m.%d.%H.%M.%S").isoformat()
            if timestamp in parsed:
                raise ValueError(f"Duplicate raw timestamp: {timestamp}")
            parsed[timestamp] = path
        cached_times = sorted(time for asset, time in rows if asset == f"{series}_bearing_1")
        if sorted(parsed) != cached_times:
            raise ValueError(f"Raw/cache timestamp sets differ in {series}")
        for index in sorted({0, len(cached_times) // 2, len(cached_times) - 1}):
            timestamp = cached_times[index]
            path = parsed[timestamp]
            raw = np.loadtxt(path, dtype=float, ndmin=2)
            columns = 8 if series == "1st_test" else 4
            if raw.shape[0] < 2 or raw.shape[1] != columns or not np.isfinite(raw).all():
                raise ValueError(f"Invalid IMS raw acquisition: {path}")
            for bearing in range(1, 5):
                selected = (raw[:, (bearing - 1) * 2:bearing * 2] if columns == 8
                            else raw[:, bearing - 1:bearing])
                actual = np.mean([channel_features(selected[:, i])
                                  for i in range(selected.shape[1])], axis=0)
                expected = np.asarray(rows[(f"{series}_bearing_{bearing}", timestamp)]["features"])
                checks.append({
                    "asset": f"{series}_bearing_{bearing}", "time": timestamp,
                    "raw_path": str(path), "raw_sha256": file_hash(path),
                    "cached": expected.tolist(), "recomputed": actual.tolist(),
                    "max_absolute_difference": float(np.max(np.abs(expected - actual))),
                    "matches": bool(np.allclose(expected, actual, rtol=1e-10, atol=1e-12)),
                })
    return checks


def prepare_ims(samples, normalized, warmup=WARMUP):
    if warmup < 2:
        raise ValueError("Warmup must contain at least two observations")
    by_asset = {}
    for row in samples:
        by_asset.setdefault(row["asset"], []).append(row)
    prepared = []
    baselines = {}
    for asset, rows in sorted(by_asset.items()):
        rows = sorted(rows, key=lambda row: row["time"])
        if len(rows) <= warmup:
            raise ValueError(f"Not enough observations after warmup for {asset}")
        X = np.asarray([row["features"] for row in rows], dtype=float)
        mean = X[:warmup].mean(axis=0)
        std = X[:warmup].std(axis=0)
        zero_std = std == 0
        scale = np.where(zero_std, 1.0, std)
        baselines[asset] = {"mean": mean.tolist(), "scale": scale.tolist(),
                            "zero_std_features": [FEATURES[i] for i in np.flatnonzero(zero_std)]}
        for row, features in zip(rows[warmup:], X[warmup:]):
            transformed = (features - mean) / scale if normalized else features
            if not np.isfinite(transformed).all():
                raise ValueError(f"Non-finite transformed features for {asset}")
            prepared.append({**row, "features": transformed.tolist()})
    return prepared, baselines


def feature_summary(samples):
    by_asset = {}
    for row in samples:
        by_asset.setdefault(row["asset"], []).append(row)
    result = {}
    for asset, rows in sorted(by_asset.items()):
        X = np.asarray([row["features"] for row in rows])
        result[asset] = {
            "samples": len(rows),
            "positive_proxy_samples": sum(row["label"] for row in rows),
            "features": {
                name: {"min": float(np.min(X[:, i])), "p05": float(np.quantile(X[:, i], 0.05)),
                       "median": float(np.median(X[:, i])), "p95": float(np.quantile(X[:, i], 0.95)),
                       "max": float(np.max(X[:, i]))}
                for i, name in enumerate(FEATURES)
            },
        }
    return result


def proxy_episodes(prediction_file, models):
    by_asset = {}
    with prediction_file.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                by_asset.setdefault(row["asset"], []).append(row)
    result = {}
    for asset, rows in sorted(by_asset.items()):
        rows.sort(key=lambda row: row["time"])
        result[asset] = {}
        for model in models:
            active = False
            negative, positive = 0, 0
            scores = []
            for row in rows:
                scores.append(float(row[f"{model}_score"]))
                prediction = bool(int(row[f"{model}_prediction"]))
                if prediction and not active:
                    if int(row["label"]):
                        positive += 1
                    else:
                        negative += 1
                active = prediction
            result[asset][model] = {
                "episode_starts_in_proxy_negative": negative,
                "episode_starts_in_proxy_positive": positive,
                "score_p05": float(np.quantile(scores, 0.05)),
                "score_median": float(np.median(scores)),
                "score_p95": float(np.quantile(scores, 0.95)),
            }
    return result


def cmapss_sensitivity(report_dir):
    runs = []
    for path in sorted(report_dir.glob("seed-*/original/report.json")):
        with path.open(encoding="utf-8") as stream:
            report = json.load(stream)
        models = {}
        for name, result in report["models"].items():
            validation = result["results"]["validation"]
            models[name] = {
                "threshold": result["threshold"], "validation_f1": validation["f1"],
                "validation_average_precision": validation["average_precision"],
            }
        counts = next(iter(report["models"].values()))["results"]["validation"]
        predictions_path = path.with_name("predictions.csv")
        with predictions_path.open(newline="", encoding="utf-8") as stream:
            prefixes = [{"asset": row["asset"], "cycle": int(row["time"]),
                         "rul": int(row["rul"]), "label": int(row["label"])}
                        for row in csv.DictReader(stream) if row["split"] == "validation"]
        if len(prefixes) != counts["samples"]:
            raise ValueError(f"Validation predictions do not match report: {path}")
        runs.append({"seed": report["seed"], "validation_engines": report["asset_ids"]["validation"],
                     "validation_samples": counts["samples"], "validation_positive": counts["positive"],
                     "validation_prefixes": prefixes, "models": models,
                     "source_report_sha256": file_hash(path),
                     "source_predictions_sha256": file_hash(predictions_path)})
    if not runs:
        raise ValueError(f"No C-MAPSS reports in {report_dir}")
    return runs


def run(data_dir, raw_dir, cmapss_reports, output_dir, seed):
    samples, metadata = load_ims(data_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    checks = check_raw_samples(samples, raw_dir)
    if not all(item["matches"] for item in checks):
        raise ValueError("Sampled raw IMS features disagree with the cache")
    report = {
        "seed": seed, "warmup_observations": WARMUP,
        "analysis_script_sha256": file_hash(Path(__file__)),
        "ims_cache_sha256": metadata["inputs_sha256"],
        "raw_check": {"acquisitions_per_experiment": "first, middle, last",
                      "rtol": 1e-10, "atol": 1e-12, "checks": checks},
        "feature_summary_before_warmup": feature_summary(samples),
        "cmapss_validation_sensitivity": cmapss_sensitivity(cmapss_reports),
        "limitations": [
            "All analyses are exploratory: IMS and C-MAPSS test sets have already been inspected.",
            "The raw/cache comparison samples only three acquisitions per experiment, not all data.",
            "Rotations other than the original are not chronological and do not simulate deployment.",
            "Each experiment has only one or two failed bearings; bearings share experimental conditions.",
            "Proxy episode starts in negative intervals are not verified real false alarms.",
            "Episodes join adjacent acquisition rows regardless of time gaps; no cooldown or alarm matching is applied.",
            "Thirty initial observations are unavailable for scoring; normalizing assumes their availability.",
        ],
        "experiments": {},
    }
    for rotation in range(3):
        splits = dict(zip(SERIES, np.roll(("train", "validation", "test"), rotation)))
        for normalized in (False, True):
            condition = f"rotation-{rotation}-{'baseline-normalized' if normalized else 'raw'}"
            prepared, baselines = prepare_ims(samples, normalized)
            prepared = [{**row, "split": splits[row["asset"].split("_bearing_")[0]]}
                        for row in prepared]
            run_metadata = {
                **metadata, "split": splits,
                "limitations": metadata["limitations"] + report["limitations"],
            }
            result = evaluate(prepared, run_metadata, output_dir / condition, seed, False)
            # The common evaluator otherwise records its historical no-preprocessing default.
            result["preprocessing"] = (
                "per-bearing mean and population std from the first 30 observations; "
                "zero std replaced by 1; first 30 observations excluded"
                if normalized else "raw features; first 30 observations excluded"
            )
            result["warmup_baselines"] = baselines if normalized else None
            result["proxy_episodes"] = proxy_episodes(
                output_dir / condition / "predictions.csv", result["models"]
            )
            with (output_dir / condition / "report.json").open("w", encoding="utf-8") as stream:
                json.dump(result, stream, indent=2, allow_nan=False)
                stream.write("\n")
            report["experiments"][condition] = {
                "split": splits,
                "models": {
                    name: {"threshold": data["threshold"],
                           "validation_f1": data["results"]["validation"]["f1"],
                           "test_f1": data["results"]["test"]["f1"],
                           "test_average_precision": data["results"]["test"]["average_precision"]}
                    for name, data in result["models"].items()
                },
            }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--cmapss-reports", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    run(args.data_dir, args.raw_dir, args.cmapss_reports, args.output_dir, args.seed)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
