"""Synthetic onset-detection benchmark with a validation false-alarm budget."""

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from benchmark_nasa_classification import file_hash
from benchmark_predictive_maintenance import (
    CYCLE_LENGTH, WINDOW, assign_splits, build_metadata, engine_metadata, generate_samples,
    git_output, ml, validate_splits,
)


ONSET_STEP = 41
FALSE_ALARMS_PER_HEALTHY_STEP = 0.01


def alarm_metrics(rows, scores, threshold):
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or len(rows) != len(scores) or not len(rows)
            or not np.isfinite(scores).all()
            or (threshold is not None and not np.isfinite(threshold))):
        raise ValueError("Alarm scores and threshold must be finite and match nonempty rows")
    groups = {}
    for row, score in zip(rows, scores):
        groups.setdefault((row["asset"], row["cycle"]), []).append((row, score))
    per_event = []
    for (asset, cycle), group in sorted(groups.items()):
        group.sort(key=lambda pair: pair[0]["prediction_time"])
        times = np.array([row["prediction_time"] for row, _ in group])
        start = cycle * CYCLE_LENGTH
        if not np.array_equal(times, np.arange(start + WINDOW - 1, start + CYCLE_LENGTH - 1)):
            raise ValueError(f"Incomplete or duplicated monitoring sequence: {asset}, {cycle}")
        onset = start + ONSET_STEP
        above = np.array([threshold is not None and score >= threshold for _, score in group])
        starts = times[above & np.r_[True, ~above[:-1]]]
        false_starts = starts[starts < onset]
        detection = starts[starts >= onset]
        per_event.append({
            "asset": int(asset), "cycle": int(cycle), "onset": int(onset),
            "failure": int(start + CYCLE_LENGTH - 1),
            "healthy_steps": int(np.sum(times < onset)),
            "false_alarm_starts": int(len(false_starts)),
            "detected": bool(len(detection)),
            "first_detection_time": int(detection[0]) if len(detection) else None,
            "detection_delay_steps": int(detection[0] - onset) if len(detection) else None,
        })
    healthy = sum(event["healthy_steps"] for event in per_event)
    false = sum(event["false_alarm_starts"] for event in per_event)
    detected = sum(event["detected"] for event in per_event)
    delays = [event["detection_delay_steps"] for event in per_event if event["detected"]]
    return {
        "events": len(per_event), "detected": detected, "missed": len(per_event) - detected,
        "event_recall": detected / len(per_event),
        "healthy_steps": healthy, "false_alarm_starts": false,
        "false_alarms_per_healthy_step": false / healthy if healthy else None,
        "mean_detection_delay_steps": float(np.mean(delays)) if delays else None,
        "per_event": per_event,
    }


def select_alarm_threshold(rows, scores, budget=FALSE_ALARMS_PER_HEALTHY_STEP):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("False-alarm budget must be finite and nonnegative")
    if scores.ndim != 1 or len(rows) != len(scores) or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Validation scores must be a nonempty finite vector")
    no_alarm = np.nextafter(np.max(scores), np.inf)
    if not np.isfinite(no_alarm):
        raise ValueError("Cannot represent a no-alarm threshold above the maximum score")
    candidates = np.r_[np.unique(scores), no_alarm]
    best = None
    for threshold in candidates:
        metrics = alarm_metrics(rows, scores, float(threshold))
        if metrics["false_alarms_per_healthy_step"] <= budget:
            rank = (metrics["detected"], -metrics["false_alarm_starts"], float(threshold))
            if best is None or rank > best[0]:
                best = (rank, float(threshold))
    if best is None:
        raise ValueError("No validation threshold satisfies the false-alarm budget")
    return best[1]


def run_one(output_dir, seed):
    samples = generate_samples(seed, "gradual")
    output_dir.mkdir(parents=True, exist_ok=False)
    binding = Path(ml.__file__).resolve()
    report = {
        "seed": seed,
        "scope": "synthetic gradual-onset detection; not industrial performance",
        "event": "degradation begins at step 41; failure is at step 63 of each cycle",
        "information": (
            "Training uses only windows ending before known training-cycle onsets; "
            "validation uses known synthetic onsets for threshold selection."
        ),
        "score": (
            "absolute training-healthy z-score and Isolation Forest anomaly score "
            "of the same five-step window mean; higher scores indicate greater anomaly"
        ),
        "isolation_forest": {
            "n_estimators": 100, "max_samples": "auto",
            "random_state": seed, "n_jobs": 1,
        },
        "selection": (
            "maximize detected validation events subject to at most 0.01 episode starts "
            "per healthy prediction step; ties prefer fewer false episodes, then higher threshold"
        ),
        "episode_rule": (
            "each consecutive run of scores >= threshold is one episode; "
            "starts before onset are false, starts at/after onset detect that event. "
            "An episode starting before onset and continuing through it does not detect it."
        ),
        "limitations": [
            "Onsets and training-healthy intervals are known exactly only because the data are synthetic.",
            "Healthy time is counted in prediction steps, not physical time; no cooldown is applied.",
            "No alarm can be raised during the first four steps or at the failure step.",
            "Trajectories share a simple generator; seeds and scenarios are not industrial evidence.",
        ],
        "generator_sha256": file_hash(Path(__file__).with_name("benchmark_predictive_maintenance.py")),
        "samples_sha256": hashlib.sha256(
            json.dumps(samples, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"),
            "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(),
            "script_sha256": file_hash(Path(__file__)),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "binding_sha256": file_hash(binding), "binding_path": str(binding),
            "build": build_metadata(binding),
        },
        "scenarios": {},
    }
    for scenario in ("observed_assets", "unseen_assets"):
        splits = assign_splits(samples, scenario, seed, 3)
        validate_splits(samples, splits, scenario, 3)
        healthy_train = [row["mean"] for row, split in zip(samples, splits)
                         if split == "train"
                         and row["prediction_time"] < row["cycle"] * CYCLE_LENGTH + ONSET_STEP]
        mean, std = float(np.mean(healthy_train)), float(np.std(healthy_train))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError("Training healthy scores require a finite, nonzero standard deviation")
        scores = np.array([abs(row["mean"] - mean) / std for row in samples])
        forest = ml.IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
        forest.fit(np.asarray(healthy_train, dtype=float).reshape(-1, 1))
        forest_scores = forest.anomaly_score(
            np.asarray([row["mean"] for row in samples], dtype=float).reshape(-1, 1)
        )
        validation = [i for i, split in enumerate(splits) if split == "validation"]
        validation_rows = [samples[i] for i in validation]
        threshold = select_alarm_threshold(validation_rows, scores[validation])
        forest_threshold = select_alarm_threshold(validation_rows, forest_scores[validation])
        results = {}
        for split in ("validation", "test"):
            indices = [i for i, assignment in enumerate(splits) if assignment == split]
            rows = [samples[i] for i in indices]
            score = scores[indices]
            results[split] = {
                "z_score": alarm_metrics(rows, score, threshold),
                "isolation_forest": alarm_metrics(rows, forest_scores[indices], forest_threshold),
                "no_alarm": alarm_metrics(rows, score, None),
            }
        scenario_report = {
            "asset_ids": {split: sorted({row["asset"] for row, assignment in zip(samples, splits)
                                         if assignment == split})
                          for split in ("train", "validation", "test")},
            "training_healthy_samples": len(healthy_train),
            "training_mean": mean, "training_std": std,
            "threshold": threshold, "isolation_forest_threshold": forest_threshold,
            "results": results,
        }
        report["scenarios"][scenario] = scenario_report
        with (output_dir / f"{scenario}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "asset", "cycle", "window_start", "prediction_time", "failure_time",
                "onset_time", "split", "mean", "z_score", "above_threshold",
                "isolation_forest_score", "isolation_forest_above_threshold",
            ])
            writer.writeheader()
            for row, split, score, forest_score in zip(samples, splits, scores, forest_scores):
                writer.writerow({
                    **{key: row[key] for key in ("asset", "cycle", "window_start",
                                                 "prediction_time", "failure_time", "mean")},
                    "onset_time": row["cycle"] * CYCLE_LENGTH + ONSET_STEP,
                    "split": split, "z_score": float(score) if split != "excluded" else "",
                    "above_threshold": int(score >= threshold) if split in ("validation", "test") else "",
                    "isolation_forest_score": float(forest_score) if split != "excluded" else "",
                    "isolation_forest_above_threshold": (
                        int(forest_score >= forest_threshold)
                        if split in ("validation", "test") else ""
                    ),
                })
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def run(output_dir, seeds):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    runs = [run_one(output_dir / f"seed-{seed}", seed) for seed in seeds]
    summary = {
        "seeds": seeds,
        "limitations": [
            "Synthetic known onsets only; repeated runs do not establish industrial performance.",
            "False alarms are per healthy prediction step, not per physical time unit.",
        ],
        "scenarios": {},
    }
    for scenario in ("observed_assets", "unseen_assets"):
        per_seed = []
        for seed, report in zip(seeds, runs):
            result = report["scenarios"][scenario]
            metric = result["results"]["test"]["z_score"]
            per_seed.append({"seed": seed, "threshold": result["threshold"],
                             **{key: value for key, value in metric.items() if key != "per_event"}})
        summary["scenarios"][scenario] = {
            "per_seed": per_seed,
            **{metric: {"mean": float(np.mean([row[metric] for row in per_seed])),
                        "min": float(min(row[metric] for row in per_seed)),
                        "max": float(max(row[metric] for row in per_seed))}
               for metric in ("event_recall", "false_alarms_per_healthy_step")},
        }
        forest_per_seed = []
        for seed, report in zip(seeds, runs):
            result = report["scenarios"][scenario]
            metric = result["results"]["test"]["isolation_forest"]
            forest_per_seed.append({
                "seed": seed, "threshold": result["isolation_forest_threshold"],
                **{key: value for key, value in metric.items() if key != "per_event"},
            })
        summary["scenarios"][scenario]["isolation_forest"] = {
            "per_seed": forest_per_seed,
            **{metric: {"mean": float(np.mean([row[metric] for row in forest_per_seed])),
                        "min": float(min(row[metric] for row in forest_per_seed)),
                        "max": float(max(row[metric] for row in forest_per_seed))}
               for metric in ("event_recall", "false_alarms_per_healthy_step")},
        }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    run(args.output_dir, args.seeds)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
