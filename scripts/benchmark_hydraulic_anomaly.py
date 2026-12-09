"""Hydraulic Systems per-component anomaly benchmark (Isolation Forest vs z-score).

Protocol: docs/evaluation-protocol.md, sections 8 and 8.1.
"""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

from benchmark_nasa_classification import file_hash
from benchmark_predictive_maintenance import build_metadata, engine_metadata, git_output, ml


SENSORS = ("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2",
           "TS1", "TS2", "TS3", "TS4", "VS1")
STATISTICS = ("mean", "std", "min", "max")
TASKS = {"cooler": (0, 100), "valve": (1, 100), "pump_leakage": (2, 0), "accumulator": (3, 130)}
FALSE_ALARM_TARGET = 0.05
DETECTED_AUC = 0.8
DETECTED_MAX_FALSE_ALARM = 0.10
NO_SEPARATION_AUC = 0.65
SPLIT_FRACTIONS = (0.5, 0.25)
OOF_FOLDS = 5


def feature_names():
    return [f"{sensor}_{stat}" for sensor in SENSORS for stat in STATISTICS]


def cycle_features(cycles):
    """Per-cycle mean, std, min, max for each (cycles x samples) matrix, in SENSORS order."""
    columns = []
    for matrix in cycles:
        columns += [matrix.mean(axis=1), matrix.std(axis=1), matrix.min(axis=1), matrix.max(axis=1)]
    return np.column_stack(columns)


def load_dataset(directory):
    directory = Path(directory)
    profile = np.loadtxt(directory / "profile.txt", dtype=int)
    cycles = [np.loadtxt(directory / f"{sensor}.txt") for sensor in SENSORS]
    if any(len(c) != len(profile) for c in cycles):
        raise ValueError("Sensor files and profile.txt disagree on the number of cycles")
    return profile[:, :4], cycle_features(cycles)


def condition_groups(profile):
    _, groups = np.unique(profile, axis=0, return_inverse=True)
    return groups.ravel()


def split_groups(group_ids, group_anomalous, seed):
    """Assign whole groups to train/validation/test, stratified by normal vs degraded."""
    rng = np.random.default_rng(seed)
    assignment = {}
    for flag in (False, True):
        members = np.array([g for g in group_ids if group_anomalous[g] == flag])
        rng.shuffle(members)
        n = len(members)
        n_train = max(1, int(round(n * SPLIT_FRACTIONS[0])))
        n_val = max(1, int(round(n * SPLIT_FRACTIONS[1])))
        n_train = min(n_train, n - 2)
        n_val = min(n_val, n - n_train - 1)
        for i, g in enumerate(members):
            assignment[int(g)] = "train" if i < n_train else "validation" if i < n_train + n_val else "test"
    return assignment


def auc(normal_scores, anomalous_scores):
    """Probability that an anomalous score exceeds a normal one (ties count one half)."""
    normal = np.sort(np.asarray(normal_scores))
    anomalous = np.asarray(anomalous_scores)
    below = np.searchsorted(normal, anomalous, side="left")
    equal = np.searchsorted(normal, anomalous, side="right") - below
    return float((below + 0.5 * equal).sum() / (len(normal) * len(anomalous)))


def z_scores(train, features):
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    usable = std > 1e-9
    return np.abs((features[:, usable] - mean[usable]) / std[usable]).max(axis=1)


def percentile_threshold(normal_validation_scores):
    return float(np.quantile(normal_validation_scores, 1.0 - FALSE_ALARM_TARGET))


def evaluate_scores(scores, anomalous, levels, split, threshold):
    test = split == "test"
    normal_scores = scores[test & ~anomalous]
    anomalous_scores = scores[test & anomalous]
    per_level = {}
    for level in sorted(set(levels[test & anomalous])):
        selected = scores[test & anomalous & (levels == level)]
        per_level[str(level)] = {"cycles": int(len(selected)), "auc": auc(normal_scores, selected),
                                 "recall": float(np.mean(selected >= threshold))}
    return {"threshold": threshold, "auc": auc(normal_scores, anomalous_scores),
            "recall": float(np.mean(anomalous_scores >= threshold)),
            "false_alarm_rate": float(np.mean(normal_scores >= threshold)),
            "per_level": per_level}


def fit_and_score(train_features, features, seed):
    """Fit both detectors on normal training cycles and score `features`."""
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    scaled = np.ascontiguousarray((features - mean) / np.where(std > 1e-9, std, 1.0))
    scaled_train = np.ascontiguousarray((train_features - mean) / np.where(std > 1e-9, std, 1.0))
    forest = ml.IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
    forest.fit(scaled_train)
    return {"z_score": z_scores(train_features, features),
            "isolation_forest": np.asarray(forest.anomaly_score(scaled))}


def out_of_fold_scores(features, groups, pooled, seed):
    """Score each pooled normal cycle with models fitted on the other folds' groups."""
    pooled_groups = np.unique(groups[pooled])
    rng = np.random.default_rng(seed)
    rng.shuffle(pooled_groups)
    fold_of_group = {int(g): i % OOF_FOLDS for i, g in enumerate(pooled_groups)}
    fold = np.array([fold_of_group.get(int(g), -1) for g in groups])
    scores = {"z_score": np.full(len(features), np.nan),
              "isolation_forest": np.full(len(features), np.nan)}
    for k in range(OOF_FOLDS):
        held_out = pooled & (fold == k)
        fitted = pooled & (fold != k)
        for name, values in fit_and_score(features[fitted], features[held_out], seed).items():
            scores[name][held_out] = values
    return scores


def run_one(output_dir, seed, task, profile, features, groups, protocol=1):
    column, optimal = TASKS[task]
    levels = profile[:, column]
    anomalous = levels != optimal
    group_ids = np.unique(groups)
    group_anomalous = {int(g): bool(anomalous[groups == g][0]) for g in group_ids}
    assignment = split_groups(group_ids, group_anomalous, seed)
    split = np.array([assignment[int(g)] for g in groups])
    train = (split == "train") & ~anomalous
    thresholds = {}
    if protocol == 1:
        methods = fit_and_score(features[train], features, seed)
        validation_normal = (split == "validation") & ~anomalous
        thresholds = {name: percentile_threshold(scores[validation_normal])
                      for name, scores in methods.items()}
        fitted = train
    else:
        fitted = np.isin(split, ("train", "validation")) & ~anomalous
        oof = out_of_fold_scores(features, groups, fitted, seed)
        thresholds = {name: percentile_threshold(scores[fitted]) for name, scores in oof.items()}
        methods = fit_and_score(features[fitted], features, seed)
    report = {"task": task, "seed": seed, "protocol": protocol, "methods": {}, "groups": {
        part: {"normal": len({int(g) for g in groups[(split == part) & ~anomalous]}),
               "degraded": len({int(g) for g in groups[(split == part) & anomalous]})}
        for part in ("train", "validation", "test")},
        "cycles": {part: int((split == part).sum()) for part in ("train", "validation", "test")},
        "train_cycles_fitted": int(fitted.sum())}
    for name, scores in methods.items():
        report["methods"][name] = evaluate_scores(scores, anomalous, levels, split, thresholds[name])
    seed_dir = output_dir / f"{task}-seed-{seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    with (seed_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def verdict(aucs, false_alarms):
    mean_auc = float(np.mean(aucs))
    if mean_auc >= DETECTED_AUC and max(false_alarms) <= DETECTED_MAX_FALSE_ALARM:
        return "detected"
    if mean_auc < NO_SEPARATION_AUC:
        return "no_separation"
    return "inconclusive"


def summarise(reports):
    summary = {}
    for task in TASKS:
        task_reports = [r for r in reports if r["task"] == task]
        summary[task] = {}
        for name in ("z_score", "isolation_forest"):
            results = [r["methods"][name] for r in task_reports]
            levels = sorted({k for res in results for k in res["per_level"]}, key=float)
            summary[task][name] = {
                "mean_auc": float(np.mean([res["auc"] for res in results])),
                "mean_recall": float(np.mean([res["recall"] for res in results])),
                "false_alarm_rate_per_seed": [res["false_alarm_rate"] for res in results],
                "auc_per_seed": [res["auc"] for res in results],
                "per_level_mean_auc": {
                    level: float(np.mean([res["per_level"][level]["auc"]
                                          for res in results if level in res["per_level"]]))
                    for level in levels},
                "verdict": verdict([res["auc"] for res in results],
                                   [res["false_alarm_rate"] for res in results])}
    return summary


def run(data_dir, output_dir, seeds, protocol=1):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    profile, features = load_dataset(data_dir)
    groups = condition_groups(profile)
    reports = [run_one(output_dir, seed, task, profile, features, groups, protocol)
               for task in TASKS for seed in seeds]
    binding = Path(ml.__file__).resolve()
    summary = {
        "protocol": protocol, "seeds": seeds, "cycles": int(len(profile)), "groups": int(groups.max() + 1),
        "features": feature_names(), "tasks": summarise(reports),
        "metadata": {"profile_sha256": file_hash(data_dir / "profile.txt"),
                     "script_sha256": file_hash(Path(__file__)),
                     "git_revision": git_output("rev-parse", "HEAD"),
                     "git_status": git_output("status", "--short"),
                     "python": platform.python_version(), "numpy": np.__version__,
                     "engine_repository": engine_metadata(),
                     "binding_sha256": file_hash(binding), "binding_path": str(binding),
                     "build": build_metadata(binding)},
        "limitations": [
            "Test rig with induced stepwise faults, not a fleet or run-to-failure history.",
            "A single campaign: results show separability, not generalisation to other machines.",
            "Other components vary freely and act as nuisance; groups are condition combinations.",
        ]}
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/mnt/shared/predictive-maintenance/raw/hydraulic"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.seeds, args.protocol)
    print(f"Results written to {args.output_dir}", file=sys.stdout)


if __name__ == "__main__":
    main()
