"""CARE to Compare wind-turbine anomaly benchmark (Isolation Forest vs z-score).

Protocol: docs/evaluation-protocol.md, sections 9 and 9.1.
"""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np

from benchmark_hydraulic_anomaly import auc, fit_and_score, z_scores
from benchmark_nasa_classification import file_hash
from benchmark_predictive_maintenance import build_metadata, engine_metadata, git_output, ml


FARM_DIRECTORIES = {"A": "Wind Farm A", "B": "Wind Farm B", "C": "Wind Farm C"}
NORMAL_STATUS = (0, 2)
SMOOTHING_ROWS = 144
EPISODE_ROWS = 144
BLOCKS = 5
THRESHOLD_QUANTILE = 0.99
STATUS_THRESHOLD = 0.5
MIN_RESTRICTED_EVENT_ROWS = 144
DETECTED_AUC = 0.8
DETECTED_TPR = 0.5
MAX_FPR = 0.2
MIN_RATIO = 5.0
NO_SKILL_AUC = 0.65


def load_event_table(farm_directory):
    with (Path(farm_directory) / "event_info.csv").open(newline="", encoding="utf-8") as stream:
        events = list(csv.DictReader(stream, delimiter=";"))
    return {int(e["event_id"]): {
        "label": e["event_label"], "start_id": int(e["event_start_id"]),
        "end_id": int(e["event_end_id"]), "asset": int(e.get("asset_id") or e.get("asset"))}
        for e in events}


def excluded_sensors(farm_directory):
    with (Path(farm_directory) / "feature_description.csv").open(newline="", encoding="utf-8",
                                                                   errors="replace") as stream:
        return {r["sensor_name"] for r in csv.DictReader(stream, delimiter=";")
                if r["is_angle"] == "True" or r["is_counter"] == "True"}


def load_dataset(path, excluded):
    # Streams the file keeping only the needed columns: farm C files are ~300 MB each.
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream, delimiter=";")
        header = next(reader)
        index = {name: i for i, name in enumerate(header)}
        columns = [i for i, name in enumerate(header)
                   if name.endswith("_avg") and name[:-4] not in excluded]
        values, ids, status, train = [], [], [], []
        for r in reader:
            values.append([float(r[i]) if r[i] != "" else np.nan for i in columns])
            ids.append(int(r[index["id"]]))
            status.append(int(float(r[index["status_type_id"]])))
            train.append(r[index["train_test"]] == "train")
    values, ids, status, train = np.array(values), np.array(ids), np.array(status), np.array(train)
    order = np.argsort(ids, kind="stable")
    return {"ids": ids[order], "values": values[order], "status": status[order],
            "train": train[order], "names": [header[i] for i in columns]}


def trailing_mean(values, window=SMOOTHING_ROWS):
    """Trailing mean over `window` rows; the first window-1 rows are NaN."""
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return out
    cumulative = np.r_[0.0, np.cumsum(values)]
    out[window - 1:] = (cumulative[window:] - cumulative[:-window]) / window
    return out


def block_of_rows(normal_mask, blocks=BLOCKS):
    """Block index of every row: normal rows in equal contiguous groups, others follow their neighbour."""
    count = int(normal_mask.sum())
    rank = np.clip(np.cumsum(normal_mask) - 1, 0, count - 1)
    return np.minimum(rank * blocks // count, blocks - 1)


def alarm_episodes(alarm, ids, episode_rows=EPISODE_ROWS):
    """(first id, last id) of every run of at least `episode_rows` consecutive alarm rows."""
    episodes = []
    start = None
    for i, flag in enumerate(np.r_[alarm, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= episode_rows:
                episodes.append((int(ids[start]), int(ids[i - 1])))
            start = None
    return episodes


def dataset_outcome(smoothed, ids, status, threshold, event):
    alarm = np.nan_to_num(smoothed, nan=-np.inf) >= threshold
    in_event = (ids >= event["start_id"]) & (ids <= event["end_id"])
    episodes = alarm_episodes(alarm, ids)
    overlapping = [e for e in episodes if e[0] <= event["end_id"] and e[1] >= event["start_id"]]
    lead_hours = None
    if overlapping:
        lead_hours = float((event["start_id"] - min(e[0] for e in overlapping)) * 10 / 60)
    normal_rows = np.isin(status, NORMAL_STATUS)
    restricted = in_event & normal_rows
    valid = ~np.isnan(smoothed)
    return {
        "max_score": float(np.nanmax(smoothed)),
        "episodes": len(episodes), "detected": bool(overlapping), "lead_hours": lead_hours,
        "any_episode": bool(episodes),
        "event_rows": int(in_event.sum()), "event_alarm_rows": int(alarm[in_event].sum()),
        "restricted_event_rows": int(restricted.sum()),
        "restricted_alarm_rows": int(alarm[restricted].sum()),
        "restricted_max_score": (float(np.nanmax(smoothed[normal_rows & valid]))
                                 if (normal_rows & valid).any() else None),
        "prediction_rows": int(len(ids))}


def oof_threshold(features, normal_mask, scorer, quantile=THRESHOLD_QUANTILE):
    """Quantile (0.99 in protocol 1) of smoothed out-of-fold scores of normal-status training rows."""
    block = block_of_rows(normal_mask)
    scores = np.full(len(features), np.nan)
    for k in range(BLOCKS):
        fitted = normal_mask & (block != k)
        held_out = block == k
        scores[held_out] = scorer(features[fitted], features[held_out])
    smoothed = trailing_mean(scores)
    usable = normal_mask & ~np.isnan(smoothed)
    return float(np.quantile(smoothed[usable], quantile))


def prepare_features(data):
    training = data["train"]
    normal = training & np.isin(data["status"], NORMAL_STATUS)
    values = data["values"]
    median = np.nanmedian(values[normal], axis=0)
    filled = np.where(np.isnan(values), median, values)
    keep = filled[normal].std(axis=0) > 1e-9
    return (filled[:, keep], normal, float(np.isnan(values).mean()), int(keep.sum()))


def score_dataset(data, seeds, quantile=THRESHOLD_QUANTILE):
    """Per detector (and seed) smoothed prediction scores, threshold and training diagnostics."""
    features, normal, nan_share, n_features = prepare_features(data)
    training = data["train"]
    train_features = features[training]
    train_normal = normal[training]
    prediction = ~training
    results = {"z_score": {}, "isolation_forest": {}}
    results["z_score"][None] = (trailing_mean(z_scores(features[normal], features[prediction])),
                                oof_threshold(train_features, train_normal, z_scores, quantile))
    for seed in seeds:
        forest = lambda fit, x, s=seed: fit_and_score(fit, x, s)["isolation_forest"]
        results["isolation_forest"][seed] = (
            trailing_mean(fit_and_score(features[normal], features[prediction], seed)["isolation_forest"]),
            oof_threshold(train_features, train_normal, forest, quantile))
    return results, {"features": n_features, "nan_share": nan_share,
                     "train_normal_rows": int(normal.sum()), "prediction_rows": int(prediction.sum())}


def status_outcome(data, event):
    prediction = ~data["train"]
    abnormal = (~np.isin(data["status"][prediction], NORMAL_STATUS)).astype(float)
    return dataset_outcome(trailing_mean(abnormal), data["ids"][prediction], data["status"][prediction],
                           STATUS_THRESHOLD, event)


def farm_metrics(outcomes, labels):
    """Dataset-level metrics over per-dataset outcomes."""
    anomalous = [k for k in outcomes if labels[k] == "anomaly"]
    normal = [k for k in outcomes if labels[k] != "anomaly"]
    pooled = lambda keys, field: sum(outcomes[k][field] for k in keys)
    anomaly_fraction = pooled(anomalous, "event_alarm_rows") / max(1, pooled(anomalous, "event_rows"))
    normal_fraction = pooled(normal, "event_alarm_rows") / max(1, pooled(normal, "event_rows"))
    restricted = {}
    evaluable = [k for k in anomalous if outcomes[k]["restricted_event_rows"] >= MIN_RESTRICTED_EVENT_ROWS]
    usable_normal = [k for k in normal if outcomes[k]["restricted_max_score"] is not None]
    if evaluable and usable_normal:
        restricted = {
            "evaluable_anomalies": len(evaluable), "evaluable_normals": len(usable_normal),
            "auc": auc([outcomes[k]["restricted_max_score"] for k in usable_normal],
                       [outcomes[k]["restricted_max_score"] for k in evaluable]),
            "anomaly_alarm_fraction": pooled(evaluable, "restricted_alarm_rows")
            / pooled(evaluable, "restricted_event_rows")}
    return {"anomalies": len(anomalous), "normals": len(normal),
            "detected": sum(outcomes[k]["detected"] for k in anomalous),
            "false_alarms": sum(outcomes[k]["any_episode"] for k in normal),
            "tpr": sum(outcomes[k]["detected"] for k in anomalous) / max(1, len(anomalous)),
            "fpr": sum(outcomes[k]["any_episode"] for k in normal) / max(1, len(normal)),
            "auc": auc([outcomes[k]["max_score"] for k in normal],
                       [outcomes[k]["max_score"] for k in anomalous]),
            "anomaly_alarm_fraction": anomaly_fraction, "normal_alarm_fraction": normal_fraction,
            "restricted_status_0_2": restricted}


def ratio_ok(anomaly_fraction, normal_fraction):
    if normal_fraction == 0:
        return anomaly_fraction > 0
    return anomaly_fraction / normal_fraction >= MIN_RATIO


def verdict(mean_auc, mean_tpr, mean_fpr, anomaly_fraction, normal_fraction):
    if mean_auc < NO_SKILL_AUC or mean_tpr <= mean_fpr:
        return "no_skill"
    if (mean_auc >= DETECTED_AUC and mean_tpr >= DETECTED_TPR and mean_fpr <= MAX_FPR
            and ratio_ok(anomaly_fraction, normal_fraction)):
        return "positive_evidence"
    return "inconclusive"


def summarise_farm(per_seed_metrics, status_metrics=None):
    summary = {}
    for name, seeds in per_seed_metrics.items():
        mean = lambda field: float(np.mean([m[field] for m in seeds.values()]))
        summary[name] = {
            "mean_auc": mean("auc"), "mean_tpr": mean("tpr"), "mean_fpr": mean("fpr"),
            "mean_anomaly_alarm_fraction": mean("anomaly_alarm_fraction"),
            "mean_normal_alarm_fraction": mean("normal_alarm_fraction"),
            "per_seed": {str(s): {k: v for k, v in m.items()} for s, m in seeds.items()},
            "verdict": verdict(mean("auc"), mean("tpr"), mean("fpr"), mean("anomaly_alarm_fraction"),
                               mean("normal_alarm_fraction"))}
        if status_metrics is not None:
            summary[name]["credited"] = bool(summary[name]["mean_auc"] > status_metrics["auc"])
    return summary


STATUS_FARMS = ("A", "C")


def run_farm(letter, data_dir, output_dir, seeds, quantile=THRESHOLD_QUANTILE):
    directory = Path(data_dir) / FARM_DIRECTORIES[letter]
    events = load_event_table(directory)
    excluded = excluded_sensors(directory)
    outcomes = {"z_score": {}, "isolation_forest": {s: {} for s in seeds}, "status": {}}
    diagnostics = {}
    for event_id, event in sorted(events.items()):
        data = load_dataset(directory / "datasets" / f"{event_id}.csv", excluded)
        scores, diagnostics[str(event_id)] = score_dataset(data, seeds, quantile)
        prediction = ~data["train"]
        ids, status = data["ids"][prediction], data["status"][prediction]
        smoothed, threshold = scores["z_score"][None]
        outcomes["z_score"][event_id] = dataset_outcome(smoothed, ids, status, threshold, event)
        for seed in seeds:
            smoothed, threshold = scores["isolation_forest"][seed]
            outcomes["isolation_forest"][seed][event_id] = dataset_outcome(
                smoothed, ids, status, threshold, event)
        outcomes["status"][event_id] = status_outcome(data, event)
        diagnostics[str(event_id)].update({"asset": event["asset"], "label": event["label"]})
        print(f"farm {letter} dataset {event_id} done", flush=True)
    labels = {k: v["label"] for k, v in events.items()}
    metrics = {"z_score": {None: farm_metrics(outcomes["z_score"], labels)},
               "isolation_forest": {s: farm_metrics(outcomes["isolation_forest"][s], labels)
                                    for s in seeds}}
    status_metrics = farm_metrics(outcomes["status"], labels) if letter in STATUS_FARMS else None
    farm_summary = summarise_farm(metrics, status_metrics)
    report = {"farm": letter, "summary": farm_summary, "status_baseline": status_metrics,
              "outcomes": {"z_score": outcomes["z_score"],
                           "isolation_forest": {str(s): o for s, o in outcomes["isolation_forest"].items()},
                           "status": outcomes["status"] if letter in STATUS_FARMS else None},
              "dataset_diagnostics": diagnostics,
              "assets": {str(k): v["asset"] for k, v in events.items()}}
    with (output_dir / f"farm-{letter}.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return farm_summary, status_metrics


def run(data_dir, output_dir, farms, seeds, quantile=THRESHOLD_QUANTILE):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    binding = Path(ml.__file__).resolve()
    summary = {"seeds": seeds, "farms": {}, "threshold_quantile": quantile,
               "protocol": "sections 9 and 9.1" if quantile == THRESHOLD_QUANTILE else "section 9.2",
               "metadata": {"script_sha256": file_hash(Path(__file__)),
                            "git_revision": git_output("rev-parse", "HEAD"),
                            "git_status": git_output("status", "--short"),
                            "python": platform.python_version(), "numpy": np.__version__,
                            "engine_repository": engine_metadata(),
                            "binding_sha256": file_hash(binding), "binding_path": str(binding),
                            "build": build_metadata(binding)}}
    for letter in farms:
        farm_summary, status_metrics = run_farm(letter, data_dir, output_dir, seeds, quantile)
        summary["farms"][letter] = {"detectors": {
            name: {k: v for k, v in d.items() if k != "per_seed"} for name, d in farm_summary.items()},
            "status_baseline": status_metrics}
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path("/mnt/shared/predictive-maintenance/raw/care/CARE_To_Compare"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--farms", nargs="+", choices=("A", "B", "C"), default=["B", "A"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--threshold-quantile", type=float, default=THRESHOLD_QUANTILE)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.farms, args.seeds, args.threshold_quantile)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
