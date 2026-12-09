"""MetroPT-3 chronological anomaly-detection benchmark (Isolation Forest vs z-score)."""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

from benchmark_nasa_classification import file_hash
from benchmark_predictive_maintenance import build_metadata, engine_metadata, git_output, ml


WINDOW_SECONDS = 600
MIN_ROWS = 48
CONFIRM = 3
LEAD_SECONDS = 24 * 3600
POST_SECONDS = 72 * 3600
FALSE_STARTS_PER_HEALTHY_DAY = 0.5
ALARM_DUTY_BUDGET = 0.02
COOLDOWN_SECONDS = 6 * 3600
MIN_STATE_WINDOWS = 200
STATES = ("off", "offloaded", "loaded")
V3_WINDOW = 3600
V3_MIN_ROWS = 288
V3_CONFIRM = 2
V3_BLOCK_SECONDS = 7 * 86400
V3_REFERENCE_SECONDS = 56 * 86400
V3_MIN_REFERENCE = 500
V3_MAX_PAIR_GAP = 15
V3_FEATURES = (
    "loaded_fraction", "motor_on_fraction", "load_cycles_per_hour", "TP3_mean", "TP3_min",
    "TP3_max", "TP3_change_per_hour_motor_off", "TP3_change_per_hour_loaded",
    "motor_current_when_on", "oil_temperature_mean",
)
ANALOG = ("TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current")
DIGITAL = ("COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level",
           "Caudal_impulses")


def epoch(text):
    return int(np.datetime64(text, "s").astype(np.int64))


# Company failure reports (UCI table); windows are approximate, not verified onsets.
EVENTS = (
    ("report-1", epoch("2020-04-18T00:00:00"), epoch("2020-04-18T23:59:00")),
    ("report-2", epoch("2020-05-29T23:30:00"), epoch("2020-05-30T06:00:00")),
    ("report-3", epoch("2020-06-05T10:00:00"), epoch("2020-06-07T14:30:00")),
    ("report-4", epoch("2020-07-15T14:30:00"), epoch("2020-07-15T19:00:00")),
)
TRAIN_END = epoch("2020-04-10T00:00:00")
VALIDATION_END = epoch("2020-06-03T00:00:00")


def load_dataset(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = list(reader)
    columns = header[2:]
    missing = [name for name in ANALOG + DIGITAL if name not in columns]
    if missing:
        raise ValueError(f"Missing MetroPT-3 columns: {missing}")
    timestamps = np.array([np.datetime64(row[1]) for row in rows]).astype("datetime64[s]")
    values = np.array([[float(value) for value in row[2:]] for row in rows])
    order = [columns.index(name) for name in ANALOG + DIGITAL]
    return timestamps.astype(np.int64), values[:, order]


def make_windows(timestamps, values, window=WINDOW_SECONDS, min_rows=MIN_ROWS):
    timestamps = np.asarray(timestamps, dtype=np.int64)
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or values.shape[1] != len(ANALOG) + len(DIGITAL)
            or len(timestamps) != len(values) or not len(values)
            or not np.isfinite(values).all() or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("Timestamps must be strictly increasing and values finite and aligned")
    bins = timestamps // window
    unique, first, counts = np.unique(bins, return_index=True, return_counts=True)
    keep = counts >= min_rows
    sums = np.add.reduceat(values, first, axis=0)
    means = sums / counts[:, None]
    centered = values - np.repeat(means, counts, axis=0)
    spread = np.sqrt(np.add.reduceat(centered ** 2, first, axis=0) / counts[:, None])
    features = np.column_stack([means[:, :len(ANALOG)], spread[:, :len(ANALOG)],
                                means[:, len(ANALOG):]])
    return unique[keep] * window, features[keep], counts[keep]


def feature_names():
    return ([f"{name}_mean" for name in ANALOG] + [f"{name}_std" for name in ANALOG]
            + [f"{name}_mean" for name in DIGITAL])


def label_windows(starts, window=WINDOW_SECONDS, events=EVENTS):
    """Return split and zone per window; zones are healthy, event or excluded."""
    starts = np.asarray(starts, dtype=np.int64)
    zones = np.full(len(starts), "healthy", dtype=object)
    for _, begin, end in events:
        event = (starts + window > begin - LEAD_SECONDS) & (starts <= end)
        excluded = (starts > end) & (starts <= end + POST_SECONDS)
        zones[event] = "event"
        zones[excluded & (zones != "event")] = "excluded"
    splits = np.where(starts < TRAIN_END, "train",
                      np.where(starts < VALIDATION_END, "validation", "test")).astype(object)
    return splits, zones


def alarm_episodes(starts, scores, threshold, window=WINDOW_SECONDS, confirm=CONFIRM, cooldown=0):
    """Indices of windows that complete `confirm` contiguous above-threshold windows."""
    starts = np.asarray(starts, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    if threshold is None or not len(starts):
        return np.array([], dtype=int)
    above = scores >= threshold
    continues = above & np.r_[False, above[:-1]] & np.r_[False, np.diff(starts) == window]
    index = np.arange(len(starts))
    run_start = np.maximum.accumulate(np.where(continues, 0, index))
    confirmed = np.flatnonzero(above & (index - run_start + 1 == confirm))
    if cooldown and len(confirmed):
        kept, last = [], None
        for i in confirmed:
            if last is None or starts[i] - last >= cooldown:
                kept.append(i)
                last = starts[i]
        confirmed = np.array(kept, dtype=int)
    return confirmed


def alarm_metrics(starts, scores, zones, threshold, events=EVENTS, window=WINDOW_SECONDS, cooldown=0,
                  confirm=CONFIRM):
    starts = np.asarray(starts, dtype=np.int64)
    zones = np.asarray(zones, dtype=object)
    lo, hi = (int(starts.min()), int(starts.max()) + window) if len(starts) else (0, 0)
    in_range = [event for event in events
                if event[2] >= lo and event[1] - LEAD_SECONDS < hi]
    indices = alarm_episodes(starts, scores, threshold, window, confirm=confirm, cooldown=cooldown)
    confirmations = (starts[indices] + window).tolist()
    false_starts = [t for t, i in zip(confirmations, indices) if zones[i] == "healthy"]
    per_event = []
    for name, begin, end in in_range:
        hits = [t for t in confirmations if begin - LEAD_SECONDS < t <= end + window]
        per_event.append({
            "event": name, "detected": bool(hits),
            "first_alarm_hours_from_report_start": (hits[0] - begin) / 3600 if hits else None,
        })
    healthy_days = float(np.sum(zones == "healthy")) * window / 86400
    delays = [e["first_alarm_hours_from_report_start"] for e in per_event if e["detected"]]
    above = np.asarray(scores, dtype=float) >= threshold if threshold is not None else np.zeros(len(zones), bool)
    fractions = {zone: float(np.mean(above[zones == zone])) if np.any(zones == zone) else None
                 for zone in ("healthy", "event")}
    enrichment = (fractions["event"] / fractions["healthy"]
                  if fractions["event"] is not None and fractions["healthy"] else None)
    return {
        "event_to_healthy_alarm_ratio": enrichment,
        "above_threshold_fraction_healthy": fractions["healthy"],
        "above_threshold_fraction_event": fractions["event"],
        "events": len(per_event), "detected": sum(e["detected"] for e in per_event),
        "healthy_days": healthy_days, "false_alarm_starts": len(false_starts),
        "false_alarms_per_healthy_day": len(false_starts) / healthy_days if healthy_days else None,
        "mean_first_alarm_hours_from_report_start": float(np.mean(delays)) if delays else None,
        "per_event": per_event,
    }


def select_threshold(starts, scores, zones, budget=FALSE_STARTS_PER_HEALTHY_DAY):
    """Lowest threshold whose validation healthy false starts fit the budget (no event labels)."""
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("False-alarm budget must be finite and nonnegative")
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Validation scores must be a nonempty finite vector")
    healthy_days = float(np.sum(np.asarray(zones, dtype=object) == "healthy")) * WINDOW_SECONDS / 86400
    if healthy_days <= 0:
        raise ValueError("Validation has no healthy windows")
    candidates = np.r_[np.unique(scores), np.nextafter(np.max(scores), np.inf)]
    for threshold in candidates:
        metrics = alarm_metrics(starts, scores, zones, float(threshold), events=())
        if metrics["false_alarm_starts"] <= budget * healthy_days:
            return float(threshold)
    raise ValueError("No validation threshold satisfies the false-alarm budget")


def z_scores(train_features, features):
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    usable = std > 1e-12
    if not usable.any():
        raise ValueError("Training features have no variation")
    return np.max(np.abs(features[:, usable] - mean[usable]) / std[usable], axis=1), usable


def run_one(output_dir, seed, starts, features, counts, data_hash, source):
    splits, zones = label_windows(starts)
    train = (splits == "train") & (zones == "healthy")
    if train.sum() < 100:
        raise ValueError("Too few healthy training windows")
    z, usable = z_scores(features[train], features)
    forest = ml.IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
    forest.fit(np.ascontiguousarray(features[train]))
    forest_scores = np.asarray(forest.anomaly_score(np.ascontiguousarray(features)))
    methods = {"z_score": z, "isolation_forest": forest_scores}
    validation = (splits == "validation")
    report_methods = {}
    for name, scores in methods.items():
        threshold = select_threshold(starts[validation], scores[validation], zones[validation])
        report_methods[name] = {"threshold": threshold, "results": {
            split: alarm_metrics(starts[splits == split], scores[splits == split],
                                 zones[splits == split], threshold)
            for split in ("validation", "test")}}
        months = np.array([str(np.datetime64(int(t), "s").astype("datetime64[M]")) for t in starts])
        report_methods[name]["alarm_window_fraction_by_month"] = {
            month: float(np.mean(scores[months == month] >= threshold))
            for month in sorted(set(months))}
    report_methods["no_alarm"] = {"threshold": None, "results": {
        split: alarm_metrics(starts[splits == split], z[splits == split],
                             zones[splits == split], None)
        for split in ("validation", "test")}}
    binding = Path(ml.__file__).resolve()
    report = {
        "seed": seed,
        "scope": "real compressor data with company failure reports; not verified onsets",
        "window": {"seconds": WINDOW_SECONDS, "min_rows": MIN_ROWS, "confirm_windows": CONFIRM},
        "features": feature_names(), "z_score_features_used": int(usable.sum()),
        "events": [{"event": n, "start": int(b), "end": int(e)} for n, b, e in EVENTS],
        "event_detection_zone": f"[start - {LEAD_SECONDS // 3600} h, end]",
        "excluded_after_event_hours": POST_SECONDS // 3600,
        "splits": {"train_before": TRAIN_END, "validation_before": VALIDATION_END},
        "window_counts": {split: int(np.sum(splits == split)) for split in ("train", "validation", "test")},
        "healthy_training_windows": int(train.sum()),
        "false_starts_per_healthy_day_budget": FALSE_STARTS_PER_HEALTHY_DAY,
        "selection": "lowest validation threshold whose healthy false episode starts fit the budget; "
                     "event labels are not used for selection",
        "isolation_forest": {"n_estimators": 100, "max_samples": "auto",
                             "random_state": seed, "n_jobs": 1},
        "methods": report_methods,
        "limitations": [
            "Dataset is unlabeled; four company failure windows are approximate and report numbering "
            "and maintenance dates are ambiguous.",
            "Only two events lie in validation and two in test; recall is not a robust estimate.",
            "Healthy periods are assumed healthy outside reported windows; unreported degradation is possible.",
            "Training covers February to early April only; seasonal drift can produce alarms.",
            "Sampling is nominally 10 s but irregular, with long gaps; windows under 80% coverage are dropped.",
        ],
        "data": {"source": source, "sha256": data_hash},
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"), "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(), "script_sha256": file_hash(Path(__file__)),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "binding_sha256": file_hash(binding), "binding_path": str(binding),
            "build": build_metadata(binding),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "windows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["window_start", "rows", "split", "zone", "z_score", "isolation_forest_score"])
        for row in zip(starts, counts, splits, zones, z, forest_scores):
            writer.writerow([int(row[0]), int(row[1]), row[2], row[3], float(row[4]), float(row[5])])
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def operating_states(starts, features):
    """off (motor current < 1 A), loaded (valve mostly energised) or offloaded."""
    names = feature_names()
    current = features[:, names.index("Motor_current_mean")]
    valve = features[:, names.index("DV_eletric_mean")]
    return np.where(current < 1.0, "off", np.where(valve >= 0.5, "loaded", "offloaded")).astype(object)


def select_threshold_v2(starts, scores, zones, budget=FALSE_STARTS_PER_HEALTHY_DAY,
                        duty=ALARM_DUTY_BUDGET, cooldown=COOLDOWN_SECONDS, window=WINDOW_SECONDS,
                        confirm=CONFIRM):
    """Lowest threshold meeting both the healthy alarm-time and false-start budgets."""
    scores = np.asarray(scores, dtype=float)
    zones = np.asarray(zones, dtype=object)
    if not len(scores) or not np.isfinite(scores).all() or budget < 0 or not 0 <= duty <= 1:
        raise ValueError("Invalid validation scores or budgets")
    healthy = np.sort(scores[zones == "healthy"])
    if not len(healthy):
        raise ValueError("Validation has no healthy windows")
    days = len(healthy) * window / 86400
    candidates = np.r_[np.unique(scores), np.nextafter(np.max(scores), np.inf)]
    above = len(healthy) - np.searchsorted(healthy, candidates, side="left")
    for threshold in candidates[above <= duty * len(healthy)]:
        metrics = alarm_metrics(starts, scores, zones, float(threshold), events=(), window=window,
                                cooldown=cooldown, confirm=confirm)
        if metrics["false_alarm_starts"] <= budget * days:
            return float(threshold)
    raise ValueError("No validation threshold satisfies the budgets")


def state_scores(features, train, states, seed):
    """Per-state z-scores and Isolation Forest scores fitted on healthy training windows."""
    z = np.full(len(features), np.nan)
    forest_scores = np.full(len(features), np.nan)
    monitored = {}
    for state in STATES:
        fit = train & (states == state)
        if fit.sum() < MIN_STATE_WINDOWS:
            monitored[state] = {"training_windows": int(fit.sum()), "monitored": False}
            continue
        target = states == state
        z[target], usable = z_scores(features[fit], features[target])
        forest = ml.IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
        forest.fit(np.ascontiguousarray(features[fit]))
        forest_scores[target] = forest.anomaly_score(np.ascontiguousarray(features[target]))
        monitored[state] = {"training_windows": int(fit.sum()), "monitored": True,
                            "z_score_features_used": int(usable.sum())}
    return z, forest_scores, monitored


def run_one_v2(output_dir, seed, starts, features, counts, data_hash, source):
    splits, zones = label_windows(starts)
    states = operating_states(starts, features)
    train = (splits == "train") & (zones == "healthy")
    z, forest_scores, monitored = state_scores(features, train, states, seed)
    valid = np.isfinite(z) & np.isfinite(forest_scores)
    report_methods = {}
    months = np.array([str(np.datetime64(int(t), "s").astype("datetime64[M]")) for t in starts])
    for name, scores in (("z_score", z), ("isolation_forest", forest_scores)):
        val = (splits == "validation") & valid
        threshold = select_threshold_v2(starts[val], scores[val], zones[val])
        results = {}
        for split in ("validation", "test"):
            index = (splits == split) & valid
            results[split] = alarm_metrics(starts[index], scores[index], zones[index], threshold,
                                           cooldown=COOLDOWN_SECONDS)
        report_methods[name] = {"threshold": threshold, "results": results,
                                "alarm_window_fraction_by_month": {
                                    month: float(np.mean(scores[valid & (months == month)] >= threshold))
                                    for month in sorted(set(months[valid]))}}
    report_methods["no_alarm"] = {"threshold": None, "results": {
        split: alarm_metrics(starts[(splits == split) & valid], z[(splits == split) & valid],
                             zones[(splits == split) & valid], None)
        for split in ("validation", "test")}}
    binding = Path(ml.__file__).resolve()
    report = {
        "protocol": 2, "seed": seed,
        "scope": "real compressor data with company failure reports; not verified onsets",
        "window": {"seconds": WINDOW_SECONDS, "min_rows": MIN_ROWS, "confirm_windows": CONFIRM},
        "features": feature_names(),
        "states": {"definition": "off: Motor_current window mean < 1 A; loaded: DV_eletric mean >= 0.5; "
                                 "otherwise offloaded", "models": monitored,
                   "window_counts": {state: int(np.sum(states == state)) for state in STATES}},
        "events": [{"event": n, "start": int(b), "end": int(e)} for n, b, e in EVENTS],
        "event_detection_zone": f"[start - {LEAD_SECONDS // 3600} h, end]",
        "excluded_after_event_hours": POST_SECONDS // 3600,
        "splits": {"train_before": TRAIN_END, "validation_before": VALIDATION_END},
        "budgets": {"healthy_alarm_window_fraction": ALARM_DUTY_BUDGET,
                    "false_starts_per_healthy_day": FALSE_STARTS_PER_HEALTHY_DAY,
                    "cooldown_hours": COOLDOWN_SECONDS // 3600},
        "selection": "lowest validation threshold meeting both budgets; event labels are not used",
        "isolation_forest": {"n_estimators": 100, "max_samples": "auto",
                             "random_state": seed, "n_jobs": 1},
        "methods": report_methods,
        "limitations": [
            "Dataset is unlabeled; four company failure windows are approximate and report numbering "
            "and maintenance dates are ambiguous.",
            "Only two events lie in validation and two in test; recall is not a robust estimate.",
            "Protocol 2 was written after seeing protocol 1 results on the same test period.",
            "Training covers February to early April only; no refit, so seasonal drift remains.",
            "Windows with less than 80% sampling coverage are dropped.",
        ],
        "data": {"source": source, "sha256": data_hash},
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"), "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(), "script_sha256": file_hash(Path(__file__)),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "binding_sha256": file_hash(binding), "binding_path": str(binding),
            "build": build_metadata(binding),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "windows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["window_start", "rows", "split", "zone", "state", "z_score", "isolation_forest_score"])
        for row in zip(starts, counts, splits, zones, states, z, forest_scores):
            writer.writerow([int(row[0]), int(row[1]), row[2], row[3], row[4],
                             float(row[5]) if np.isfinite(row[5]) else "",
                             float(row[6]) if np.isfinite(row[6]) else ""])
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def make_windows_v3(timestamps, values, window=V3_WINDOW, min_rows=V3_MIN_ROWS):
    """Hourly cycle-aware features; rate and current features are NaN when nothing qualifies."""
    timestamps = np.asarray(timestamps, dtype=np.int64)
    values = np.asarray(values, dtype=float)
    if (values.ndim != 2 or values.shape[1] != len(ANALOG) + len(DIGITAL)
            or len(timestamps) != len(values) or not len(values)
            or not np.isfinite(values).all() or np.any(np.diff(timestamps) <= 0)):
        raise ValueError("Timestamps must be strictly increasing and values finite and aligned")
    tp3 = values[:, ANALOG.index("TP3")]
    current = values[:, ANALOG.index("Motor_current")]
    oil = values[:, ANALOG.index("Oil_temperature")]
    loaded = values[:, len(ANALOG) + DIGITAL.index("DV_eletric")] > 0.5
    on = current >= 1.0
    bins = timestamps // window
    unique, first, counts = np.unique(bins, return_index=True, return_counts=True)
    same = np.r_[False, bins[1:] == bins[:-1]]
    pair = same & (np.r_[0, np.diff(timestamps)] <= V3_MAX_PAIR_GAP)
    previous = lambda x: np.r_[x[:1], x[:-1]]
    delta = np.r_[0.0, np.diff(tp3)]
    gap = np.r_[0.0, np.diff(timestamps)].astype(float)
    off_pair = pair & ~on & ~previous(on)
    loaded_pair = pair & loaded & previous(loaded)
    total = lambda x: np.add.reduceat(x.astype(float), first)
    rate = lambda mask: np.divide(total(np.where(mask, delta, 0.0)) * 3600.0,
                                  total(np.where(mask, gap, 0.0)),
                                  out=np.full(len(first), np.nan), where=total(np.where(mask, gap, 0.0)) > 0)
    on_rows = total(on)
    features = np.column_stack([
        total(loaded) / counts, on_rows / counts,
        total(same & loaded & ~previous(loaded)) * (3600.0 / window),
        total(tp3) / counts, np.minimum.reduceat(tp3, first), np.maximum.reduceat(tp3, first),
        rate(off_pair), rate(loaded_pair),
        np.divide(total(np.where(on, current, 0.0)), on_rows, out=np.full(len(first), np.nan),
                  where=on_rows > 0),
        total(oil) / counts,
    ])
    keep = counts >= min_rows
    return unique[keep] * window, features[keep], counts[keep]


def reference_mask(starts, zones, block_start, reference=V3_REFERENCE_SECONDS, window=V3_WINDOW):
    """Healthy windows that ended before the block, within the reference span."""
    starts = np.asarray(starts, dtype=np.int64)
    return ((starts + window <= block_start) & (starts >= block_start - reference)
            & (np.asarray(zones, dtype=object) == "healthy"))


def rolling_scores(starts, features, zones, seed, first_block=TRAIN_END):
    """Score windows from first_block on, one block at a time, from past healthy windows only."""
    z = np.full(len(starts), np.nan)
    forest_scores = np.full(len(starts), np.nan)
    imputed = np.zeros(len(starts), dtype=bool)
    blocks = []
    last = int(starts.max())
    block_start = first_block
    while block_start <= last:
        target = (starts >= block_start) & (starts < block_start + V3_BLOCK_SECONDS)
        reference = reference_mask(starts, zones, block_start)
        info = {"block_start": int(block_start), "reference_windows": int(reference.sum()),
                "target_windows": int(target.sum()), "scored": False}
        if target.any() and reference.sum() >= V3_MIN_REFERENCE:
            ref = features[reference]
            fill = np.nan_to_num(np.nanmedian(ref, axis=0), nan=0.0)
            ref = np.where(np.isnan(ref), fill, ref)
            data = features[target]
            imputed[target] = np.isnan(data).any(axis=1)
            data = np.where(np.isnan(data), fill, data)
            z[target], _ = z_scores(ref, data)
            forest = ml.IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
            forest.fit(np.ascontiguousarray(ref))
            forest_scores[target] = forest.anomaly_score(np.ascontiguousarray(data))
            info["scored"] = True
        blocks.append(info)
        block_start += V3_BLOCK_SECONDS
    return z, forest_scores, imputed, blocks


def chance_detection_rate(starts, zones, confirmations, duration, window=V3_WINDOW):
    """Share of all-healthy intervals of the given length that contain a confirmation."""
    starts = np.asarray(starts, dtype=np.int64)
    healthy = np.asarray(zones, dtype=object) == "healthy"
    confirmations = np.asarray(confirmations, dtype=np.int64)
    hits = total = 0
    for begin in range(int(starts.min()), int(starts.max()) + window, window):
        end = begin + duration
        covered = (starts + window > begin) & (starts < end)
        if not covered.any() or not healthy[covered].all():
            continue
        total += 1
        hits += bool(np.any((confirmations > begin) & (confirmations <= end + window)))
    return hits / total if total else None


def informative_v3(test):
    return bool(test["above_threshold_fraction_healthy"] is not None
                and test["above_threshold_fraction_healthy"] <= 0.05
                and test["event_to_healthy_alarm_ratio"] is not None
                and test["event_to_healthy_alarm_ratio"] >= 5
                and test["detected"] >= 1
                and test["false_alarms_per_healthy_day"] is not None
                and test["false_alarms_per_healthy_day"] <= 1.0)


def run_one_v3(output_dir, seed, starts, features, counts, data_hash, source):
    splits, zones = label_windows(starts, window=V3_WINDOW)
    z, forest_scores, imputed, blocks = rolling_scores(starts, features, zones, seed)
    valid = np.isfinite(z) & np.isfinite(forest_scores)
    report_methods = {}
    kwargs = {"window": V3_WINDOW, "cooldown": COOLDOWN_SECONDS, "confirm": V3_CONFIRM}
    for name, scores in (("z_score", z), ("isolation_forest", forest_scores)):
        val = (splits == "validation") & valid
        threshold = select_threshold_v2(starts[val], scores[val], zones[val],
                                        window=V3_WINDOW, confirm=V3_CONFIRM)
        results = {}
        for split in ("validation", "test"):
            index = (splits == split) & valid
            results[split] = alarm_metrics(starts[index], scores[index], zones[index], threshold, **kwargs)
        test = (splits == "test") & valid
        indices = alarm_episodes(starts[test], scores[test], threshold, V3_WINDOW,
                                 confirm=V3_CONFIRM, cooldown=COOLDOWN_SECONDS)
        confirmations = starts[test][indices] + V3_WINDOW
        chance = {}
        for event, begin, end in EVENTS:
            if begin >= VALIDATION_END:
                chance[event] = {
                    "report_window": chance_detection_rate(starts[test], zones[test], confirmations, end - begin),
                    "detection_zone": chance_detection_rate(starts[test], zones[test], confirmations,
                                                            end - begin + LEAD_SECONDS),
                }
        report_methods[name] = {"threshold": threshold, "results": results,
                                "chance_detection_rate_test": chance,
                                "informative": informative_v3(results["test"])}
    report_methods["no_alarm"] = {"threshold": None, "results": {
        split: alarm_metrics(starts[(splits == split) & valid], z[(splits == split) & valid],
                             zones[(splits == split) & valid], None, window=V3_WINDOW)
        for split in ("validation", "test")}}
    coverage = {split: {"windows": int(np.sum(splits == split)),
                        "scored": int(np.sum((splits == split) & valid)),
                        "imputed": int(np.sum((splits == split) & valid & imputed))}
                for split in ("validation", "test")}
    binding = Path(ml.__file__).resolve()
    report = {
        "protocol": 3, "seed": seed,
        "scope": "real compressor data with company failure reports; not verified onsets",
        "window": {"seconds": V3_WINDOW, "min_rows": V3_MIN_ROWS, "confirm_windows": V3_CONFIRM},
        "features": list(V3_FEATURES),
        "rolling_reference": {"block_days": V3_BLOCK_SECONDS // 86400,
                              "reference_days": V3_REFERENCE_SECONDS // 86400,
                              "min_reference_windows": V3_MIN_REFERENCE, "blocks": blocks},
        "coverage": coverage,
        "events": [{"event": n, "start": int(b), "end": int(e)} for n, b, e in EVENTS],
        "event_detection_zone": f"[start - {LEAD_SECONDS // 3600} h, end]",
        "excluded_after_event_hours": POST_SECONDS // 3600,
        "splits": {"train_before": TRAIN_END, "validation_before": VALIDATION_END},
        "budgets": {"healthy_alarm_window_fraction": ALARM_DUTY_BUDGET,
                    "false_starts_per_healthy_day": FALSE_STARTS_PER_HEALTHY_DAY,
                    "cooldown_hours": COOLDOWN_SECONDS // 3600},
        "selection": "lowest validation threshold meeting both budgets; event labels are not used",
        "isolation_forest": {"n_estimators": 100, "max_samples": "auto",
                             "random_state": seed, "n_jobs": 1},
        "methods": report_methods,
        "limitations": [
            "Dataset is unlabeled; four company failure windows are approximate and report numbering "
            "and maintenance dates are ambiguous.",
            "Only two events lie in validation and two in test; recall is not a robust estimate.",
            "Protocol 3 was written after protocols 1 and 2 were evaluated on the same test events.",
            "Rolling references can absorb slow degradation or unreported faults as normal.",
        ],
        "data": {"source": source, "sha256": data_hash},
        "environment": {
            "git_revision": git_output("rev-parse", "HEAD"), "git_status": git_output("status", "--short"),
            "engine_repository": engine_metadata(), "script_sha256": file_hash(Path(__file__)),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "binding_sha256": file_hash(binding), "binding_path": str(binding),
            "build": build_metadata(binding),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "windows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["window_start", "rows", "split", "zone", "imputed", "z_score",
                         "isolation_forest_score", *V3_FEATURES])
        for index in range(len(starts)):
            writer.writerow([int(starts[index]), int(counts[index]), splits[index], zones[index],
                             int(imputed[index]),
                             float(z[index]) if valid[index] else "",
                             float(forest_scores[index]) if valid[index] else "",
                             *[float(v) if np.isfinite(v) else "" for v in features[index]]])
    with (output_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def run(data_path, output_dir, seeds, protocol=1):
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    timestamps, values = load_dataset(data_path)
    starts, features, counts = (make_windows_v3 if protocol == 3 else make_windows)(timestamps, values)
    data_hash = file_hash(data_path)
    run_seed = {1: run_one, 2: run_one_v2, 3: run_one_v3}[protocol]
    runs = [run_seed(output_dir / f"seed-{seed}", seed, starts, features, counts, data_hash,
                    data_path.name) for seed in seeds]
    summary = {"seeds": seeds, "limitations": runs[0]["limitations"], "methods": {}}
    for name in ("z_score", "isolation_forest", "no_alarm"):
        summary["methods"][name] = {
            split: [{"seed": seed, **{k: v for k, v in r["methods"][name]["results"][split].items()
                                      if k != "per_event"},
                     "threshold": r["methods"][name]["threshold"],
                     "per_event": r["methods"][name]["results"][split]["per_event"]}
                    for seed, r in zip(seeds, runs)]
            for split in ("validation", "test")}
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=Path(
        "/mnt/shared/predictive-maintenance/raw/metropt3/MetroPT3(AirCompressor).csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()
    run(args.data_file, args.output_dir, args.seeds, args.protocol)
    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
