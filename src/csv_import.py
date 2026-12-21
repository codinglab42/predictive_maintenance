"""Explicit, bounded CSV adapters for the application data contract."""

from __future__ import annotations

import csv
from datetime import datetime
import math
from pathlib import Path
from typing import Mapping

from src.dashboard_contract import normalize_dashboard_contract


MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_CSV_DATA_ROWS = 100_000
MAX_TABULAR_FEATURES = 128
_TEMPORAL_FIELDS = {
    "asset_id",
    "timestamp",
    "signal_name",
    "value",
    "sensor_id",
    "observation_id",
    "unit",
    "quality_status",
}
_REQUIRED_TEMPORAL_FIELDS = {"asset_id", "timestamp", "signal_name", "value"}
_OPTIONAL_TEMPORAL_FIELDS = ("sensor_id", "observation_id", "unit", "quality_status")
_TABULAR_SPLIT_STRATEGIES = {
    "grouped_by_asset",
    "chronological",
    "stratified_random",
}
_TABULAR_LABEL_NATURES = {"observed", "proxy", "synthetic"}


def validate_tabular_training_profile(profile: Mapping[str, object]) -> dict[str, object]:
    """Validate and canonicalize a versioned tabular training profile."""
    if not isinstance(profile, Mapping):
        raise ValueError("tabular training profile must be a mapping")
    if profile.get("profile_version") != "0.2.0":
        raise ValueError("unsupported tabular profile version")
    if profile.get("task") != "classification":
        raise ValueError("the 0.2.0 tabular profile supports classification only")

    feature_columns = profile.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("tabular profile requires at least one feature column")
    if len(feature_columns) > MAX_TABULAR_FEATURES:
        raise ValueError(
            f"tabular profile exceeds the {MAX_TABULAR_FEATURES}-feature limit"
        )
    if any(not isinstance(column, str) or not column.strip() for column in feature_columns):
        raise ValueError("feature column names must be non-empty strings")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature columns must be distinct")

    target_column = profile.get("target_column")
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("tabular profile requires a target_column")
    if target_column in feature_columns:
        raise ValueError("target column must not also be a feature column")

    class_mapping = profile.get("class_mapping")
    if not isinstance(class_mapping, Mapping) or len(class_mapping) != 2:
        raise ValueError("tabular classification profile requires class_mapping with two classes")
    canonical_class_mapping: dict[str, float] = {}
    for label, numeric_label in class_mapping.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("class mapping labels must be non-empty strings")
        if isinstance(numeric_label, bool) or not isinstance(numeric_label, (int, float)):
            raise ValueError("class mapping values must be finite numeric labels")
        numeric_value = float(numeric_label)
        if not math.isfinite(numeric_value):
            raise ValueError("class mapping values must be finite numeric labels")
        canonical_class_mapping[label] = numeric_value
    if len(set(canonical_class_mapping.values())) != 2:
        raise ValueError("class mapping values must identify two distinct classes")

    group_column = profile.get("group_column")
    if group_column is not None:
        if not isinstance(group_column, str) or not group_column.strip():
            raise ValueError("group_column must be a non-empty string or null")
        if group_column in feature_columns or group_column == target_column:
            raise ValueError("group column must be distinct from feature and target columns")

    time_column = profile.get("time_column")
    if time_column is not None:
        if not isinstance(time_column, str) or not time_column.strip():
            raise ValueError("time_column must be a non-empty string or null")
        if time_column in feature_columns or time_column == target_column:
            raise ValueError("time column must be distinct from feature and target columns")

    excluded_columns = profile.get("excluded_columns", [])
    if not isinstance(excluded_columns, list):
        raise ValueError("excluded_columns must be a list")
    if any(not isinstance(column, str) or not column.strip() for column in excluded_columns):
        raise ValueError("excluded column names must be non-empty strings")
    if len(set(excluded_columns)) != len(excluded_columns):
        raise ValueError("excluded columns must be distinct")

    if profile.get("missing_values") != "reject":
        raise ValueError("tabular profile requires missing_values='reject'")

    label_nature = profile.get("label_nature")
    if label_nature not in _TABULAR_LABEL_NATURES:
        raise ValueError(
            "label_nature must be one of: " + ", ".join(sorted(_TABULAR_LABEL_NATURES))
        )

    split = profile.get("split")
    if not isinstance(split, Mapping):
        raise ValueError("tabular profile requires an explicit split configuration")
    strategy = split.get("strategy")
    if strategy not in _TABULAR_SPLIT_STRATEGIES:
        raise ValueError(
            "unsupported split strategy; use grouped_by_asset, chronological, or stratified_random"
        )
    if strategy == "grouped_by_asset" and group_column is None:
        raise ValueError("grouped_by_asset split requires group_column")
    if strategy == "chronological" and time_column is None:
        raise ValueError("chronological split requires time_column")

    seed = split.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("split seed must be a non-negative integer")

    fractions: dict[str, float] = {}
    for name in ("train_fraction", "validation_fraction", "test_fraction"):
        value = split.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"split {name} must be numeric")
        fraction = float(value)
        if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise ValueError(f"split {name} must be finite and between 0 and 1")
        fractions[name] = fraction
    if not math.isclose(
        sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("split fractions must sum to 1")

    canonical = dict(profile)
    canonical["profile_version"] = "0.2.0"
    canonical["feature_columns"] = list(feature_columns)
    canonical["target_column"] = target_column
    canonical["class_mapping"] = canonical_class_mapping
    canonical["group_column"] = group_column
    canonical["time_column"] = time_column
    canonical["excluded_columns"] = list(excluded_columns)
    canonical["missing_values"] = "reject"
    canonical["split"] = {
        "strategy": strategy,
        "seed": seed,
        **fractions,
    }
    return canonical


def validate_regression_profile(profile: Mapping[str, object]) -> dict[str, object]:
    """Validate and canonicalize a 0.3.0 continuous-regression or RUL profile."""
    if not isinstance(profile, Mapping):
        raise ValueError("regression profile must be a mapping")
    if profile.get("profile_version") != "0.3.0":
        raise ValueError("unsupported regression profile version")
    if profile.get("task") != "regression":
        raise ValueError("task must be regression")

    target_type = profile.get("target_type")
    if target_type not in {"continuous_generic", "rul"}:
        raise ValueError("target_type must be continuous_generic or rul")

    feature_columns = profile.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("regression profile requires at least one feature column")
    if len(feature_columns) > MAX_TABULAR_FEATURES:
        raise ValueError(
            f"regression profile exceeds the {MAX_TABULAR_FEATURES}-feature limit"
        )
    if any(not isinstance(column, str) or not column.strip() for column in feature_columns):
        raise ValueError("feature column names must be non-empty strings")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature columns must be distinct")

    target_column = profile.get("target_column")
    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("regression profile requires a target_column")
    if target_column in feature_columns:
        raise ValueError("target column must not also be a feature column")

    group_column = profile.get("group_column")
    time_column = profile.get("time_column")
    if not isinstance(group_column, str) or not group_column.strip():
        raise ValueError("regression profile requires group_column")
    if not isinstance(time_column, str) or not time_column.strip():
        raise ValueError("regression profile requires time_column")
    if group_column in feature_columns or group_column == target_column:
        raise ValueError("group column must be distinct from feature and target columns")
    if time_column in feature_columns or time_column == target_column:
        raise ValueError("time column must be distinct from feature and target columns")

    label_nature = profile.get("label_nature")
    if label_nature not in {"observed", "proxy", "synthetic"}:
        raise ValueError("label_nature must be observed, proxy or synthetic")
    if profile.get("missing_values") != "reject":
        raise ValueError("regression profile requires missing_values='reject'")

    horizon = profile.get("horizon")
    if target_type == "continuous_generic":
        if horizon not in {None, "not_applicable"}:
            raise ValueError(
                "generic continuous regression horizon must be not_applicable"
            )
        target_unit = profile.get("target_unit")
        if not isinstance(target_unit, str) or not target_unit.strip():
            raise ValueError("continuous regression profile requires target_unit")
        horizon = "not_applicable"
    else:
        if not isinstance(horizon, Mapping):
            raise ValueError("RUL profile requires an explicit horizon object")
        if not horizon.get("unit") or not horizon.get("event"):
            raise ValueError("RUL horizon requires unit and event")
        horizon = dict(horizon)
        target_unit = str(horizon["unit"])

    split = profile.get("split")
    if not isinstance(split, Mapping):
        raise ValueError("regression profile requires an explicit split configuration")
    strategy = split.get("strategy")
    if target_type == "rul":
        if strategy != "grouped_by_asset":
            raise ValueError("RUL split strategy must be grouped_by_asset")
    elif strategy not in {"grouped_by_asset", "chronological"}:
        raise ValueError("continuous regression split must use grouped_by_asset or chronological")
    seed = split.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("split seed must be a non-negative integer")
    fractions = {}
    for name in ("train_fraction", "validation_fraction", "test_fraction"):
        value = split.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"split {name} must be numeric")
        fraction = float(value)
        if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
            raise ValueError(f"split {name} must be finite and between 0 and 1")
        fractions[name] = fraction
    if not math.isclose(sum(fractions.values()), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split fractions must sum to 1")

    canonical = dict(profile)
    canonical["profile_version"] = "0.3.0"
    canonical["task"] = "regression"
    canonical["target_type"] = target_type
    canonical["feature_columns"] = list(feature_columns)
    canonical["target_column"] = target_column
    canonical["group_column"] = group_column
    canonical["time_column"] = time_column
    canonical["label_nature"] = label_nature
    canonical["target_unit"] = target_unit
    canonical["missing_values"] = "reject"
    canonical["horizon"] = horizon
    canonical["split"] = {
        "strategy": strategy,
        "seed": seed,
        **fractions,
    }

    if target_type == "rul":
        canonical["rul_horizon_bins"] = _canonicalize_rul_horizon_bins(
            profile.get("rul_horizon_bins"),
            target_unit,
        )
        rul_derivation = profile.get("rul_derivation")
        if rul_derivation not in {"derived", "provided"}:
            raise ValueError("rul_derivation must be derived or provided")
        tolerance = profile.get("rul_tolerance")
        if not isinstance(tolerance, Mapping):
            raise ValueError("RUL profile requires rul_tolerance")
        tolerance_type = tolerance.get("type")
        tolerance_value = tolerance.get("value")
        if tolerance_type != "absolute":
            raise ValueError("rul_tolerance type must be absolute")
        if (
            isinstance(tolerance_value, bool)
            or not isinstance(tolerance_value, (int, float))
            or not math.isfinite(float(tolerance_value))
            or float(tolerance_value) < 0.0
        ):
            raise ValueError("rul_tolerance value must be finite and non-negative")
        if tolerance.get("unit") != target_unit:
            raise ValueError("absolute rul_tolerance unit must match the target unit")
        censored_policy = profile.get("censored_policy")
        if censored_policy not in {"exclude_with_count", "reject_file"}:
            raise ValueError("censored_policy must be exclude_with_count or reject_file")
        negative_policy = profile.get("negative_rul_policy")
        if negative_policy not in {"reject_file", "drop_and_count"}:
            raise ValueError("negative_rul_policy must be reject_file or drop_and_count")
        canonical["rul_derivation"] = rul_derivation
        canonical["rul_tolerance"] = dict(tolerance)
        canonical["censored_policy"] = censored_policy
        canonical["negative_rul_policy"] = negative_policy
        if profile.get("rul_cap") is not None:
            cap = profile["rul_cap"]
            if (
                isinstance(cap, bool)
                or not isinstance(cap, (int, float))
                or not math.isfinite(float(cap))
                or float(cap) < 0.0
            ):
                raise ValueError("rul_cap must be finite and non-negative")
            canonical["rul_cap"] = float(cap)
        else:
            canonical["rul_cap"] = None
    elif profile.get("rul_horizon_bins"):
        raise ValueError("rul_horizon_bins can only be used for RUL profiles")
    return canonical


def _canonicalize_rul_horizon_bins(
    value: object,
    unit: str,
) -> list[dict[str, object]]:
    if value is None or value == []:
        return [{"lower": 0.0, "upper": None, "unit": unit}]
    if not isinstance(value, list):
        raise ValueError("rul_horizon_bins must be a list")

    bins: list[dict[str, object]] = []
    expected_lower = 0.0
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"RUL horizon bin {index + 1} must be an object")
        lower = item.get("lower")
        upper = item.get("upper")
        bin_unit = item.get("unit")
        if (
            isinstance(lower, bool)
            or not isinstance(lower, (int, float))
            or not math.isfinite(float(lower))
            or float(lower) < 0.0
        ):
            raise ValueError(f"RUL horizon bin {index + 1} lower must be finite and non-negative")
        lower_value = float(lower)
        if not math.isclose(lower_value, expected_lower, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("RUL horizon bins must be ordered, contiguous, and start at zero")
        if upper is None:
            upper_value = None
        elif (
            isinstance(upper, bool)
            or not isinstance(upper, (int, float))
            or not math.isfinite(float(upper))
            or float(upper) <= lower_value
        ):
            raise ValueError(
                f"RUL horizon bin {index + 1} upper must exceed lower or be null"
            )
        else:
            upper_value = float(upper)
        if bin_unit != unit:
            raise ValueError(f"RUL horizon bin {index + 1} unit must match the RUL unit")
        if upper_value is None and index != len(value) - 1:
            raise ValueError("an unbounded RUL horizon bin must be last")
        bins.append(
            {
                "lower": lower_value,
                "upper": upper_value,
                "unit": unit,
            }
        )
        if upper_value is not None:
            expected_lower = upper_value

    if bins[-1]["upper"] is not None:
        bins.append(
            {
                "lower": bins[-1]["upper"],
                "upper": None,
                "unit": unit,
            }
        )
    return bins


def import_tabular_regression_csv(
    path: Path,
    profile: Mapping[str, object],
) -> dict[str, object]:
    """Validate and load a bounded tabular CSV for continuous regression or RUL."""
    canonical = validate_regression_profile(profile)
    try:
        file_size = path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect CSV file {path}: {error}") from error
    if file_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV file exceeds the {MAX_CSV_BYTES}-byte limit")
    if not path.is_file():
        raise ValueError(f"source CSV is not a regular file: {path}")

    feature_columns = canonical["feature_columns"]
    target_column = canonical["target_column"]
    group_column = canonical["group_column"]
    time_column = canonical["time_column"]
    required_columns = set(feature_columns) | {target_column, group_column, time_column}
    for forbidden in ({time_column, group_column, target_column} if canonical["target_type"] == "rul" else set()):
        if forbidden in feature_columns:
            raise ValueError(
                f"RUL feature collision is not allowed: {forbidden}"
            )

    if canonical["target_type"] == "rul" and canonical["rul_derivation"] == "derived":
        event_column = canonical.get("event_time_column")
        if not isinstance(event_column, str) or not event_column.strip():
            raise ValueError("derived RUL profile requires event_time_column")
        if event_column in set(feature_columns) | {
            target_column,
            group_column,
            time_column,
        }:
            raise ValueError("event_time_column must be distinct from features, target, asset and time")
        required_columns.add(event_column)
    else:
        event_column = None

    rows: list[dict[str, object]] = []
    censored_count = 0
    negative_count = 0
    cap_count = 0
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("CSV file is empty; a header row is required") from error
            if not header or any(not name for name in header):
                raise ValueError("CSV header contains an empty column name")
            if len(set(header)) != len(header):
                raise ValueError("CSV header contains duplicate column names")
            missing_columns = sorted(required_columns - set(header))
            if missing_columns:
                raise ValueError(
                    "CSV is missing profile columns: " + ", ".join(missing_columns)
                )
            indices = {column: header.index(column) for column in required_columns}

            row_count = 0
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                row_count += 1
                if row_count > MAX_CSV_DATA_ROWS:
                    raise ValueError(
                        f"CSV exceeds the {MAX_CSV_DATA_ROWS}-row data limit"
                    )
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV line {line_number} has {len(row)} fields; expected {len(header)}"
                    )

                record: dict[str, object] = {}
                for column in feature_columns:
                    text = row[indices[column]].strip()
                    if not text:
                        raise ValueError(
                            f"CSV line {line_number} has a missing feature value for {column}"
                        )
                    try:
                        value = float(text)
                    except ValueError as error:
                        raise ValueError(
                            f"CSV line {line_number} has a non-numeric feature {column}"
                        ) from error
                    if not math.isfinite(value):
                        raise ValueError(
                            f"CSV line {line_number} has a non-finite feature {column}"
                        )
                    record[column] = value

                group = row[indices[group_column]].strip()
                time_value = row[indices[time_column]].strip()
                if not group:
                    raise ValueError(f"CSV line {line_number} has a missing group value")
                if not time_value:
                    raise ValueError(f"CSV line {line_number} has a missing time value")
                record[group_column] = group
                record[time_column] = time_value

                if canonical["target_type"] == "rul" and canonical["rul_derivation"] == "derived":
                    timestamp_text = time_value
                    event_text = row[indices[event_column]].strip()
                    if not event_text:
                        censored_count += 1
                        if canonical["censored_policy"] == "reject_file":
                            raise ValueError(
                                f"CSV line {line_number} contains censored RUL data"
                            )
                        continue
                    try:
                        timestamp_value = datetime.fromisoformat(
                            timestamp_text.replace("Z", "+00:00")
                        )
                        event_value = datetime.fromisoformat(
                            event_text.replace("Z", "+00:00")
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"CSV line {line_number} has invalid RUL timestamp: {error}"
                        ) from error
                    delta = event_value - timestamp_value
                    target_value = delta.total_seconds()
                    unit = canonical["horizon"]["unit"]
                    if unit == "minutes":
                        target_value /= 60.0
                    elif unit == "hours":
                        target_value /= 3600.0
                    elif unit == "days":
                        target_value /= 86400.0
                else:
                    target_text = row[indices[target_column]].strip()
                    if not target_text:
                        raise ValueError(
                            f"CSV line {line_number} has a missing target value"
                        )
                    try:
                        target_value = float(target_text)
                    except ValueError as error:
                        raise ValueError(
                            f"CSV line {line_number} has a non-numeric target"
                        ) from error
                    if not math.isfinite(target_value):
                        raise ValueError(
                            f"CSV line {line_number} has a non-finite target"
                        )

                if target_value < 0.0:
                    negative_count += 1
                    if (
                        canonical["target_type"] == "rul"
                        and canonical["negative_rul_policy"] == "reject_file"
                    ):
                        raise ValueError(
                            f"CSV line {line_number} has negative RUL"
                        )
                    continue
                if canonical["target_type"] == "rul" and canonical["rul_derivation"] == "derived":
                    tolerance = float(canonical["rul_tolerance"]["value"])
                    target_text = row[indices[target_column]].strip()
                    if target_text:
                        try:
                            declared_target = float(target_text)
                        except ValueError as error:
                            raise ValueError(
                                f"CSV line {line_number} has a non-numeric declared RUL"
                            ) from error
                        if abs(declared_target - target_value) > tolerance:
                            raise ValueError(
                                f"CSV line {line_number} has RUL inconsistent with event_time"
                            )
                if canonical["target_type"] == "rul" and canonical["rul_cap"] is not None:
                    cap = float(canonical["rul_cap"])
                    record["rul_original_target"] = target_value
                    if target_value > cap:
                        target_value = cap
                        cap_count += 1

                record[target_column] = target_value
                rows.append(record)
    except UnicodeDecodeError as error:
        raise ValueError(f"CSV file is not valid UTF-8: {path}") from error
    except csv.Error as error:
        raise ValueError(f"invalid CSV syntax in {path}: {error}") from error
    except OSError as error:
        raise OSError(f"could not read CSV file {path}: {error}") from error

    if not rows:
        raise ValueError("CSV contains no usable data rows")
    return {
        "contract_version": "0.3.0",
        "dataset_type": "tabular_training",
        "profile": canonical,
        "rows": rows,
        "row_count": len(rows),
        "validation": {
            "rejected_count": negative_count + censored_count,
            "censored_count": censored_count,
            "negative_count": negative_count,
            "cap_count": cap_count,
        },
    }


def import_tabular_training_csv(
    path: Path,
    profile: Mapping[str, object],
) -> dict[str, object]:
    """Validate and load a bounded tabular CSV for supervised classification."""
    if not isinstance(profile, Mapping):
        raise ValueError("tabular training profile must be a mapping")
    task = profile.get("task")
    if task == "regression":
        return import_tabular_regression_csv(path, profile)
    canonical = validate_tabular_training_profile(profile)
    try:
        file_size = path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect CSV file {path}: {error}") from error
    if file_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV file exceeds the {MAX_CSV_BYTES}-byte limit")
    if not path.is_file():
        raise ValueError(f"source CSV is not a regular file: {path}")

    feature_columns = canonical["feature_columns"]
    target_column = canonical["target_column"]
    group_column = canonical["group_column"]
    time_column = canonical["time_column"]
    required_columns = set(feature_columns) | {target_column}
    if group_column is not None:
        required_columns.add(group_column)
    if time_column is not None:
        required_columns.add(time_column)

    rows: list[dict[str, object]] = []
    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("CSV file is empty; a header row is required") from error
            if not header or any(not name for name in header):
                raise ValueError("CSV header contains an empty column name")
            if len(set(header)) != len(header):
                raise ValueError("CSV header contains duplicate column names")
            missing_columns = sorted(required_columns - set(header))
            if missing_columns:
                raise ValueError(
                    "CSV is missing profile columns: " + ", ".join(missing_columns)
                )
            indices = {column: header.index(column) for column in required_columns}

            row_count = 0
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                row_count += 1
                if row_count > MAX_CSV_DATA_ROWS:
                    raise ValueError(
                        f"CSV exceeds the {MAX_CSV_DATA_ROWS}-row data limit"
                    )
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV line {line_number} has {len(row)} fields; expected {len(header)}"
                    )

                record: dict[str, object] = {}
                for column in feature_columns:
                    text = row[indices[column]].strip()
                    if not text:
                        raise ValueError(
                            f"CSV line {line_number} has a missing feature value for {column}"
                        )
                    try:
                        value = float(text)
                    except ValueError as error:
                        raise ValueError(
                            f"CSV line {line_number} has a non-numeric feature {column}"
                        ) from error
                    if not math.isfinite(value):
                        raise ValueError(
                            f"CSV line {line_number} has a non-finite feature {column}"
                        )
                    record[column] = value

                target = row[indices[target_column]].strip()
                if not target:
                    raise ValueError(
                        f"CSV line {line_number} has a missing target value"
                    )
                class_mapping = canonical["class_mapping"]
                if target not in class_mapping:
                    raise ValueError(
                        f"CSV line {line_number} has target {target!r} absent from class_mapping"
                    )
                record[target_column] = float(class_mapping[target])
                if group_column is not None:
                    group = row[indices[group_column]].strip()
                    if not group:
                        raise ValueError(
                            f"CSV line {line_number} has a missing group value"
                        )
                    record[group_column] = group
                if time_column is not None:
                    time_value = row[indices[time_column]].strip()
                    if not time_value:
                        raise ValueError(
                            f"CSV line {line_number} has a missing time value"
                        )
                    record[time_column] = time_value
                rows.append(record)
    except UnicodeDecodeError as error:
        raise ValueError(f"CSV file is not valid UTF-8: {path}") from error
    except csv.Error as error:
        raise ValueError(f"invalid CSV syntax in {path}: {error}") from error
    except OSError as error:
        raise OSError(f"could not read CSV file {path}: {error}") from error

    if not rows:
        raise ValueError("CSV contains no data rows")
    return {
        "contract_version": "0.2.0",
        "dataset_type": "tabular_training",
        "profile": canonical,
        "rows": rows,
        "row_count": len(rows),
        "validation": {"rejected_count": 0},
    }


def import_temporal_observations_csv(
    path: Path,
    column_mapping: Mapping[str, str],
    scenario: Mapping[str, object],
    *,
    timezone_convention: str | None = None,
) -> dict[str, object]:
    """Convert explicitly mapped observation rows into dashboard contract 0.2.0."""
    mapping = _validate_mapping(column_mapping)
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario metadata must be a mapping")
    scenario_id = scenario.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("scenario metadata requires a non-empty scenario_id")
    scenario_type = scenario.get("scenario_type")
    if not isinstance(scenario_type, str) or scenario_type not in {"historical", "simulated"}:
        raise ValueError("scenario metadata requires scenario_type 'historical' or 'simulated'")
    if timezone_convention is not None and (
        not isinstance(timezone_convention, str) or not timezone_convention.strip()
    ):
        raise ValueError("timezone_convention must be non-empty when provided")

    try:
        file_size = path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect CSV file {path}: {error}") from error
    if file_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV file exceeds the {MAX_CSV_BYTES}-byte limit")

    assets: list[dict[str, str]] = []
    asset_ids: set[str] = set()
    observations: list[dict[str, object]] = []
    timestamps: list[str] = []
    timestamp_set: set[str] = set()

    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("CSV file is empty; a header row is required") from error
            if not header or any(not name for name in header):
                raise ValueError("CSV header contains an empty column name")
            if len(set(header)) != len(header):
                raise ValueError("CSV header contains duplicate column names")

            missing_columns = set(mapping.values()) - set(header)
            if missing_columns:
                raise ValueError(
                    "CSV is missing mapped columns: " + ", ".join(sorted(missing_columns))
                )
            column_indices = {
                field: header.index(column_name)
                for field, column_name in mapping.items()
            }

            row_count = 0
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                row_count += 1
                if row_count > MAX_CSV_DATA_ROWS:
                    raise ValueError(
                        f"CSV exceeds the {MAX_CSV_DATA_ROWS}-row data limit"
                    )
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV line {line_number} has {len(row)} fields; expected {len(header)}"
                    )

                values = {
                    field: row[index]
                    for field, index in column_indices.items()
                }
                asset_id = values["asset_id"]
                signal_name = values["signal_name"]
                if not asset_id.strip():
                    raise ValueError(f"CSV line {line_number} has an empty asset_id")
                if not signal_name.strip():
                    raise ValueError(f"CSV line {line_number} has an empty signal_name")

                timestamp_value = values["timestamp"]
                try:
                    if "T" not in timestamp_value and " " not in timestamp_value:
                        raise ValueError("timestamp must include a time component")
                    parsed_timestamp = datetime.fromisoformat(
                        timestamp_value.replace("Z", "+00:00")
                    )
                except ValueError as error:
                    raise ValueError(
                        f"CSV line {line_number} has an invalid ISO 8601 timestamp: {error}"
                    ) from error
                if parsed_timestamp.utcoffset() is None and timezone_convention is None:
                    raise ValueError(
                        f"CSV line {line_number} has a timezone-naive timestamp "
                        "without a declared timezone_convention"
                    )

                try:
                    numeric_value = float(values["value"])
                except ValueError as error:
                    raise ValueError(
                        f"CSV line {line_number} has a non-numeric observation value"
                    ) from error
                if not math.isfinite(numeric_value):
                    raise ValueError(
                        f"CSV line {line_number} has a non-finite observation value"
                    )

                if asset_id not in asset_ids:
                    asset_ids.add(asset_id)
                    assets.append({"asset_id": asset_id})

                timestamp = parsed_timestamp.isoformat()
                if timestamp not in timestamp_set:
                    timestamp_set.add(timestamp)
                    timestamps.append(timestamp)
                observation: dict[str, object] = {
                    "asset_id": asset_id,
                    "timestamp": timestamp,
                    "signal_name": signal_name,
                    "value": numeric_value,
                }
                for field in _OPTIONAL_TEMPORAL_FIELDS:
                    optional_value = values.get(field)
                    if optional_value:
                        observation[field] = optional_value
                observations.append(observation)
    except UnicodeDecodeError as error:
        raise ValueError(f"CSV file is not valid UTF-8: {path}") from error
    except csv.Error as error:
        raise ValueError(f"invalid CSV syntax in {path}: {error}") from error
    except OSError as error:
        raise OSError(f"could not read CSV file {path}: {error}") from error

    if not observations:
        raise ValueError("CSV contains no observation rows")

    scenario_record = dict(scenario)
    if timezone_convention is not None:
        scenario_record["timestamp_timezone_convention"] = timezone_convention
    scenario_record["timeline"] = {"kind": "global", "timestamps": timestamps}
    document: dict[str, object] = {
        "contract_version": "0.2.0",
        "scenario": scenario_record,
        "assets": assets,
        "observations": observations,
        "results": [],
        "alerts": [],
    }
    return normalize_dashboard_contract(document)


def _validate_mapping(column_mapping: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(column_mapping, Mapping):
        raise ValueError("column_mapping must be a mapping of logical fields to CSV columns")
    mapping = dict(column_mapping)
    if any(not isinstance(field, str) for field in mapping):
        raise ValueError("logical mapping fields must be strings")
    unknown_fields = set(mapping) - _TEMPORAL_FIELDS
    if unknown_fields:
        raise ValueError(
            "unsupported temporal mapping fields: " + ", ".join(sorted(unknown_fields))
        )
    missing_fields = _REQUIRED_TEMPORAL_FIELDS - set(mapping)
    if missing_fields:
        raise ValueError(
            "temporal mapping is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )
    if any(not isinstance(column, str) or not column for column in mapping.values()):
        raise ValueError("mapped CSV column names must be non-empty strings")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("each logical field must map to a distinct CSV column")
    return mapping
