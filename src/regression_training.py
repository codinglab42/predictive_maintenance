"""Reproducible continuous-regression and RUL training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import uuid

import numpy as np

from src.csv_import import validate_regression_profile
from src.ml_core_loader import load_ml_core
from src.artifact_management import (
    CONSTANT_MODEL_SERIALIZER_VERSION,
    ML_CORE_SERIALIZER_VERSION,
    load_verified_artifact,
)


class TestSetAlreadyConsumed(ValueError):
    """Raised when a final test-set evaluation was already started or completed."""


@dataclass(frozen=True)
class RegressionTrainingResult:
    run_id: str
    artifact_id: str
    run_path: Path
    artifact_path: Path
    config: dict[str, object]
    metrics: dict[str, object]
    manifest: dict[str, object]


@dataclass(frozen=True)
class RegressionTestEvaluationResult:
    run_id: str
    artifact_id: str
    metrics: dict[str, object]
    manifest: dict[str, object]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reproducibility_metadata(
    profile: dict[str, object],
    model_name: str,
) -> dict[str, object]:
    horizon = profile.get("horizon")
    target_unit = (
        horizon.get("unit")
        if profile["target_type"] == "rul" and isinstance(horizon, dict)
        else profile.get("target_unit")
    )
    return {
        "application_build": "Maintora 0.3.0",
        "engine_version": "ml_core 4.7.0",
        "python_version": platform.python_version(),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
        },
        "threads": {
            "training_workers": 1,
            "random_forest_n_jobs": 1 if model_name == "random_forest" else None,
        },
        "seed": int(profile["split"]["seed"]),
        "tolerance": {
            "metrics": {"type": "relative", "value": 1e-6},
            "predictions": {
                "type": "absolute",
                "value": 1e-6,
                "unit": target_unit,
            },
        },
    }


def _partition_time_range(
    rows: list[dict[str, object]],
    indices: list[int],
    time_column: str,
) -> dict[str, object]:
    values = [rows[index][time_column] for index in indices]
    text_values = [str(value) for value in values]
    try:
        timestamps = [
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            for value in text_values
        ]
    except ValueError:
        try:
            numeric_values = [float(value) for value in text_values]
        except ValueError:
            ordered_values = sorted(text_values)
            return {
                "kind": "lexical",
                "start": ordered_values[0],
                "end": ordered_values[-1],
            }
        if not all(math.isfinite(value) for value in numeric_values):
            ordered_values = sorted(text_values)
            return {
                "kind": "lexical",
                "start": ordered_values[0],
                "end": ordered_values[-1],
            }
        return {
            "kind": "numeric",
            "start": min(numeric_values),
            "end": max(numeric_values),
        }
    try:
        start = min(timestamps)
        end = max(timestamps)
    except TypeError:
        ordered_values = sorted(text_values)
        return {
            "kind": "lexical",
            "start": ordered_values[0],
            "end": ordered_values[-1],
        }
    return {
        "kind": "datetime",
        "start": start.isoformat(),
        "end": end.isoformat(),
    }


def _split_assignment(
    rows: list[dict[str, object]],
    profile: dict[str, object],
    partitions: tuple[list[int], list[int], list[int]],
) -> dict[str, object]:
    split = profile["split"]
    group_column = profile["group_column"]
    time_column = profile["time_column"]
    partition_names = ("train", "validation", "test")
    groups_by_partition = {
        name: (
            sorted({str(rows[index][group_column]) for index in indices})
            if isinstance(group_column, str)
            else []
        )
        for name, indices in zip(partition_names, partitions, strict=True)
    }
    shared_groups = {
        "train_validation": sorted(
            set(groups_by_partition["train"]) & set(groups_by_partition["validation"])
        ),
        "train_test": sorted(
            set(groups_by_partition["train"]) & set(groups_by_partition["test"])
        ),
        "validation_test": sorted(
            set(groups_by_partition["validation"]) & set(groups_by_partition["test"])
        ),
    }
    return {
        "strategy": split["strategy"],
        "seed": split["seed"],
        "fractions": {
            name: split[f"{name}_fraction"]
            for name in partition_names
        },
        "partitions": {
            name: {
                "row_count": len(indices),
                "groups": groups_by_partition[name],
                "time_range": _partition_time_range(
                    rows,
                    indices,
                    time_column,
                ),
            }
            for name, indices in zip(partition_names, partitions, strict=True)
        },
        "shared_groups": shared_groups,
    }


def split_regression_indices(
    rows: list[dict[str, object]],
    profile: dict[str, object],
) -> tuple[list[int], list[int], list[int]]:
    split = profile["split"]
    seed = int(split["seed"])
    train_fraction = float(split["train_fraction"])
    validation_fraction = float(split["validation_fraction"])
    strategy = split["strategy"]
    target_type = profile["target_type"]
    count = len(rows)
    if count < 3:
        raise ValueError("regression training requires at least 3 data rows")

    if target_type == "rul" and strategy != "grouped_by_asset":
        raise ValueError("RUL training requires grouped_by_asset split")

    if strategy == "grouped_by_asset":
        group_column = profile["group_column"]
        if group_column is None:
            raise ValueError("grouped_by_asset split requires group_column")
        groups = sorted({str(row[group_column]) for row in rows})
        if len(groups) < 3:
            raise ValueError("grouped_by_asset split requires at least 3 distinct groups")
        random.Random(seed).shuffle(groups)
        train_end = max(1, int(len(groups) * train_fraction))
        validation_end = max(
            train_end + 1,
            int(len(groups) * (train_fraction + validation_fraction)),
        )
        validation_end = min(validation_end, len(groups) - 1)
        train_groups = set(groups[:train_end])
        validation_groups = set(groups[train_end:validation_end])
        test_groups = set(groups[validation_end:])
        train = [i for i, row in enumerate(rows) if str(row[group_column]) in train_groups]
        validation = [i for i, row in enumerate(rows) if str(row[group_column]) in validation_groups]
        test = [i for i, row in enumerate(rows) if str(row[group_column]) in test_groups]
        if not train or not validation or not test:
            raise ValueError("grouped_by_asset split produced an empty partition")
        if set(train_groups) & set(validation_groups):
            raise ValueError("RUL asset leakage between train and validation")
        if set(train_groups) & set(test_groups):
            raise ValueError("RUL asset leakage between train and test")
        if set(validation_groups) & set(test_groups):
            raise ValueError("RUL asset leakage between validation and test")
        return train, validation, test

    if strategy == "chronological":
        time_column = profile["time_column"]
        if time_column is None:
            raise ValueError("chronological split requires time_column")
        indexed = sorted(
            range(count),
            key=lambda index: datetime.fromisoformat(
                str(rows[index][time_column]).replace("Z", "+00:00")
            ),
        )
        train_end = max(1, int(count * train_fraction))
        validation_end = max(
            train_end + 1,
            int(count * (train_fraction + validation_fraction)),
        )
        validation_end = min(validation_end, count - 1)
        if target_type == "rul":
            raise ValueError("RUL training requires grouped_by_asset split")
        return indexed[:train_end], indexed[train_end:validation_end], indexed[validation_end:]

    raise ValueError(f"unsupported regression split strategy: {strategy}")


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("regression arrays must be non-empty and have matching shapes")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("regression arrays contain non-finite values")
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors * errors)))
    mean_signed_error = float(np.mean(errors))
    ss_res = float(np.sum(errors * errors))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias_predicted_minus_observed": mean_signed_error,
        "non_finite_predictions": 0.0,
    }


def _rul_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bins: list[dict[str, object]],
) -> dict[str, object]:
    errors = y_pred - y_true

    def directional_metrics(mask: np.ndarray) -> dict[str, object]:
        count = int(np.count_nonzero(mask))
        return {
            "sample_count": count,
            "coverage": count / len(y_true),
            "metrics": (
                regression_metrics(y_true[mask], y_pred[mask])
                if count
                else None
            ),
        }

    horizon_bins = []
    for rul_bin in bins:
        lower = float(rul_bin["lower"])
        upper = rul_bin["upper"]
        mask = y_true >= lower
        if upper is not None:
            mask &= y_true < float(upper)
        count = int(np.count_nonzero(mask))
        horizon_bins.append(
            {
                **rul_bin,
                "sample_count": count,
                "coverage": count / len(y_true),
                "metrics": (
                    regression_metrics(y_true[mask], y_pred[mask])
                    if count
                    else None
                ),
            }
        )

    return {
        "error_distribution": {
            "sample_count": len(errors),
            "mean": float(np.mean(errors)),
            "standard_deviation": float(np.std(errors)),
            "minimum": float(np.min(errors)),
            "percentile_25": float(np.percentile(errors, 25)),
            "median": float(np.median(errors)),
            "percentile_75": float(np.percentile(errors, 75)),
            "maximum": float(np.max(errors)),
        },
        "early_errors": directional_metrics(errors < 0.0),
        "late_errors": directional_metrics(errors > 0.0),
        "horizon_bins": horizon_bins,
    }


def _rul_horizon_coverage(
    train_metrics: dict[str, object],
    validation_metrics: dict[str, object],
    test_metrics: dict[str, object],
    total_samples: int,
) -> list[dict[str, object]]:
    def bins_for(metrics: dict[str, object]) -> list[dict[str, object]]:
        diagnostics = metrics.get("rul_diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError("RUL diagnostics are missing from a data partition")
        bins = diagnostics.get("horizon_bins")
        if not isinstance(bins, list):
            raise ValueError("RUL horizon-bin diagnostics are invalid")
        return bins

    train_bins = bins_for(train_metrics)
    validation_bins = bins_for(validation_metrics)
    test_bins = bins_for(test_metrics)
    if not (len(train_bins) == len(validation_bins) == len(test_bins)):
        raise ValueError("RUL horizon-bin counts differ between data partitions")

    coverage = []
    for train_bin, validation_bin, test_bin in zip(
        train_bins,
        validation_bins,
        test_bins,
        strict=True,
    ):
        train_count = int(train_bin["sample_count"])
        validation_count = int(validation_bin["sample_count"])
        test_count = int(test_bin["sample_count"])
        sample_count = train_count + validation_count + test_count
        coverage.append(
            {
                "lower": train_bin["lower"],
                "upper": train_bin["upper"],
                "unit": train_bin["unit"],
                "sample_count": sample_count,
                "dataset_coverage": sample_count / total_samples,
                "train_sample_count": train_count,
                "validation_sample_count": validation_count,
                "test_sample_count": test_count,
                "test_coverage": test_count / sum(
                    int(partition["sample_count"])
                    for partition in test_bins
                ),
            }
        )
    return coverage


def train_regression_model(
    dataset_contract: dict[str, object],
    workspace_root: Path,
    scenario_id: str,
    model_name: str = "constant",
) -> RegressionTrainingResult:
    if dataset_contract.get("dataset_type") != "tabular_training":
        raise ValueError("the training dataset must use the tabular_training adapter")
    profile = dataset_contract.get("profile")
    rows = dataset_contract.get("rows")
    if not isinstance(profile, dict) or not isinstance(rows, list) or not rows:
        raise ValueError("tabular training contract is missing profile or rows")
    profile = validate_regression_profile(profile)
    if profile["task"] != "regression":
        raise ValueError("the regression training adapter requires task=regression")
    validation = dataset_contract.get("validation")
    if not isinstance(validation, dict):
        validation = {}
    rul_counts = {
        key: validation.get(key, 0)
        for key in ("rejected_count", "censored_count", "negative_count", "cap_count")
    }

    feature_columns = list(profile["feature_columns"])
    target_column = str(profile["target_column"])
    X = np.asarray(
        [[float(row[column]) for column in feature_columns] for row in rows],
        dtype=np.float64,
    )
    y = np.asarray([float(row[target_column]) for row in rows], dtype=np.float64)
    y_original = np.asarray(
        [float(row.get("rul_original_target", row[target_column])) for row in rows],
        dtype=np.float64,
    )
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("regression training data contains non-finite values")
    if profile["target_type"] == "rul":
        if np.any(y < 0.0):
            raise ValueError("RUL training targets must be non-negative")

    train_indices, validation_indices, test_indices = split_regression_indices(rows, profile)
    split_assignment = _split_assignment(
        rows,
        profile,
        (train_indices, validation_indices, test_indices),
    )
    X_train = np.asfortranarray(X[train_indices])
    y_train = y[train_indices]
    X_validation = np.asfortranarray(X[validation_indices])
    y_validation = y[validation_indices]

    constant_baseline = float(np.mean(y_train))
    rul_horizon_bins = list(profile.get("rul_horizon_bins", []))

    model = None
    if model_name == "constant":
        predicted_train = np.full(len(train_indices), constant_baseline)
        predicted_validation = np.full(len(validation_indices), constant_baseline)
    else:
        core = load_ml_core()
        random_state = int(profile["split"]["seed"])
        if model_name == "decision_tree":
            model = core.DecisionTreeRegressor(
                max_depth=6,
                min_samples_leaf=5,
                random_state=random_state,
            )
            model.fit(X_train, y_train)
        elif model_name == "random_forest":
            model = core.RandomForestRegressor(
                n_estimators=64,
                max_depth=12,
                min_samples_leaf=5,
                random_state=random_state,
                n_jobs=1,
            )
            model.fit(X_train, y_train)
        elif model_name == "gradient_boosting":
            model = core.GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=3,
                n_iter_no_change=5,
                tol=0.001,
            )
            model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
        else:
            raise ValueError(f"unsupported regression model: {model_name}")
        predicted_validation = np.asarray(
            model.predict(X_validation),
            dtype=np.float64,
        ).reshape(-1)
        predicted_train = np.asarray(
            model.predict(X_train),
            dtype=np.float64,
        ).reshape(-1)

    train_metrics: dict[str, object] = regression_metrics(y_train, predicted_train)
    validation_metrics: dict[str, object] = regression_metrics(
        y_validation,
        predicted_validation,
    )
    baseline_validation_metrics: dict[str, object] = regression_metrics(
        y_validation,
        np.full(len(validation_indices), constant_baseline),
    )
    if profile["target_type"] == "rul":
        train_metrics["rul_diagnostics"] = _rul_diagnostics(
            y_train,
            predicted_train,
            rul_horizon_bins,
        )
        validation_metrics["rul_diagnostics"] = _rul_diagnostics(
            y_validation,
            predicted_validation,
            rul_horizon_bins,
        )
        baseline_validation_metrics["rul_diagnostics"] = _rul_diagnostics(
            y_validation,
            np.full(len(validation_indices), constant_baseline),
            rul_horizon_bins,
        )
    metrics = {
        "train": train_metrics,
        "validation": validation_metrics,
        "baseline_validation": baseline_validation_metrics,
        "baseline": "mean_target_training",
        "constant_baseline": constant_baseline,
        "row_counts": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "label_nature": profile["label_nature"],
        "test_set_status": "not_consumed",
        "split_assignment": split_assignment,
    }
    reproducibility = _reproducibility_metadata(profile, model_name)
    metrics["reproducibility"] = reproducibility
    if profile["target_type"] == "rul" and profile["rul_cap"] is not None:
        train_original_metrics: dict[str, object] = regression_metrics(
            y_original[train_indices],
            predicted_train,
        )
        validation_original_metrics: dict[str, object] = regression_metrics(
            y_original[validation_indices],
            predicted_validation,
        )
        baseline_validation_original_metrics: dict[str, object] = regression_metrics(
            y_original[validation_indices],
            np.full(len(validation_indices), constant_baseline),
        )
        train_original_metrics["rul_diagnostics"] = _rul_diagnostics(
            y_original[train_indices],
            predicted_train,
            rul_horizon_bins,
        )
        validation_original_metrics["rul_diagnostics"] = _rul_diagnostics(
            y_original[validation_indices],
            predicted_validation,
            rul_horizon_bins,
        )
        baseline_validation_original_metrics["rul_diagnostics"] = _rul_diagnostics(
            y_original[validation_indices],
            np.full(len(validation_indices), constant_baseline),
            rul_horizon_bins,
        )
        metrics["train_original_target"] = train_original_metrics
        metrics["validation_original_target"] = validation_original_metrics
        metrics["baseline_validation_original_target"] = (
            baseline_validation_original_metrics
        )

    run_id = uuid.uuid4().hex
    artifact_id = uuid.uuid4().hex
    runs_root = workspace_root / "experiments"
    artifacts_root = workspace_root / "artifacts"
    runs_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    config = {
        "config_version": "0.3.0",
        "run_id": run_id,
        "artifact_id": artifact_id,
        "scenario_id": scenario_id,
        "task": "regression",
        "target_type": profile["target_type"],
        "model": model_name,
        "engine_version": "ml_core 4.7.0",
        "profile": profile,
        "feature_columns": feature_columns,
        "target_column": target_column,
        "preprocessing": "none",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "mean_target_training",
        "test_set_status": "not_consumed",
        "dataset_validation": rul_counts,
        "split_assignment": split_assignment,
        "reproducibility": reproducibility,
    }

    with TemporaryDirectory(prefix=f".{run_id}-", dir=runs_root) as run_staging_name:
        run_staging = Path(run_staging_name)
        (run_staging / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (run_staging / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        test_set = [
            {"row_index": index, **rows[index]}
            for index in test_indices
        ]
        test_set_path = run_staging / "test-set.json"
        test_set_path.write_text(
            json.dumps(test_set, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        config["test_set_sha256"] = _sha256_file(test_set_path)
        _atomic_write_json(run_staging / "config.json", config)
        run_path = runs_root / run_id
        os.replace(run_staging, run_path)

    with TemporaryDirectory(prefix=f".{artifact_id}-", dir=artifacts_root) as artifact_staging_name:
        artifact_staging = Path(artifact_staging_name)
        model_path = artifact_staging / "model.bin"
        if model is None:
            model_path.write_bytes(json.dumps(
                {
                    "model_type": "constant",
                    "format_version": CONSTANT_MODEL_SERIALIZER_VERSION,
                    "constant_baseline": constant_baseline,
                },
                allow_nan=False,
                sort_keys=True,
            ).encode("utf-8"))
        else:
            model.save(str(model_path))

        rul_profile = profile if profile["target_type"] == "rul" else None
        rul_horizon = rul_profile.get("horizon") if rul_profile is not None else None
        manifest = {
            "manifest_version": "0.3.0",
            "artifact_id": artifact_id,
            "scenario_id": scenario_id,
            "task": "regression",
            "target_type": profile["target_type"],
            "model": model_name,
            "engine_version": "ml_core 4.7.0",
            "serialization_format": (
                "maintora.constant.json"
                if model_name == "constant"
                else "ml_core.binary"
            ),
            "serializer_version": (
                CONSTANT_MODEL_SERIALIZER_VERSION
                if model_name == "constant"
                else ML_CORE_SERIALIZER_VERSION
            ),
            "feature_columns": feature_columns,
            "target_column": target_column,
            "preprocessing": "none",
            "label_nature": profile["label_nature"],
            "validation_status": "exploratory",
            "split": profile["split"],
            "profile": profile,
            "target_unit": (
                rul_horizon.get("unit")
                if isinstance(rul_horizon, dict)
                else profile.get("target_unit")
            ),
            "time_unit": (
                rul_horizon.get("unit")
                if isinstance(rul_horizon, dict)
                else None
            ),
            "horizon_definition": (
                {
                    "horizon": rul_horizon.get("horizon", "until_terminal_event"),
                    "unit": rul_horizon.get("unit"),
                    "event": rul_horizon.get("event"),
                }
                if isinstance(rul_horizon, dict)
                else profile.get("horizon", "not_applicable")
            ),
            "rul_derivation": profile.get("rul_derivation"),
            "rul_horizon_bins": profile.get("rul_horizon_bins"),
            "rul_tolerance": profile.get("rul_tolerance"),
            "censored_policy": profile.get("censored_policy"),
            "negative_rul_policy": profile.get("negative_rul_policy"),
            "rul_cap": profile.get("rul_cap"),
            "rul_counts": rul_counts,
            "split_assignment": split_assignment,
            "reproducibility": reproducibility,
            "run_id": run_id,
            "metrics": metrics,
            "model_file": "model.bin",
            "model_sha256": _sha256_file(model_path),
            "test_set_status": "not_consumed",
            "test_set_sha256": config["test_set_sha256"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (artifact_staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        artifact_path = artifacts_root / artifact_id
        os.replace(artifact_staging, artifact_path)

    return RegressionTrainingResult(
        run_id,
        artifact_id,
        run_path,
        artifact_path,
        config,
        metrics,
        manifest,
    )


def evaluate_regression_test_set(
    workspace_root: Path,
    run_id: str,
    *,
    confirmed: bool,
) -> RegressionTestEvaluationResult:
    if not confirmed:
        raise ValueError("explicit confirmation is required to evaluate the final test set")
    if not run_id or any(character not in "0123456789abcdef" for character in run_id):
        raise ValueError("run_id is invalid")

    run_path = workspace_root / "experiments" / run_id
    config_path = run_path / "config.json"
    metrics_path = run_path / "metrics.json"
    test_set_path = run_path / "test-set.json"
    manifest_path: Path
    artifact_path: Path
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read regression experiment {run_id}: {error}") from error
    if not isinstance(config, dict) or config.get("run_id") != run_id or config.get("task") != "regression":
        raise ValueError("regression experiment metadata is invalid")
    artifact_id = config.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise ValueError("regression experiment has no artifact ID")
    artifact_path = workspace_root / "artifacts" / artifact_id
    manifest_path = artifact_path / "manifest.json"
    lock_path = run_path / ".test-evaluation.lock"
    evaluation_path = run_path / "test-evaluation.json"

    try:
        lock_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise TestSetAlreadyConsumed("final test-set evaluation is already in progress") from error

    try:
        os.close(lock_descriptor)
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read regression artifact {artifact_id}: {error}") from error
        if not isinstance(manifest, dict) or manifest.get("artifact_id") != artifact_id:
            raise ValueError("regression artifact manifest is invalid")
        if manifest.get("run_id") != run_id or manifest.get("task") != "regression":
            raise ValueError("regression artifact does not belong to this experiment")
        if (
            manifest.get("test_set_status") == "consumed"
            or evaluation_path.exists()
        ):
            raise TestSetAlreadyConsumed("final test set has already been consumed")
        if manifest.get("test_set_status") != "not_consumed":
            raise ValueError("regression artifact test-set status is invalid")
        load_verified_artifact(workspace_root, artifact_id)
        if not isinstance(metrics, dict):
            raise ValueError("regression experiment metrics are invalid")
        if metrics.get("test_set_status") == "consumed":
            raise TestSetAlreadyConsumed("final test set has already been consumed")
        if metrics.get("test_set_status") != "not_consumed":
            raise ValueError("regression experiment test-set status is invalid")

        expected_digest = config.get("test_set_sha256")
        if (
            not isinstance(expected_digest, str)
            or _sha256_file(test_set_path) != expected_digest
            or expected_digest != manifest.get("test_set_sha256")
        ):
            raise ValueError("regression test-set checksum mismatch")
        test_set = json.loads(test_set_path.read_text(encoding="utf-8"))
        if not isinstance(test_set, list) or not test_set:
            raise ValueError("regression test set is empty or invalid")

        feature_columns = config.get("feature_columns")
        target_column = config.get("target_column")
        model_name = config.get("model")
        if (
            not isinstance(feature_columns, list)
            or not feature_columns
            or not all(isinstance(column, str) for column in feature_columns)
            or not isinstance(target_column, str)
            or not isinstance(model_name, str)
        ):
            raise ValueError("regression experiment schema is invalid")
        try:
            X_test = np.asarray(
                [[float(row[column]) for column in feature_columns] for row in test_set],
                dtype=np.float64,
            )
            y_test = np.asarray([float(row[target_column]) for row in test_set], dtype=np.float64)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"regression test set does not match the saved schema: {error}") from error
        if not np.isfinite(X_test).all() or not np.isfinite(y_test).all():
            raise ValueError("regression test set contains non-finite values")

        model_path = artifact_path / "model.bin"
        if model_name == "constant":
            try:
                constant_document = json.loads(model_path.read_text(encoding="utf-8"))
                predicted = np.full(
                    len(test_set),
                    float(constant_document["constant_baseline"]),
                    dtype=np.float64,
                )
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"constant regression model is invalid: {error}") from error
        else:
            model_types = {
                "decision_tree": "DecisionTreeRegressor",
                "random_forest": "RandomForestRegressor",
                "gradient_boosting": "GradientBoostingRegressor",
            }
            if model_name not in model_types:
                raise ValueError(f"unsupported regression model: {model_name}")
            model_type = getattr(load_ml_core(), model_types[model_name])
            model = model_type()
            model.load(str(model_path))
            predicted = np.asarray(
                model.predict(np.asfortranarray(X_test)),
                dtype=np.float64,
            ).reshape(-1)
        if predicted.shape != y_test.shape:
            raise ValueError("regression model returned an unexpected test prediction shape")
        test_metrics: dict[str, object] = regression_metrics(y_test, predicted)
        baseline_value = metrics.get("constant_baseline")
        if not isinstance(baseline_value, (int, float)):
            raise ValueError("regression experiment has no persisted training baseline")
        baseline_test_metrics: dict[str, object] = regression_metrics(
            y_test,
            np.full(len(y_test), float(baseline_value)),
        )
        profile = config.get("profile")
        if not isinstance(profile, dict):
            raise ValueError("regression experiment profile is invalid")
        rul_cap = profile.get("rul_cap") if isinstance(profile, dict) else None
        if config.get("target_type") == "rul":
            bins = profile.get("rul_horizon_bins")
            if not isinstance(bins, list):
                raise ValueError("regression experiment RUL horizon bins are invalid")
            test_metrics["rul_diagnostics"] = _rul_diagnostics(
                y_test,
                predicted,
                bins,
            )
            baseline_test_metrics["rul_diagnostics"] = _rul_diagnostics(
                y_test,
                np.full(len(y_test), float(baseline_value)),
                bins,
            )
            train_metrics = metrics.get("train")
            validation_metrics = metrics.get("validation")
            if not isinstance(train_metrics, dict) or not isinstance(validation_metrics, dict):
                raise ValueError("regression experiment partition metrics are invalid")
            row_counts = metrics.get("row_counts")
            if not isinstance(row_counts, dict):
                raise ValueError("regression experiment row counts are invalid")
            total_samples = sum(
                int(row_counts.get(partition, 0))
                for partition in ("train", "validation", "test")
            )
            metrics["rul_horizon_coverage"] = _rul_horizon_coverage(
                train_metrics,
                validation_metrics,
                test_metrics,
                total_samples,
            )
        metrics["baseline_test"] = baseline_test_metrics
        metrics["test"] = test_metrics
        if config.get("target_type") == "rul" and rul_cap is not None:
            y_test_original = np.asarray(
                [float(row.get("rul_original_target", row[target_column])) for row in test_set],
                dtype=np.float64,
            )
            test_original_metrics: dict[str, object] = regression_metrics(
                y_test_original,
                predicted,
            )
            baseline_test_original_metrics: dict[str, object] = regression_metrics(
                y_test_original,
                np.full(len(y_test_original), float(baseline_value)),
            )
            if config.get("target_type") == "rul":
                bins = profile.get("rul_horizon_bins")
                if not isinstance(bins, list):
                    raise ValueError("regression experiment RUL horizon bins are invalid")
                test_original_metrics["rul_diagnostics"] = _rul_diagnostics(
                    y_test_original,
                    predicted,
                    bins,
                )
                baseline_test_original_metrics["rul_diagnostics"] = _rul_diagnostics(
                    y_test_original,
                    np.full(len(y_test_original), float(baseline_value)),
                    bins,
                )
            metrics["test_original_target"] = test_original_metrics
            metrics["baseline_test_original_target"] = (
                baseline_test_original_metrics
            )
        timestamp = datetime.now(timezone.utc).isoformat()
        row_indices = [
            row.get("row_index")
            for row in test_set
            if isinstance(row, dict)
        ]
        group_column = profile.get("group_column") if isinstance(profile, dict) else None
        test_assets = (
            sorted({str(row[group_column]) for row in test_set if group_column in row})
            if isinstance(group_column, str)
            else []
        )
        evaluation = {
            "run_id": run_id,
            "artifact_id": artifact_id,
            "model": model_name,
            "evaluated_at_utc": timestamp,
            "test_set_status": "consumed",
            "test_set_sha256": expected_digest,
            "row_count": len(test_set),
            "row_indices": row_indices,
            "assets": test_assets,
            "reproducibility": config.get("reproducibility"),
            "metrics": test_metrics,
        }

        metrics["test_set_status"] = "consumed"
        manifest["metrics"] = metrics
        manifest["test_set_status"] = "consumed"
        manifest["test_evaluated_at_utc"] = timestamp
        manifest["test_evaluated_model"] = model_name
        manifest["test_set_row_count"] = len(test_set)
        manifest["test_set_assets"] = test_assets
        if manifest.get("label_nature") == "observed":
            manifest["validation_status"] = "independent_test"

        predictions_path = run_path / "predictions.csv"
        temporary_predictions_path = run_path / f".predictions-{uuid.uuid4().hex}.tmp"
        try:
            with temporary_predictions_path.open("w", newline="", encoding="utf-8") as target:
                writer = csv.DictWriter(
                    target,
                    fieldnames=["row_index", *feature_columns, target_column, "predicted_label"],
                )
                writer.writeheader()
                for row, predicted_value in zip(test_set, predicted, strict=True):
                    writer.writerow({
                        "row_index": row["row_index"],
                        **{column: row[column] for column in feature_columns},
                        target_column: row[target_column],
                        "predicted_label": float(predicted_value),
                    })
            os.replace(temporary_predictions_path, predictions_path)
        finally:
            temporary_predictions_path.unlink(missing_ok=True)
        _atomic_write_json(metrics_path, metrics)
        _atomic_write_json(manifest_path, manifest)
        config["test_set_status"] = "consumed"
        config["test_evaluated_at_utc"] = timestamp
        _atomic_write_json(config_path, config)
        _atomic_write_json(evaluation_path, evaluation)
        return RegressionTestEvaluationResult(run_id, artifact_id, metrics, manifest)
    finally:
        lock_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, document: dict[str, object]) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
