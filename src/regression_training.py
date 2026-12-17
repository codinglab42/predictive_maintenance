"""Reproducible continuous-regression and RUL training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import uuid

import numpy as np

from src.ml_core_loader import load_ml_core


@dataclass(frozen=True)
class RegressionTrainingResult:
    run_id: str
    artifact_id: str
    run_path: Path
    artifact_path: Path
    config: dict[str, object]
    metrics: dict[str, object]
    manifest: dict[str, object]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    if profile["task"] != "regression":
        raise ValueError("the regression training adapter requires task=regression")

    feature_columns = list(profile["feature_columns"])
    target_column = str(profile["target_column"])
    X = np.asarray(
        [[float(row[column]) for column in feature_columns] for row in rows],
        dtype=np.float64,
    )
    y = np.asarray([float(row[target_column]) for row in rows], dtype=np.float64)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("regression training data contains non-finite values")
    if profile["target_type"] == "rul":
        if np.any(y < 0.0):
            raise ValueError("RUL training targets must be non-negative")

    train_indices, validation_indices, test_indices = split_regression_indices(rows, profile)
    X_train = np.asfortranarray(X[train_indices])
    y_train = y[train_indices]
    X_validation = np.asfortranarray(X[validation_indices])
    y_validation = y[validation_indices]
    X_test = np.asfortranarray(X[test_indices])
    y_test = y[test_indices]

    constant_baseline = float(np.mean(y_train))

    core = load_ml_core()
    model = None
    if model_name == "constant":
        predicted_validation = np.full(len(validation_indices), constant_baseline)
        predicted_test = np.full(len(test_indices), constant_baseline)
    elif model_name == "decision_tree":
        model = core.DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42)
        model.fit(X_train, y_train)
        predicted_validation = np.asarray(model.predict(X_validation), dtype=np.float64).reshape(-1)
        predicted_test = np.asarray(model.predict(X_test), dtype=np.float64).reshape(-1)
    elif model_name == "random_forest":
        model = core.RandomForestRegressor(
            n_estimators=64,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=1,
        )
        model.fit(X_train, y_train)
        predicted_validation = np.asarray(model.predict(X_validation), dtype=np.float64).reshape(-1)
        predicted_test = np.asarray(model.predict(X_test), dtype=np.float64).reshape(-1)
    elif model_name == "gradient_boosting":
        model = core.GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            n_iter_no_change=5,
            tol=0.001,
        )
        model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
        predicted_validation = np.asarray(model.predict(X_validation), dtype=np.float64).reshape(-1)
        predicted_test = np.asarray(model.predict(X_test), dtype=np.float64).reshape(-1)
    else:
        raise ValueError(f"unsupported regression model: {model_name}")

    baseline_metrics = regression_metrics(y_validation, predicted_validation)
    test_metrics = regression_metrics(y_test, predicted_test)
    metrics = {
        "validation": baseline_metrics,
        "test": test_metrics,
        "baseline": "mean_target_training",
        "constant_baseline": constant_baseline,
        "row_counts": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "label_nature": profile["label_nature"],
        "test_set_status": "consumed",
    }

    run_id = uuid.uuid4().hex
    artifact_id = uuid.uuid4().hex
    runs_root = workspace_root / "experiments"
    artifacts_root = workspace_root / "artifacts"
    runs_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)

    config = {
        "config_version": "0.3.0",
        "run_id": run_id,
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
        "test_set_status": "consumed",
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
        predictions_path = run_staging / "predictions.csv"
        with predictions_path.open("w", newline="", encoding="utf-8") as target:
            fieldnames = ["row_index", *feature_columns, target_column, "predicted_label"]
            writer = csv.DictWriter(target, fieldnames=fieldnames)
            writer.writeheader()
            for output_index, index in enumerate(test_indices):
                writer.writerow(
                    {
                        "row_index": index,
                        **{column: rows[index][column] for column in feature_columns},
                        target_column: rows[index][target_column],
                        "predicted_label": float(predicted_test[output_index]),
                    }
                )
        run_path = runs_root / run_id
        os.replace(run_staging, run_path)

    with TemporaryDirectory(prefix=f".{artifact_id}-", dir=artifacts_root) as artifact_staging_name:
        artifact_staging = Path(artifact_staging_name)
        model_path = artifact_staging / "model.bin"
        if model is None:
            model_path.write_bytes(json.dumps(
                {
                    "model_type": "constant",
                    "constant_baseline": constant_baseline,
                },
                allow_nan=False,
                sort_keys=True,
            ).encode("utf-8"))
        else:
            model.save(str(model_path))

        manifest = {
            "manifest_version": "0.3.0",
            "artifact_id": artifact_id,
            "scenario_id": scenario_id,
            "task": "regression",
            "target_type": profile["target_type"],
            "model": model_name,
            "engine_version": "ml_core 4.7.0",
            "feature_columns": feature_columns,
            "target_column": target_column,
            "preprocessing": "none",
            "label_nature": profile["label_nature"],
            "validation_status": "exploratory",
            "split": profile["split"],
            "run_id": run_id,
            "metrics": metrics,
            "model_file": "model.bin",
            "model_sha256": _sha256_file(model_path),
            "test_set_status": "consumed",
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
