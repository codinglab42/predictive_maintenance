"""Reproducible supervised tabular training for the 0.2.0 application."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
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
class TrainingResult:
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


def split_tabular_indices(
    rows: list[dict[str, object]],
    profile: dict[str, object],
) -> tuple[list[int], list[int], list[int]]:
    split = profile["split"]
    seed = int(split["seed"])
    train_fraction = float(split["train_fraction"])
    validation_fraction = float(split["validation_fraction"])
    strategy = split["strategy"]
    count = len(rows)
    if count < 3:
        raise ValueError("tabular training requires at least 3 data rows")

    if strategy == "chronological":
        time_column = profile["time_column"]
        if time_column is None:
            raise ValueError("chronological split requires time_column")
        try:
            indexed = sorted(
                range(count),
                key=lambda index: datetime.fromisoformat(
                    str(rows[index][time_column]).replace("Z", "+00:00")
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("chronological split values must be valid ISO 8601 timestamps") from error
        train_end = max(1, int(count * train_fraction))
        validation_end = max(train_end + 1, int(count * (train_fraction + validation_fraction)))
        validation_end = min(validation_end, count - 1)
        return indexed[:train_end], indexed[train_end:validation_end], indexed[validation_end:]

    if strategy == "grouped_by_asset":
        group_column = profile["group_column"]
        if group_column is None:
            raise ValueError("grouped_by_asset split requires group_column")
        groups = sorted({str(row[group_column]) for row in rows})
        if len(groups) < 3:
            raise ValueError("grouped_by_asset split requires at least 3 distinct groups")
        random.Random(seed).shuffle(groups)
        train_end = max(1, int(len(groups) * train_fraction))
        validation_end = max(train_end + 1, int(len(groups) * (train_fraction + validation_fraction)))
        validation_end = min(validation_end, len(groups) - 1)
        train_groups = set(groups[:train_end])
        validation_groups = set(groups[train_end:validation_end])
        test_groups = set(groups[validation_end:])
        train = [index for index, row in enumerate(rows) if str(row[group_column]) in train_groups]
        validation = [index for index, row in enumerate(rows) if str(row[group_column]) in validation_groups]
        test = [index for index, row in enumerate(rows) if str(row[group_column]) in test_groups]
        if not train or not validation or not test:
            raise ValueError("grouped_by_asset split produced an empty partition")
        return train, validation, test

    target_column = profile["target_column"]
    classes = sorted({float(row[target_column]) for row in rows})
    if len(classes) != 2:
        raise ValueError("binary classification requires exactly two target classes")
    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []
    rng = random.Random(seed)
    for class_value in classes:
        indices = [index for index, row in enumerate(rows) if float(row[target_column]) == class_value]
        rng.shuffle(indices)
        train_end = max(1, int(len(indices) * train_fraction))
        validation_end = max(train_end + 1, int(len(indices) * (train_fraction + validation_fraction)))
        validation_end = min(validation_end, len(indices) - 1)
        train.extend(indices[:train_end])
        validation.extend(indices[train_end:validation_end])
        test.extend(indices[validation_end:])
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    if not train or not validation or not test:
        raise ValueError("stratified_random split produced an empty partition")
    return train, validation, test


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_class: float,
) -> dict[str, float]:
    true_positive = int(np.sum((y_true == positive_class) & (y_pred == positive_class)))
    false_positive = int(np.sum((y_true != positive_class) & (y_pred == positive_class)))
    false_negative = int(np.sum((y_true == positive_class) & (y_pred != positive_class)))
    true_negative = int(np.sum((y_true != positive_class) & (y_pred != positive_class)))
    accuracy = (true_positive + true_negative) / y_true.size
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "true_negative": float(true_negative),
        "false_negative": float(false_negative),
    }


def train_tabular_gradient_boosting(
    dataset_contract: dict[str, object],
    workspace_root: Path,
    scenario_id: str,
) -> TrainingResult:
    if dataset_contract.get("dataset_type") != "tabular_training":
        raise ValueError("the training dataset must use the tabular_training adapter")
    profile = dataset_contract.get("profile")
    rows = dataset_contract.get("rows")
    if not isinstance(profile, dict) or not isinstance(rows, list) or not rows:
        raise ValueError("tabular training contract is missing profile or rows")
    if profile["task"] != "classification":
        raise ValueError("Gradient Boosting integration supports classification only")

    feature_columns = list(profile["feature_columns"])
    target_column = str(profile["target_column"])
    X = np.asarray([[float(row[column]) for column in feature_columns] for row in rows], dtype=np.float64)
    y = np.asarray([float(row[target_column]) for row in rows], dtype=np.float64)
    if X.shape[0] != y.shape[0] or X.shape[1] != len(feature_columns):
        raise ValueError("tabular training arrays have inconsistent dimensions")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("tabular training data contains non-finite values")

    train_indices, validation_indices, test_indices = split_tabular_indices(rows, profile)
    X_train = np.asfortranarray(X[train_indices])
    y_train = y[train_indices]
    X_validation = np.asfortranarray(X[validation_indices])
    y_validation = y[validation_indices]
    X_test = np.asfortranarray(X[test_indices])
    y_test = y[test_indices]

    core = load_ml_core()
    model = core.GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
    )
    model.fit(X_train, y_train)

    positive_class = max(float(value) for value in profile["class_mapping"].values())
    predicted_validation = np.asarray(model.predict(X_validation), dtype=np.float64).reshape(-1)
    predicted_test = np.asarray(model.predict(X_test), dtype=np.float64).reshape(-1)
    if predicted_validation.shape != y_validation.shape or predicted_test.shape != y_test.shape:
        raise ValueError("Gradient Boosting returned an unexpected prediction shape")

    metrics = {
        "validation": binary_metrics(y_validation, predicted_validation, positive_class),
        "test": binary_metrics(y_test, predicted_test, positive_class),
        "row_counts": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "label_nature": profile["label_nature"],
    }

    run_id = uuid.uuid4().hex
    artifact_id = uuid.uuid4().hex
    runs_root = workspace_root / "experiments"
    artifacts_root = workspace_root / "artifacts"
    runs_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)
    config = {
        "config_version": "0.2.0",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "task": "classification",
        "model": "GradientBoostingClassifier",
        "engine_version": "ml_core 4.7.0",
        "profile": profile,
        "feature_columns": feature_columns,
        "target_column": target_column,
        "preprocessing": "none",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_parameters": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
        },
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
                writer.writerow({
                    "row_index": index,
                    **{column: rows[index][column] for column in feature_columns},
                    target_column: rows[index][target_column],
                    "predicted_label": float(predicted_test[output_index]),
                })
        run_path = runs_root / run_id
        os.replace(run_staging, run_path)

    with TemporaryDirectory(prefix=f".{artifact_id}-", dir=artifacts_root) as artifact_staging_name:
        artifact_staging = Path(artifact_staging_name)
        model_path = artifact_staging / "model.bin"
        model.save(str(model_path))
        manifest = {
            "manifest_version": "0.2.0",
            "artifact_id": artifact_id,
            "scenario_id": scenario_id,
            "task": "classification",
            "model": "GradientBoostingClassifier",
            "engine_version": "ml_core 4.7.0",
            "feature_columns": feature_columns,
            "target_column": target_column,
            "class_mapping": profile["class_mapping"],
            "preprocessing": "none",
            "label_nature": profile["label_nature"],
            "validation_status": "exploratory" if profile["label_nature"] in {"proxy", "synthetic"} else "observed",
            "split": profile["split"],
            "run_id": run_id,
            "metrics": metrics,
            "model_file": "model.bin",
            "model_sha256": _sha256_file(model_path),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (artifact_staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        artifact_path = artifacts_root / artifact_id
        os.replace(artifact_staging, artifact_path)

    return TrainingResult(run_id, artifact_id, run_path, artifact_path, config, metrics, manifest)
