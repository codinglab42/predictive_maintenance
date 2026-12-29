"""0.4.0 offline C-MAPSS and Hydraulic experiment protocol."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

import numpy as np

from src.ml_core_loader import load_ml_core
from src.regression_training import regression_metrics
from src.rights_evidence import check_rights_action


@dataclass(frozen=True)
class OfflineExperimentResult:
    run_id: str
    artifact_id: str
    run_path: Path
    artifact_path: Path
    config: dict[str, object]
    metrics: dict[str, object]
    manifest: dict[str, object]


class OfflineTestSetAlreadyConsumed(ValueError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_offline_dataset(workspace_root: Path, dataset_id: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    dataset_path = workspace_root / "datasets" / dataset_id
    manifest_path = dataset_path / "manifest.json"
    records_path = dataset_path / "records.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read offline dataset manifest: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != "0.4.0":
        raise ValueError("offline dataset is not a supported 0.4.0 dataset")
    if manifest.get("dataset_id") != dataset_id or manifest.get("import_status") != "completed":
        raise ValueError("offline dataset is not published and selectable")

    records: list[dict[str, object]] = []
    try:
        with records_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("offline dataset record must be a JSON object")
                records.append(record)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read offline dataset records: {error}") from error
    if not records:
        raise ValueError("offline dataset has no records")
    return manifest, records


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    positive = 1.0
    tp = int(np.sum((y_true == positive) & (y_pred == positive)))
    fp = int(np.sum((y_true != positive) & (y_pred == positive)))
    fn = int(np.sum((y_true == positive) & (y_pred != positive)))
    tn = int(np.sum((y_true != positive) & (y_pred != positive)))
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "accuracy": float((tp + tn) / y_true.size),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {
            "true_0_predicted_0": tn,
            "true_0_predicted_1": fp,
            "true_1_predicted_0": fn,
            "true_1_predicted_1": tp,
        },
        "support": {
            "0": int(np.sum(y_true == 0)),
            "1": int(np.sum(y_true == 1)),
        },
    }


def train_offline_experiment(
    workspace_root: Path,
    dataset_id: str,
    scenario_id: str,
) -> OfflineExperimentResult:
    manifest, records = _read_offline_dataset(workspace_root, dataset_id)
    dataset_type = manifest.get("dataset_type")
    if dataset_type == "cmapss_fd001":
        case_id = "cmapss-fd001"
        task = "regression"
        target_type = "rul"
    elif dataset_type == "hydraulic":
        case_id = "hydraulic"
        task = "classification"
        target_type = "binary_classification"
    else:
        raise ValueError("unsupported offline 0.4.0 dataset type")

    rights = check_rights_action(workspace_root, case_id=case_id, action="train")
    if not rights["allowed"]:
        raise PermissionError(
            f"training blocked: {rights['reason']} "
            f"(rights_evidence_status={rights['rights_evidence_status']})"
        )

    first_values = records[0].get("values")
    if not isinstance(first_values, dict):
        raise ValueError("offline dataset record has no values object")
    feature_columns = list(first_values)
    if dataset_type == "hydraulic":
        feature_columns = [
            column
            for column in manifest.get("feature_columns", [])
            if column in first_values
        ]

    train_indices: list[int] = []
    validation_indices: list[int] = []
    test_indices: list[int] = []
    for index, record in enumerate(records):
        split = record.get("split")
        if split == "train":
            train_indices.append(index)
        elif split == "validation":
            validation_indices.append(index)
        elif split == "test":
            test_indices.append(index)
        else:
            raise ValueError("offline dataset record has an invalid split")
    if not train_indices or not validation_indices or not test_indices:
        raise ValueError("offline dataset must contain train, validation and test records")

    X = np.asarray(
        [[float(record["values"][column]) for column in feature_columns] for record in records],
        dtype=np.float64,
    )
    y = np.asarray([float(record["target"]) for record in records], dtype=np.float64)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("offline training data contains non-finite values")
    X_train = np.asfortranarray(X[train_indices])
    y_train = y[train_indices]
    X_validation = np.asfortranarray(X[validation_indices])
    y_validation = y[validation_indices]

    core = load_ml_core()
    if task == "regression":
        constant_baseline = float(np.mean(y_train))
        candidates: list[tuple[str, object]] = [
            (
                "DecisionTreeRegressor",
                core.DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42),
            ),
            (
                "RandomForestRegressor",
                core.RandomForestRegressor(
                    n_estimators=64,
                    max_depth=12,
                    min_samples_leaf=5,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
            (
                "GradientBoostingRegressor",
                core.GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                ),
            ),
        ]
        selected_name: str | None = None
        selected_model = None
        selected_mae = float("inf")
        baseline_metrics = regression_metrics(
            y_validation,
            np.full(len(validation_indices), constant_baseline),
        )
        for candidate_name, candidate_model in candidates:
            candidate_model.fit(X_train, y_train)
            predicted = np.asarray(candidate_model.predict(X_validation), dtype=np.float64).reshape(-1)
            metrics = regression_metrics(y_validation, predicted)
            mae = float(metrics["mae"])
            if mae < selected_mae - 1e-12:
                selected_mae = mae
                selected_name = candidate_name
                selected_model = candidate_model
        model_name = ({
            "DecisionTreeRegressor": "DecisionTreeRegressor",
            "RandomForestRegressor": "RandomForestRegressor",
            "GradientBoostingRegressor": "GradientBoostingRegressor",
        }.get(selected_name) if selected_name is not None else "constant")
        validation_metrics = (
            baseline_metrics
            if model_name == "constant"
            else regression_metrics(
                y_validation,
                np.asarray(selected_model.predict(X_validation), dtype=np.float64).reshape(-1),
            )
        )
        metrics = {
            "validation": validation_metrics,
            "baseline_validation": baseline_metrics,
            "row_counts": {
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
            },
            "test_set_status": "not_consumed",
        }
    else:
        baseline_class = 0.0
        baseline_count = int(np.sum(y_train == 0))
        if int(np.sum(y_train == 1)) > baseline_count:
            baseline_class = 1.0
        baseline_prediction = np.full(len(validation_indices), baseline_class)
        model = core.GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=2,
            min_samples_leaf=1,
        )
        model.fit(X_train, y_train)
        predicted_validation = np.asarray(model.predict(X_validation), dtype=np.float64).reshape(-1)
        model_name = "GradientBoostingClassifier"
        selected_model = model
        validation_metrics = _classification_metrics(y_validation, predicted_validation)
        baseline_metrics = _classification_metrics(y_validation, baseline_prediction)
        metrics = {
            "validation": validation_metrics,
            "baseline_validation": baseline_metrics,
            "row_counts": {
                "train": len(train_indices),
                "validation": len(validation_indices),
                "test": len(test_indices),
            },
            "test_set_status": "not_consumed",
        }

    run_id = uuid.uuid4().hex
    artifact_id = uuid.uuid4().hex
    runs_root = workspace_root / "experiments"
    artifacts_root = workspace_root / "artifacts"
    runs_root.mkdir(parents=True, exist_ok=True)
    artifacts_root.mkdir(parents=True, exist_ok=True)
    test_set = [records[index] for index in test_indices]
    test_set_path_bytes = (
        json.dumps(test_set, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    test_set_sha256 = _sha256_bytes(test_set_path_bytes)

    config = {
        "config_version": "0.4.0",
        "run_id": run_id,
        "scenario_id": scenario_id,
        "dataset_id": dataset_id,
        "case_id": case_id,
        "task": task,
        "target_type": target_type,
        "model": model_name,
        "engine_version": "ml_core 4.7.0",
        "feature_columns": feature_columns,
        "target_column": "target",
        "preprocessing": "none",
        "split_assignment": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "test_set_sha256": test_set_sha256,
        "test_set_status": "not_consumed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if task == "regression":
        config["constant_baseline"] = constant_baseline
    else:
        config["constant_baseline"] = baseline_class
    run_path = runs_root / run_id
    run_path.mkdir()
    (run_path / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (run_path / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (run_path / "test-set.json").write_bytes(test_set_path_bytes)

    artifact_path = artifacts_root / artifact_id
    artifact_path.mkdir()
    model_path = artifact_path / "model.bin"
    if selected_model is not None:
        selected_model.save(str(model_path))
    else:
        model_path.write_text(
            json.dumps(
                {
                    "model_type": "constant",
                    "format_version": "maintora.constant.json.1",
                    "constant_baseline": constant_baseline,
                },
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "manifest_version": "0.4.0",
        "artifact_id": artifact_id,
        "scenario_id": scenario_id,
        "case_id": case_id,
        "task": task,
        "target_type": target_type,
        "model": model_name,
        "engine_version": "ml_core 4.7.0",
        "feature_columns": feature_columns,
        "target_column": "target",
        "class_mapping": (
            {"0": 0, "1": 1}
            if task == "classification"
            else None
        ),
        "label_nature": (
            "synthetic"
            if task == "regression"
            else "observed"
        ),
        "validation_status": "exploratory",
        "split": {
            "strategy": "declared_offline_0.4.0",
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "rights_evidence_status": rights["rights_evidence_status"],
        "run_id": run_id,
        "metrics": metrics,
        "test_set_sha256": test_set_sha256,
        "test_set_status": "not_consumed",
        "constant_baseline": (
            constant_baseline if task == "regression" else baseline_class
        ),
        "serialization_format": (
            "maintora.constant.json"
            if model_name == "constant"
            else "ml_core.binary"
        ),
        "serializer_version": "1",
        "model_sha256": _sha256_file(model_path),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if task == "regression":
        manifest.update({
            "target_unit": "cycles",
            "time_unit": "cycles",
            "horizon_definition": {
                "horizon": "until terminal failure",
                "unit": "cycles",
                "event": "terminal_failure",
            },
            "rul_derivation": "derived",
            "rul_tolerance": {
                "type": "absolute",
                "value": 0.0,
                "unit": "cycles",
            },
            "rul_cap": None,
            "rul_counts": {
                "rejected_count": 0,
                "censored_count": 0,
                "negative_count": 0,
                "cap_count": 0,
            },
            "rul_horizon_bins": [
                {"lower": 0.0, "upper": 30.0, "unit": "cycles"},
                {"lower": 30.0, "upper": 60.0, "unit": "cycles"},
                {"lower": 60.0, "upper": 90.0, "unit": "cycles"},
                {"lower": 90.0, "upper": None, "unit": "cycles"},
            ],
            "censored_policy": "exclude_with_count",
            "negative_rul_policy": "reject_file",
        })
    (artifact_path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return OfflineExperimentResult(
        run_id,
        artifact_id,
        run_path,
        artifact_path,
        config,
        metrics,
        manifest,
    )


@dataclass(frozen=True)
class OfflineTestEvaluationResult:
    run_id: str
    artifact_id: str
    metrics: dict[str, object]
    manifest: dict[str, object]


def evaluate_offline_test_set(
    workspace_root: Path,
    run_id: str,
    *,
    confirmed: bool,
) -> OfflineTestEvaluationResult:
    if confirmed is not True:
        raise ValueError("explicit confirmation is required to evaluate the offline final test set")
    run_path = workspace_root / "experiments" / run_id
    if not run_path.is_dir():
        raise ValueError("offline experiment was not found")
    try:
        config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
        test_set = json.loads((run_path / "test-set.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read offline experiment: {error}") from error
    if not isinstance(config, dict) or not isinstance(metrics, dict) or not isinstance(test_set, list):
        raise ValueError("offline experiment metadata is invalid")
    if config.get("run_id") != run_id or config.get("test_set_status") != "not_consumed":
        raise OfflineTestSetAlreadyConsumed("offline final test set is already consumed or unavailable")
    artifact_id = config.get("artifact_id")
    if not isinstance(artifact_id, str):
        # Artifact ID is persisted in the manifest and can be recovered from the run config below.
        artifact_id = ""
    artifact_id = config.get("artifact_id")
    if not isinstance(artifact_id, str):
        # Training config stores the artifact ID in the in-process result only; locate it by run_id.
        matches = []
        for candidate in sorted((workspace_root / "artifacts").glob("*")):
            try:
                candidate_manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(candidate_manifest, dict) and candidate_manifest.get("run_id") == run_id:
                matches.append((candidate.name, candidate_manifest))
        if len(matches) != 1:
            raise ValueError("offline experiment has no unique artifact")
        artifact_id, artifact_manifest = matches[0]
    else:
        artifact_manifest = json.loads(
            (workspace_root / "artifacts" / artifact_id / "manifest.json").read_text(
                encoding="utf-8"
            )
        )

    lock_path = run_path / ".test-evaluation.lock"
    try:
        lock_descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise OfflineTestSetAlreadyConsumed("offline final test-set evaluation is already in progress") from error

    try:
        os.close(lock_descriptor)
        manifest_path = workspace_root / "artifacts" / artifact_id / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read offline artifact manifest: {error}") from error
        if not isinstance(manifest, dict) or manifest.get("run_id") != run_id:
            raise ValueError("offline artifact does not belong to this experiment")
        if manifest.get("test_set_status") != "not_consumed":
            raise OfflineTestSetAlreadyConsumed("offline final test set has already been consumed")

        test_set_bytes = (run_path / "test-set.json").read_bytes()
        expected_digest = config.get("test_set_sha256")
        if not isinstance(expected_digest, str) or _sha256_bytes(test_set_bytes) != expected_digest:
            raise ValueError("offline test-set checksum mismatch")
        feature_columns = config.get("feature_columns")
        if not isinstance(feature_columns, list) or not feature_columns:
            raise ValueError("offline experiment feature schema is invalid")
        X_test = np.asarray(
            [[float(record["values"][column]) for column in feature_columns] for record in test_set],
            dtype=np.float64,
        )
        y_test = np.asarray([float(record["target"]) for record in test_set], dtype=np.float64)
        if not np.isfinite(X_test).all() or not np.isfinite(y_test).all():
            raise ValueError("offline test set contains non-finite values")

        model_name = config.get("model")
        model_path = workspace_root / "artifacts" / artifact_id / "model.bin"
        if model_name == "constant":
            constant_document = json.loads(model_path.read_text(encoding="utf-8"))
            predicted = np.full(len(test_set), float(constant_document["constant_baseline"]))
        else:
            model_types = {
                "DecisionTreeRegressor": "DecisionTreeRegressor",
                "RandomForestRegressor": "RandomForestRegressor",
                "GradientBoostingRegressor": "GradientBoostingRegressor",
                "GradientBoostingClassifier": "GradientBoostingClassifier",
            }
            model_type_name = model_types.get(str(model_name))
            if model_type_name is None:
                raise ValueError("unsupported offline experiment model")
            model = getattr(load_ml_core(), model_type_name)()
            model.load(str(model_path))
            predicted = np.asarray(
                model.predict(np.asfortranarray(X_test)),
                dtype=np.float64,
            ).reshape(-1)
        if predicted.shape != y_test.shape:
            raise ValueError("offline model returned an unexpected test prediction shape")

        if config.get("task") == "regression":
            test_metrics: dict[str, object] = regression_metrics(y_test, predicted)
            baseline_value = config.get("constant_baseline")
            if baseline_value is None:
                baseline_value = manifest.get("constant_baseline")
            if baseline_value is None:
                baseline_value = 0.0
            baseline_test_metrics = regression_metrics(
                y_test,
                np.full(len(y_test), float(baseline_value)),
            )
            test_metrics = {
                "selected": test_metrics,
                "baseline": baseline_test_metrics,
            }
        else:
            baseline_value = config.get("constant_baseline")
            if baseline_value is None:
                baseline_value = manifest.get("constant_baseline")
            test_metrics = {
                "selected": _classification_metrics(y_test, predicted),
                "baseline": _classification_metrics(
                    y_test,
                    np.full(len(y_test), float(baseline_value)),
                ),
            }

        evaluation = {
            "run_id": run_id,
            "artifact_id": artifact_id,
            "test_set_status": "consumed",
            "metrics": test_metrics,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_path / "test-evaluation.json").write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        metrics["test_set_status"] = "consumed"
        metrics["test"] = test_metrics
        (run_path / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        manifest["test_set_status"] = "consumed"
        manifest["metrics"] = metrics
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        config["test_set_status"] = "consumed"
        (run_path / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return OfflineTestEvaluationResult(run_id, artifact_id, metrics, manifest)
    except Exception:
        # A failed evaluation remains consumed under the 0.4.0 one-shot rule.
        return_status = run_path / "test-evaluation.json"
        if not return_status.exists():
            failure = {
                "run_id": run_id,
                "test_set_status": "failed",
                "metrics": None,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            (run_path / "test-evaluation.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        raise
