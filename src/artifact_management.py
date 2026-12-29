"""Artifact integrity, activation and batch inference for application 0.2.0."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import uuid

import numpy as np

from src.ml_core_loader import load_ml_core


ACTIVE_ARTIFACTS_FILE = "active-artifacts.json"
ACTIVATION_HISTORY_FILE = "artifact-activation-history.jsonl"
ML_CORE_SERIALIZER_VERSION = 2
CONSTANT_MODEL_SERIALIZER_VERSION = 1
ML_CORE_SERIALIZATION_MAGIC = 0x4C4D4C42


@dataclass(frozen=True)
class ArtifactLoadResult:
    artifact_id: str
    artifact_path: Path
    manifest: dict[str, object]


@dataclass(frozen=True)
class BatchInferenceResult:
    batch_id: str
    batch_path: Path
    artifact_id: str
    row_count: int
    manifest: dict[str, object]
    preview_rows: list[dict[str, object]]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_artifact(workspace_root: Path, artifact_id: str) -> ArtifactLoadResult:
    artifact_path = workspace_root / "artifacts" / artifact_id
    manifest_path = artifact_path / "manifest.json"
    model_path = artifact_path / "model.bin"
    if not artifact_path.is_dir():
        raise ValueError(f"artifact does not exist: {artifact_id}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read artifact manifest {manifest_path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"artifact manifest must be a JSON object: {manifest_path}")
    if manifest.get("manifest_version") not in {"0.2.0", "0.3.0", "0.4.0"}:
        raise ValueError("unsupported artifact manifest version")
    if manifest.get("artifact_id") != artifact_id:
        raise ValueError("artifact manifest ID mismatch")
    model_name = manifest.get("model")
    if model_name not in {
        "GradientBoostingClassifier",
        "GradientBoostingRegressor",
        "DecisionTreeRegressor",
        "RandomForestRegressor",
        "gradient_boosting",
        "decision_tree",
        "random_forest",
        "constant",
    }:
        raise ValueError("artifact model is not supported")
    if manifest.get("engine_version") != "ml_core 4.7.0":
        raise ValueError("artifact engine version is incompatible")
    if manifest.get("manifest_version") == "0.3.0":
        expected_serialization = (
            ("maintora.constant.json", CONSTANT_MODEL_SERIALIZER_VERSION)
            if model_name == "constant"
            else ("ml_core.binary", ML_CORE_SERIALIZER_VERSION)
        )
        if (
            manifest.get("serialization_format"),
            manifest.get("serializer_version"),
        ) != expected_serialization:
            raise ValueError("artifact serialization format is incompatible")
    task = manifest.get("task")
    if task not in {"classification", "regression"}:
        raise ValueError("artifact task is incompatible")
    target_type = manifest.get("target_type")
    if task == "regression" and target_type not in {"continuous_generic", "rul"}:
        raise ValueError("regression artifact target type is incompatible")
    feature_columns = manifest.get("feature_columns")
    class_mapping = manifest.get("class_mapping")
    if not isinstance(feature_columns, list) or not feature_columns or len(feature_columns) > 128:
        raise ValueError("artifact feature schema is invalid")
    if task == "classification" and (
        not isinstance(class_mapping, dict) or len(class_mapping) != 2
    ):
        raise ValueError("artifact class mapping is invalid")
    if task == "regression":
        target_unit = manifest.get("target_unit")
        if not isinstance(target_unit, str) or not target_unit.strip():
            raise ValueError("regression artifact target unit is missing")
    if task == "regression" and target_type == "rul":
        horizon = manifest.get("horizon_definition")
        tolerance = manifest.get("rul_tolerance")
        rul_counts = manifest.get("rul_counts")
        horizon_bins = manifest.get("rul_horizon_bins")
        if (
            not isinstance(manifest.get("time_unit"), str)
            or not manifest["time_unit"].strip()
            or not isinstance(horizon, dict)
            or not all(
                isinstance(horizon.get(field), str) and horizon[field].strip()
                for field in ("horizon", "unit", "event")
            )
            or horizon.get("unit") != manifest["time_unit"]
            or manifest.get("label_nature") not in {"observed", "proxy", "synthetic"}
            or manifest.get("validation_status")
            not in {"not_validated", "exploratory", "independent_test", "observed_validation"}
            or manifest.get("rul_derivation") not in {"derived", "provided"}
            or not isinstance(tolerance, dict)
            or tolerance.get("type") != "absolute"
            or not isinstance(tolerance.get("value"), (int, float))
            or isinstance(tolerance.get("value"), bool)
            or not math.isfinite(float(tolerance["value"]))
            or float(tolerance["value"]) < 0.0
            or tolerance.get("unit") != manifest["time_unit"]
            or manifest.get("censored_policy") not in {"exclude_with_count", "reject_file"}
            or manifest.get("negative_rul_policy") not in {"drop_and_count", "reject_file"}
            or not isinstance(rul_counts, dict)
            or not isinstance(horizon_bins, list)
            or not horizon_bins
        ):
            raise ValueError("RUL artifact metadata is incomplete or invalid")
        expected_lower = 0.0
        for index, rul_bin in enumerate(horizon_bins):
            if not isinstance(rul_bin, dict):
                raise ValueError(f"RUL artifact horizon bin {index + 1} is invalid")
            lower = rul_bin.get("lower")
            upper = rul_bin.get("upper")
            if (
                isinstance(lower, bool)
                or not isinstance(lower, (int, float))
                or not math.isfinite(float(lower))
                or not math.isclose(
                    float(lower),
                    expected_lower,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                or rul_bin.get("unit") != manifest["time_unit"]
                or (
                    upper is not None
                    and (
                        isinstance(upper, bool)
                        or not isinstance(upper, (int, float))
                        or not math.isfinite(float(upper))
                        or float(upper) <= float(lower)
                    )
                )
                or (upper is None and index != len(horizon_bins) - 1)
            ):
                raise ValueError(f"RUL artifact horizon bin {index + 1} is invalid")
            if upper is not None:
                expected_lower = float(upper)
        if horizon_bins[-1].get("upper") is not None:
            raise ValueError("RUL artifact horizon bins must cover the unbounded tail")
        rul_cap = manifest.get("rul_cap")
        if (
            rul_cap is not None
            and (
                isinstance(rul_cap, bool)
                or not isinstance(rul_cap, (int, float))
                or not math.isfinite(float(rul_cap))
                or float(rul_cap) < 0.0
            )
        ):
            raise ValueError("RUL artifact cap metadata is invalid")
    if not model_path.is_file():
        raise ValueError(f"artifact model file is missing: {model_path}")
    expected_sha256 = manifest.get("model_sha256")
    if not isinstance(expected_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", expected_sha256) is None:
        raise ValueError("artifact model checksum is malformed")
    if _sha256_file(model_path) != expected_sha256:
        raise ValueError("artifact model checksum mismatch")
    if manifest.get("serialization_format") == "maintora.constant.json":
        try:
            constant_document = json.loads(model_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"constant model serialization is invalid: {error}") from error
        if (
            not isinstance(constant_document, dict)
            or constant_document.get("model_type") != "constant"
            or constant_document.get("format_version")
            != CONSTANT_MODEL_SERIALIZER_VERSION
        ):
            raise ValueError("constant model serialization format is incompatible")
    elif manifest.get("serialization_format") == "ml_core.binary":
        try:
            with model_path.open("rb") as model_file:
                header = model_file.read(8)
        except OSError as error:
            raise ValueError(f"could not read model serialization header: {error}") from error
        if len(header) != 8:
            raise ValueError("model serialization header is truncated")
        magic, version = struct.unpack("<II", header)
        if (
            magic != ML_CORE_SERIALIZATION_MAGIC
            or version != ML_CORE_SERIALIZER_VERSION
        ):
            raise ValueError("model serialization header is incompatible")
    return ArtifactLoadResult(artifact_id, artifact_path, manifest)


def load_active_artifacts(workspace_root: Path) -> dict[str, dict[str, object]]:
    path = workspace_root / ACTIVE_ARTIFACTS_FILE
    if not path.exists():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read active artifact references: {error}") from error
    if not isinstance(document, dict) or document.get("manifest_version") != "0.2.0":
        raise ValueError("active artifact reference file is invalid")
    active = document.get("active")
    if not isinstance(active, dict):
        raise ValueError("active artifact reference list is invalid")
    return active


def activate_artifact(
    workspace_root: Path,
    artifact_id: str,
    scenario_id: str,
    task: str,
    reason: str,
    target_type: str = "binary_classification",
) -> dict[str, object]:
    if not reason.strip():
        raise ValueError("activation reason must not be empty")
    if task not in {"classification", "regression"}:
        raise ValueError("only classification and regression tasks are supported")
    if not isinstance(target_type, str) or not target_type.strip():
        raise ValueError("target_type must be a non-empty string")
    loaded = load_verified_artifact(workspace_root, artifact_id)
    manifest = loaded.manifest
    if manifest.get("scenario_id") != scenario_id:
        raise ValueError("artifact scenario is incompatible with activation scenario")
    if manifest.get("task") != task:
        raise ValueError("artifact task is incompatible with activation task")
    manifest_target_type = manifest.get("target_type")
    if manifest_target_type is not None and manifest_target_type != target_type:
        raise ValueError("artifact target type is incompatible with activation target type")

    workspace_root.mkdir(parents=True, exist_ok=True)
    active_path = workspace_root / ACTIVE_ARTIFACTS_FILE
    previous_active = load_active_artifacts(workspace_root)
    key = (
        f"{scenario_id}/{task}"
        if task == "classification" and target_type == "binary_classification"
        else f"{scenario_id}/{task}/{target_type}"
    )
    previous = previous_active.get(key)
    previous_id = previous.get("artifact_id") if isinstance(previous, dict) else None
    timestamp = datetime.now(timezone.utc).isoformat()
    reference = {
        "scenario_id": scenario_id,
        "task": task,
        "target_type": target_type,
        "artifact_id": artifact_id,
        "model_sha256": manifest["model_sha256"],
        "activated_at_utc": timestamp,
        "reason": reason,
    }
    previous_active[key] = reference
    document = {"manifest_version": "0.2.0", "active": previous_active}
    staging = active_path.with_name(active_path.name + ".tmp")
    staging.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, active_path)
    history_path = workspace_root / ACTIVATION_HISTORY_FILE
    history_entry = {
        "scenario_id": scenario_id,
        "task": task,
        "target_type": target_type,
        "previous_artifact_id": previous_id,
        "new_artifact_id": artifact_id,
        "timestamp_utc": timestamp,
        "reason": reason,
    }
    with history_path.open("a", encoding="utf-8") as history:
        history.write(json.dumps(history_entry, ensure_ascii=False, allow_nan=False) + "\n")
    return reference


def rollback_artifact(
    workspace_root: Path,
    scenario_id: str,
    task: str,
    target_type: str,
    reason: str,
) -> dict[str, object]:
    if not reason.strip():
        raise ValueError("rollback reason must not be empty")
    if task not in {"classification", "regression"}:
        raise ValueError("only classification and regression tasks are supported")
    if not isinstance(target_type, str) or not target_type.strip():
        raise ValueError("target_type must be a non-empty string")

    active = load_active_artifacts(workspace_root)
    key = (
        f"{scenario_id}/{task}"
        if task == "classification" and target_type == "binary_classification"
        else f"{scenario_id}/{task}/{target_type}"
    )
    reference = active.get(key)
    if not isinstance(reference, dict) and task == "classification" and target_type == "binary_classification":
        reference = active.get(f"{scenario_id}/{task}")
    if not isinstance(reference, dict) or not isinstance(reference.get("artifact_id"), str):
        raise ValueError("no active artifact is registered for rollback")
    current_artifact_id = reference["artifact_id"]

    history_path = workspace_root / ACTIVATION_HISTORY_FILE
    try:
        history_lines = history_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"could not read artifact activation history: {error}") from error
    history: list[dict[str, object]] = []
    for line_number, line in enumerate(history_lines, start=1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"artifact activation history is invalid at line {line_number}: {error}"
            ) from error
        if not isinstance(entry, dict):
            raise ValueError(f"artifact activation history line {line_number} is not an object")
        history.append(entry)

    visited: set[str] = set()
    while current_artifact_id not in visited:
        visited.add(current_artifact_id)
        activation = next(
            (
                entry for entry in reversed(history)
                if entry.get("scenario_id") == scenario_id
                and entry.get("task") == task
                and entry.get("new_artifact_id") == current_artifact_id
                and _history_entry_target_type(workspace_root, entry) == target_type
            ),
            None,
        )
        if activation is None:
            break
        previous_id = activation.get("previous_artifact_id")
        if not isinstance(previous_id, str) or not previous_id:
            break
        try:
            previous = load_verified_artifact(workspace_root, previous_id)
        except ValueError:
            current_artifact_id = previous_id
            continue
        previous_manifest = previous.manifest
        if (
            previous_manifest.get("scenario_id") == scenario_id
            and previous_manifest.get("task") == task
            and previous_manifest.get("target_type", target_type) == target_type
        ):
            return activate_artifact(
                workspace_root,
                previous_id,
                scenario_id,
                task,
                f"Rollback: {reason.strip()}",
                target_type,
            )
        current_artifact_id = previous_id

    raise ValueError("no compatible previous artifact is available for rollback")


def _history_entry_target_type(
    workspace_root: Path,
    entry: dict[str, object],
) -> str | None:
    target_type = entry.get("target_type")
    if isinstance(target_type, str):
        return target_type
    task = entry.get("task")
    if task == "classification":
        return "binary_classification"
    for artifact_id in (entry.get("new_artifact_id"), entry.get("previous_artifact_id")):
        if not isinstance(artifact_id, str):
            continue
        try:
            manifest = load_verified_artifact(workspace_root, artifact_id).manifest
        except ValueError:
            continue
        manifest_target_type = manifest.get("target_type")
        if isinstance(manifest_target_type, str):
            return manifest_target_type
    return None


def get_active_artifact(
    workspace_root: Path,
    scenario_id: str,
    task: str,
    target_type: str = "binary_classification",
) -> ArtifactLoadResult:
    active = load_active_artifacts(workspace_root)
    key = (
        f"{scenario_id}/{task}"
        if task == "classification" and target_type == "binary_classification"
        else f"{scenario_id}/{task}/{target_type}"
    )
    reference = active.get(key)
    if (
        reference is None
        and task == "classification"
        and target_type == "binary_classification"
    ):
        reference = active.get(f"{scenario_id}/{task}")
    if not isinstance(reference, dict):
        raise ValueError("no active artifact is registered for this scenario and task")
    artifact_id = reference.get("artifact_id")
    if not isinstance(artifact_id, str):
        raise ValueError("active artifact reference has no artifact ID")
    loaded = load_verified_artifact(workspace_root, artifact_id)
    if loaded.manifest.get("scenario_id") != scenario_id:
        raise ValueError("active artifact scenario is incompatible; activation was not changed")
    if loaded.manifest.get("task") != task:
        raise ValueError("active artifact task is incompatible; activation was not changed")
    manifest_target_type = loaded.manifest.get("target_type")
    if manifest_target_type is not None and manifest_target_type != target_type:
        raise ValueError("active artifact target type is incompatible; activation was not changed")
    if reference.get("model_sha256") != loaded.manifest["model_sha256"]:
        raise ValueError("active artifact checksum is incompatible; activation was not changed")
    return loaded


def run_batch_inference(
    workspace_root: Path,
    scenario_id: str,
    task: str,
    source_path: Path,
    target_type: str = "binary_classification",
) -> BatchInferenceResult:
    loaded = get_active_artifact(workspace_root, scenario_id, task, target_type)
    manifest = loaded.manifest
    feature_columns = list(manifest["feature_columns"])
    try:
        file_size = source_path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect batch CSV {source_path}: {error}") from error
    if file_size > 10 * 1024 * 1024:
        raise ValueError("CSV file exceeds the 10485760-byte limit")
    if len(feature_columns) > 128:
        raise ValueError("artifact feature schema exceeds the 128-feature limit")

    rows: list[dict[str, float]] = []
    try:
        with source_path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("batch CSV is empty; a header row is required") from error
            if len(set(header)) != len(header):
                raise ValueError("batch CSV header contains duplicate column names")
            missing = sorted(set(feature_columns) - set(header))
            if missing:
                raise ValueError("batch CSV is missing feature columns: " + ", ".join(missing))
            indices = {column: header.index(column) for column in feature_columns}
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError(
                        f"batch CSV line {line_number} has {len(row)} fields; expected {len(header)}"
                    )
                record: dict[str, float] = {}
                for column in feature_columns:
                    text = row[indices[column]].strip()
                    if not text:
                        raise ValueError(
                            f"batch CSV line {line_number} has a missing feature value for {column}"
                        )
                    try:
                        value = float(text)
                    except ValueError as error:
                        raise ValueError(
                            f"batch CSV line {line_number} has a non-numeric feature {column}"
                        ) from error
                    if not math.isfinite(value):
                        raise ValueError(
                            f"batch CSV line {line_number} has a non-finite feature {column}"
                        )
                    record[column] = value
                rows.append(record)
                if len(rows) > 100_000:
                    raise ValueError("CSV exceeds the 100000-row data limit")
    except UnicodeDecodeError as error:
        raise ValueError(f"batch CSV is not valid UTF-8: {source_path}") from error
    except csv.Error as error:
        raise ValueError(f"invalid batch CSV syntax in {source_path}: {error}") from error
    if not rows:
        raise ValueError("batch CSV contains no data rows")

    X = np.asarray(
        [[record[column] for column in feature_columns] for record in rows],
        dtype=np.float64,
    )
    model_name = manifest["model"]
    if model_name == "constant":
        constant_document = json.loads(
            (loaded.artifact_path / "model.bin").read_text(encoding="utf-8")
        )
        constant_baseline = float(constant_document["constant_baseline"])
        predicted = np.full(len(rows), constant_baseline, dtype=np.float64)
    else:
        model_types = {
            "decision_tree": "DecisionTreeRegressor",
            "random_forest": "RandomForestRegressor",
            "gradient_boosting": "GradientBoostingRegressor",
        }
        model_type = getattr(load_ml_core(), model_types.get(model_name, model_name))
        model = model_type()
        model.load(str(loaded.artifact_path / "model.bin"))
        predicted = np.asarray(
            model.predict(np.asfortranarray(X)),
            dtype=np.float64,
        ).reshape(-1)
    if predicted.shape != (len(rows),):
        raise ValueError("model returned an unexpected batch prediction shape")
    if not np.isfinite(predicted).all():
        raise ValueError("model returned non-finite batch predictions")

    reverse_class_mapping = (
        {
            float(numeric): label
            for label, numeric in manifest["class_mapping"].items()
        }
        if manifest["task"] == "classification"
        else None
    )
    batch_id = uuid.uuid4().hex
    batch_directory = loaded.artifact_path / "batch-results"
    batch_directory.mkdir(parents=True, exist_ok=True)
    batch_path = batch_directory / f"{batch_id}.csv"
    fieldnames = [
        "scenario_id",
        "task",
        "target_type",
        "target_unit",
        "model",
        "model_version",
        "artifact_id",
        "source_row",
        *feature_columns,
        "predicted_value",
        "predicted_label",
        "predicted_numeric_label",
        "label_nature",
        "validation_status",
    ]
    preview_rows: list[dict[str, object]] = []
    with batch_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, (record, numeric_label) in enumerate(zip(rows, predicted, strict=True), start=1):
            output_row = {
                "scenario_id": scenario_id,
                "task": task,
                "target_type": manifest.get(
                    "target_type",
                    "binary_classification" if task == "classification" else "",
                ),
                "target_unit": manifest.get("target_unit", ""),
                "model": manifest["model"],
                "model_version": manifest["engine_version"],
                "artifact_id": loaded.artifact_id,
                "source_row": row_index,
                **record,
                "predicted_value": (
                    float(numeric_label)
                    if task == "regression"
                    else reverse_class_mapping.get(float(numeric_label), str(numeric_label))
                ),
                "predicted_label": (
                    reverse_class_mapping.get(float(numeric_label), str(numeric_label))
                    if reverse_class_mapping is not None
                    else float(numeric_label)
                ),
                "predicted_numeric_label": float(numeric_label),
                "label_nature": manifest["label_nature"],
                "validation_status": manifest["validation_status"],
            }
            writer.writerow(output_row)
            if len(preview_rows) < 20:
                preview_rows.append(output_row)
    return BatchInferenceResult(
        batch_id=batch_id,
        batch_path=batch_path,
        artifact_id=loaded.artifact_id,
        row_count=len(rows),
        manifest=manifest,
        preview_rows=preview_rows,
    )
