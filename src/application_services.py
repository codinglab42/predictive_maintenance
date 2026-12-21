"""Application-level catalog services shared by HTTP and local callers."""

from __future__ import annotations

import json
from pathlib import Path

from src.artifact_management import load_active_artifacts, load_verified_artifact
from src.local_workspace import load_workspace_datasets


def list_datasets(workspace_root: Path) -> list[dict[str, object]]:
    return [
        {
            "dataset_id": item.dataset_id,
            "dataset_type": item.manifest["dataset_type"],
            "row_count": item.contract.get("row_count"),
        }
        for item in load_workspace_datasets(workspace_root)
    ]


def list_artifacts(
    workspace_root: Path,
    scenario_id: str | None,
    task: str,
) -> list[dict[str, object]]:
    artifacts: list[dict[str, object]] = []
    artifacts_root = workspace_root / "artifacts"
    if not artifacts_root.exists():
        return artifacts

    for artifact_directory in sorted(artifacts_root.glob("*")):
        if not artifact_directory.is_dir():
            continue
        try:
            loaded = load_verified_artifact(
                workspace_root,
                artifact_directory.name,
            )
        except ValueError as error:
            artifacts.append(
                {
                    "artifact_id": artifact_directory.name,
                    "compatible": False,
                    "reason": str(error),
                }
            )
            continue

        manifest = loaded.manifest
        target_type = manifest.get("target_type")
        compatible = (
            (scenario_id is None or manifest.get("scenario_id") == scenario_id)
            and manifest.get("task") == task
        )
        artifacts.append(
            {
                "artifact_id": loaded.artifact_id,
                "manifest_version": manifest.get("manifest_version"),
                "scenario_id": manifest["scenario_id"],
                "task": manifest["task"],
                "target_type": target_type,
                "model": manifest["model"],
                "engine_version": manifest["engine_version"],
                "serialization_format": manifest.get("serialization_format"),
                "serializer_version": manifest.get("serializer_version"),
                "model_sha256": manifest["model_sha256"],
                "feature_columns": manifest.get("feature_columns"),
                "target_column": manifest.get("target_column"),
                "split": manifest.get("split"),
                "label_nature": manifest["label_nature"],
                "validation_status": manifest["validation_status"],
                "target_unit": manifest.get("target_unit"),
                "time_unit": manifest.get("time_unit"),
                "horizon_definition": manifest.get("horizon_definition"),
                "rul_derivation": manifest.get("rul_derivation"),
                "rul_tolerance": manifest.get("rul_tolerance"),
                "rul_cap": manifest.get("rul_cap"),
                "rul_counts": manifest.get("rul_counts"),
                "rul_horizon_bins": manifest.get("rul_horizon_bins"),
                "rul_horizon_coverage": manifest.get("metrics", {}).get(
                    "rul_horizon_coverage"
                )
                if isinstance(manifest.get("metrics"), dict)
                else None,
                "censored_policy": manifest.get("censored_policy"),
                "negative_rul_policy": manifest.get("negative_rul_policy"),
                "metrics": manifest["metrics"],
                "compatible": compatible,
                "reason": None if compatible else "Scenario/task compatibility mismatch.",
            }
        )
    return artifacts


def get_active_catalog(workspace_root: Path) -> dict[str, object]:
    return {
        "manifest_version": "0.2.0",
        "active": load_active_artifacts(workspace_root),
    }


def list_regression_runs(workspace_root: Path) -> list[dict[str, object]]:
    runs_root = workspace_root / "experiments"
    if not runs_root.exists():
        return []
    runs: list[dict[str, object]] = []
    for run_path in sorted(runs_root.iterdir()):
        if not run_path.is_dir() or run_path.name.startswith("."):
            continue
        config_path = run_path / "config.json"
        metrics_path = run_path / "metrics.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read experiment {run_path.name}: {error}") from error
        if not isinstance(config, dict) or config.get("task") != "regression":
            continue
        if config.get("run_id") != run_path.name or not isinstance(metrics, dict):
            raise ValueError(f"regression experiment metadata is invalid: {run_path.name}")
        artifact_id = config.get("artifact_id")
        if not isinstance(artifact_id, str):
            for artifact_directory in sorted((workspace_root / "artifacts").glob("*")):
                try:
                    candidate = json.loads(
                        (artifact_directory / "manifest.json").read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(candidate, dict) and candidate.get("run_id") == run_path.name:
                    artifact_id = str(candidate.get("artifact_id", artifact_directory.name))
                    break
            if not isinstance(artifact_id, str):
                raise ValueError(f"regression experiment has no artifact ID: {run_path.name}")
        try:
            manifest = json.loads(
                (workspace_root / "artifacts" / artifact_id / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read artifact for experiment {run_path.name}: {error}") from error
        if (
            not isinstance(manifest, dict)
            or manifest.get("artifact_id") != artifact_id
            or manifest.get("run_id") != run_path.name
        ):
            raise ValueError(f"regression experiment artifact is inconsistent: {run_path.name}")
        consumed = (
            manifest.get("test_set_status") == "consumed"
            or (run_path / "test-evaluation.json").exists()
        )
        runs.append(
            {
                "run_id": run_path.name,
                "artifact_id": artifact_id,
                "scenario_id": config.get("scenario_id"),
                "target_type": config.get("target_type"),
                "model": config.get("model"),
                "validation_metrics": metrics.get("validation"),
                "test_set_status": "consumed" if consumed else "not_consumed",
            }
        )
    return runs
