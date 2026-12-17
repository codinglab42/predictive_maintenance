"""Application-level catalog services shared by HTTP and local callers."""

from __future__ import annotations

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
                "scenario_id": manifest["scenario_id"],
                "task": manifest["task"],
                "target_type": target_type,
                "model": manifest["model"],
                "engine_version": manifest["engine_version"],
                "label_nature": manifest["label_nature"],
                "validation_status": manifest["validation_status"],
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
