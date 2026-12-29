"""Offline JSON and HTML reports for 0.4.0 release evidence."""

from __future__ import annotations

import html
import json
from pathlib import Path

from src.rights_evidence import check_rights_action


def export_release_report(
    workspace_root: Path,
    run_id: str,
    report_format: str,
) -> tuple[bytes, str]:
    if report_format not in {"json", "html"}:
        raise ValueError("report format must be json or html")
    run_path = workspace_root / "experiments" / run_id
    if not run_path.is_dir():
        raise ValueError("experiment run was not found")
    try:
        config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read experiment report: {error}") from error
    if not isinstance(config, dict) or not isinstance(metrics, dict):
        raise ValueError("experiment report metadata is invalid")
    if config.get("config_version") != "0.4.0":
        raise ValueError("experiment is not a 0.4.0 run")

    case_id = config.get("case_id")
    if not isinstance(case_id, str):
        raise ValueError("experiment report is missing case_id")
    rights = check_rights_action(
        workspace_root,
        case_id=case_id,
        action="export_report",
    )
    if not rights["allowed"]:
        raise PermissionError(
            f"report export blocked: {rights['reason']} "
            f"(rights_evidence_status={rights['rights_evidence_status']})"
        )

    document = {
        "report_type": "training_evaluation",
        "run_id": run_id,
        "dataset_id": config.get("dataset_id"),
        "case_id": case_id,
        "scenario_id": config.get("scenario_id"),
        "task": config.get("task"),
        "target_type": config.get("target_type"),
        "model": config.get("model"),
        "engine_version": config.get("engine_version"),
        "feature_columns": config.get("feature_columns"),
        "split": config.get("split_assignment"),
        "test_set_status": metrics.get("test_set_status"),
        "validation": metrics.get("validation"),
        "baseline_validation": metrics.get("baseline_validation"),
        "test": metrics.get("test"),
        "limitations": [
            "Public or synthetic data only.",
            "Exploratory evaluation; not industrial validation.",
            "Consulted labels and splits are not claimed as independent test sets.",
        ],
    }
    if report_format == "json":
        payload = (
            json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode("utf-8")
        return payload, "application/json"

    rows = [
        ("report_type", document["report_type"]),
        ("run_id", run_id),
        ("dataset_id", document["dataset_id"]),
        ("case_id", case_id),
        ("scenario_id", document["scenario_id"]),
        ("task", document["task"]),
        ("target_type", document["target_type"]),
        ("model", document["model"]),
        ("engine_version", document["engine_version"]),
        ("test_set_status", document["test_set_status"]),
    ]
    table_rows = "".join(
        f"<tr><th>{html.escape(str(key))}</th><td>{html.escape(str(value))}</td></tr>"
        for key, value in rows
    )
    limitations = "".join(
        f"<li>{html.escape(str(value))}</li>"
        for value in document["limitations"]
    )
    html_document = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        "<title>Maintora 0.4.0 report</title></head><body>"
        "<h1>Maintora 0.4.0 report</h1>"
        "<table>" + table_rows + "</table>"
        "<h2>Validation and test metrics</h2>"
        "<pre>" + html.escape(json.dumps(
            {
                "validation": document["validation"],
                "baseline_validation": document["baseline_validation"],
                "test": document["test"],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )) + "</pre>"
        "<h2>Limitations</h2><ul>" + limitations + "</ul>"
        "</body></html>"
    ).encode("utf-8")
    return html_document, "text/html"
