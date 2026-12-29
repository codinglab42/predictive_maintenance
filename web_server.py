#!/usr/bin/env python3
"""Serve the local, browser-driven IMS demonstration."""

from __future__ import annotations

import json
import re
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from urllib.parse import parse_qs, unquote, urlparse

from plotly.offline import get_plotlyjs

from backend import build_dashboard_contract, load_dashboard_data
from src.dashboard_contract import normalize_dashboard_contract
from src.csv_import import MAX_CSV_BYTES
from src.local_workspace import (
    import_tabular_csv_to_workspace,
    import_temporal_csv_to_workspace,
    load_workspace_datasets,
)
from src.tabular_training import train_tabular_gradient_boosting
from src.regression_training import (
    TestSetAlreadyConsumed,
    evaluate_regression_test_set,
    train_regression_model,
)
from src.artifact_management import (
    activate_artifact,
    rollback_artifact,
    run_batch_inference,
)
from src.application_services import (
    get_active_catalog,
    list_artifacts,
    list_datasets,
    list_regression_runs,
)
from src.dataset_adapters import (
    cancel_offline_import,
    list_case_catalog,
    load_offline_import_statuses,
    prepare_offline_import,
    publish_offline_import,
)
from src.rights_evidence import (
    check_rights_action,
    load_rights_evidence,
    register_rights_evidence,
)
from src.offline_experiments import (
    OfflineTestSetAlreadyConsumed,
    evaluate_offline_test_set,
    train_offline_experiment,
)
from src.model_packages import export_model_package, reimport_model_package
from src.release_reports import export_release_report


WEB_DIR = Path(__file__).resolve().parent / "web"
SYNTHETIC_SCENARIO_PATH = Path(__file__).resolve().parent / "data/samples/dashboard-synthetic.json"
TEMPORAL_CSV_IMPORT_PATH = "/api/import/temporal-csv"
TABULAR_CSV_IMPORT_PATH = "/api/import/tabular-csv"


def build_payload(scenario_id: str = "nasa-ims-2nd-test") -> dict[str, object]:
    if scenario_id == "nasa-ims-2nd-test":
        return build_dashboard_contract(load_dashboard_data())
    if scenario_id == "synthetic-multi-asset":
        scenario_document = json.loads(SYNTHETIC_SCENARIO_PATH.read_text(encoding="utf-8"))
        if not isinstance(scenario_document, dict):
            raise ValueError("Synthetic dashboard scenario must be a JSON object.")
        return normalize_dashboard_contract(scenario_document)
    raise ValueError(f"Unknown dashboard scenario: {scenario_id}")


def _load_workspace_scenarios(
    workspace_root: Path,
) -> tuple[dict[str, bytes], list[dict[str, str]]]:
    scenario_payloads: dict[str, bytes] = {}
    scenario_descriptors: list[dict[str, str]] = []
    for imported in load_workspace_datasets(workspace_root):
        if imported.manifest.get("dataset_type") != "temporal_observations":
            continue
        scenario_id = f"dataset-{imported.dataset_id}"
        scenario_record = imported.contract["scenario"]
        scenario_payloads[scenario_id] = json.dumps(
            imported.contract, allow_nan=False
        ).encode("utf-8")
        scenario_descriptors.append(
            {
                "scenario_id": scenario_id,
                "scenario_name": str(
                    scenario_record.get("scenario_name", scenario_record["scenario_id"])
                ),
                "scenario_type": str(scenario_record["scenario_type"]),
            }
        )
    return scenario_payloads, scenario_descriptors


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args,
        payload: bytes,
        scenario_payloads: dict[str, bytes] | None = None,
        scenarios: bytes | None = None,
        scenario_descriptors: list[dict[str, str]] | None = None,
        workspace_root: Path | None = None,
        scenario_lock: threading.Lock | None = None,
        authorized_data_root: Path | None = None,
        **kwargs,
    ):
        self.payload = payload
        self.scenario_payloads = (
            scenario_payloads if scenario_payloads is not None else {}
        )
        self.scenarios = scenarios
        self.scenario_descriptors = scenario_descriptors
        self.workspace_root = workspace_root
        self.scenario_lock = scenario_lock
        self.authorized_data_root = (
            authorized_data_root
            if authorized_data_root is not None
            else Path("/mnt/shared/ai-devel/predictive-maintenance/raw")
        )
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/api.js": ("api.js", "text/javascript; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
        }
        if self.path.startswith("/api/reports/") and self.workspace_root is not None:
            report_name = self.path.removeprefix("/api/reports/")
            if "/" in report_name or "." not in report_name:
                self.send_error(404)
                return
            run_id, report_format = report_name.rsplit(".", 1)
            if not re.fullmatch(r"[0-9a-f]+", run_id):
                self.send_error(404)
                return
            try:
                payload, content_type = export_release_report(
                    self.workspace_root,
                    run_id,
                    report_format,
                )
            except (ValueError, PermissionError, OSError) as error:
                self._send_json(400, {"error": str(error)})
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path.startswith("/api/model-packages/") and self.path.endswith(".zip") and self.workspace_root is not None:
            artifact_id = self.path.removeprefix("/api/model-packages/").removesuffix(".zip")
            if not re.fullmatch(r"[0-9a-f]+", artifact_id):
                self.send_error(404)
                return
            try:
                package_path = export_model_package(self.workspace_root, artifact_id)
            except (ValueError, PermissionError, OSError) as error:
                self._send_json(400, {"error": str(error)})
                return
            content = package_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Content-Disposition", f'attachment; filename="{artifact_id}.zip"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)
            return
        if self.path.startswith("/api/batch-results/") and self.workspace_root is not None:
            parts = self.path.removeprefix("/api/batch-results/").split("/")
            if len(parts) != 2:
                self.send_error(404)
                return
            artifact_id, batch_name = parts
            if not artifact_id or not re.fullmatch(r"[0-9a-f]+", artifact_id):
                self.send_error(404)
                return
            if not re.fullmatch(r"[0-9a-f]+\.csv", batch_name):
                self.send_error(404)
                return
            batch_path = self.workspace_root / "artifacts" / artifact_id / "batch-results" / batch_name
            if not batch_path.is_file():
                self.send_error(404)
                return
            content = batch_path.read_bytes()
            content_type = "text/csv; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)
            return
        if self.path == "/api/datasets" and self.workspace_root is not None:
            datasets = list_datasets(self.workspace_root)
            content = json.dumps(datasets, allow_nan=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/cases" and self.workspace_root is not None:
            content = json.dumps(
                list_case_catalog(self.workspace_root),
                allow_nan=False,
            ).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/offline-imports" and self.workspace_root is not None:
            content = json.dumps(
                load_offline_import_statuses(self.workspace_root),
                allow_nan=False,
            ).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/rights" and self.workspace_root is not None:
            content = json.dumps(
                load_rights_evidence(self.workspace_root),
                allow_nan=False,
            ).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/offline-runs" and self.workspace_root is not None:
            runs: list[dict[str, object]] = []
            runs_root = self.workspace_root / "experiments"
            if runs_root.exists():
                for run_path in sorted(runs_root.iterdir()):
                    if not run_path.is_dir():
                        continue
                    try:
                        config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
                        metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if config.get("config_version") == "0.4.0":
                        runs.append({
                            "run_id": config["run_id"],
                            "dataset_id": config.get("dataset_id"),
                            "case_id": config.get("case_id"),
                            "task": config.get("task"),
                            "model": config.get("model"),
                            "test_set_status": metrics.get("test_set_status"),
                            "validation": metrics.get("validation"),
                            "row_counts": metrics.get("row_counts"),
                        })
            content = json.dumps(runs, allow_nan=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path.startswith("/api/artifacts") and self.workspace_root is not None:
            query = parse_qs(urlparse(self.path).query)
            scenario_id = query.get("scenario_id", [None])[0]
            task = query.get("task", ["classification"])[0]
            artifacts = list_artifacts(self.workspace_root, scenario_id, task)
            content = json.dumps(artifacts, allow_nan=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/active-artifacts" and self.workspace_root is not None:
            content = json.dumps(
                get_active_catalog(self.workspace_root),
                allow_nan=False,
            ).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/regression-runs" and self.workspace_root is not None:
            content = json.dumps(
                list_regression_runs(self.workspace_root),
                allow_nan=False,
            ).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path in {"/api/replay", "/api/scenario/nasa-ims-2nd-test"}:
            content, content_type = self.payload, "application/json; charset=utf-8"
        elif self.path == "/api/scenarios" and self.scenario_descriptors is not None:
            if self.scenario_lock is None:
                descriptors = self.scenario_descriptors
            else:
                with self.scenario_lock:
                    descriptors = list(self.scenario_descriptors)
            content = json.dumps(descriptors, allow_nan=False).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path == "/api/scenarios" and self.scenarios is not None:
            content, content_type = self.scenarios, "application/json; charset=utf-8"
        elif self.path == "/api/config" and self.workspace_root is not None:
            content = json.dumps(
                {"workspace_root": str(self.workspace_root)}, allow_nan=False
            ).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        elif self.path.startswith("/api/scenario/"):
            scenario_id = self.path.removeprefix("/api/scenario/")
            if scenario_id not in self.scenario_payloads:
                self.send_error(404)
                return
            content, content_type = (
                self.scenario_payloads[scenario_id],
                "application/json; charset=utf-8",
            )
        elif self.path == "/plotly.min.js":
            content, content_type = get_plotlyjs().encode("utf-8"), "text/javascript; charset=utf-8"
        elif self.path in files:
            filename, content_type = files[self.path]
            try:
                content = (WEB_DIR / filename).read_bytes()
            except OSError as error:
                self.log_error("Cannot read dashboard asset %s: %s", filename, error)
                self.send_error(500, "Dashboard asset unavailable")
                return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        if self.path not in {
            TEMPORAL_CSV_IMPORT_PATH,
            TABULAR_CSV_IMPORT_PATH,
            "/api/train/tabular",
            "/api/train/regression",
            "/api/evaluate/regression-test",
            "/api/artifacts/activate",
            "/api/artifacts/rollback",
            "/api/infer/batch",
            "/api/import/offline/start",
            "/api/import/offline/publish",
            "/api/import/offline/cancel",
            "/api/rights/evidence",
            "/api/train/offline",
            "/api/evaluate/offline-test",
            "/api/models/reimport",
        }:
            self.send_error(404)
            return
        if self.workspace_root is None or self.scenario_descriptors is None:
            self._send_json(503, {"error": "CSV import is not configured on this server."})
            return
        if self.path in {
            "/api/train/tabular",
            "/api/train/regression",
            "/api/evaluate/regression-test",
            "/api/artifacts/activate",
            "/api/artifacts/rollback",
            "/api/import/offline/start",
            "/api/import/offline/publish",
            "/api/import/offline/cancel",
            "/api/rights/evidence",
            "/api/train/offline",
            "/api/evaluate/offline-test",
        }:
            if self.headers.get("Transfer-Encoding") is not None:
                self._send_json(400, {"error": "Chunked JSON uploads are not supported."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "A valid Content-Length header is required."})
                return
            if content_length <= 0:
                self._send_json(400, {"error": "The JSON upload is empty."})
                return
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "Content-Type must be application/json."})
                return
            try:
                request_document = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                self._send_json(400, {"error": f"Invalid JSON: {error}"})
                return
            if not isinstance(request_document, dict):
                self._send_json(400, {"error": "JSON request must be an object."})
                return
            try:
                if self.path == "/api/train/offline":
                    dataset_id = request_document.get("dataset_id")
                    scenario_id = request_document.get("scenario_id")
                    if not isinstance(dataset_id, str) or not dataset_id:
                        raise ValueError("dataset_id is required")
                    if not isinstance(scenario_id, str) or not scenario_id:
                        raise ValueError("scenario_id is required")
                    result = train_offline_experiment(
                        self.workspace_root,
                        dataset_id,
                        scenario_id,
                    )
                    self._send_json(
                        201,
                        {
                            "run_id": result.run_id,
                            "artifact_id": result.artifact_id,
                            "metrics": result.metrics,
                            "manifest": result.manifest,
                        },
                    )
                elif self.path == "/api/evaluate/offline-test":
                    run_id = request_document.get("run_id")
                    if not isinstance(run_id, str) or not run_id:
                        raise ValueError("run_id is required")
                    result = evaluate_offline_test_set(
                        self.workspace_root,
                        run_id,
                        confirmed=request_document.get("confirm") is True,
                    )
                    self._send_json(
                        200,
                        {
                            "run_id": result.run_id,
                            "artifact_id": result.artifact_id,
                            "metrics": result.metrics,
                            "manifest": result.manifest,
                        },
                    )
                elif self.path == "/api/import/offline/start":
                    case_id = request_document.get("case_id")
                    if not isinstance(case_id, str) or not case_id:
                        raise ValueError("case_id is required")
                    status = prepare_offline_import(
                        self.workspace_root,
                        authorized_root=self.authorized_data_root,
                        case_id=case_id,
                    )
                    self._send_json(201, status)
                elif self.path == "/api/import/offline/publish":
                    import_id = request_document.get("import_id")
                    if not isinstance(import_id, str) or not import_id:
                        raise ValueError("import_id is required")
                    status = publish_offline_import(
                        self.workspace_root,
                        import_id=import_id,
                        confirm=request_document.get("confirm") is True,
                    )
                    self._send_json(200, status)
                elif self.path == "/api/import/offline/cancel":
                    import_id = request_document.get("import_id")
                    if not isinstance(import_id, str) or not import_id:
                        raise ValueError("import_id is required")
                    status = cancel_offline_import(self.workspace_root, import_id)
                    self._send_json(200, status)
                elif self.path == "/api/rights/evidence":
                    record = register_rights_evidence(
                        self.workspace_root,
                        case_id=str(request_document.get("case_id", "")),
                        action=str(request_document.get("action", "")),
                        status=str(request_document.get("status", "")),
                        basis=str(request_document.get("basis", "")),
                        conditions=str(request_document.get("conditions", "")),
                        attribution=str(request_document.get("attribution", "")),
                        source=str(request_document.get("source", "")),
                        confirmation_reason=str(request_document.get("confirmation_reason", "")),
                    )
                    self._send_json(200, record)
                elif self.path in {"/api/train/tabular", "/api/train/regression"}:
                    dataset_id = request_document.get("dataset_id")
                    scenario_id = request_document.get("scenario_id")
                    if not isinstance(dataset_id, str) or not dataset_id:
                        raise ValueError("dataset_id is required")
                    if not isinstance(scenario_id, str) or not scenario_id:
                        raise ValueError("scenario_id is required")
                    dataset = next(
                        (
                            item for item in load_workspace_datasets(self.workspace_root)
                            if item.dataset_id == dataset_id
                        ),
                        None,
                    )
                    if dataset is None:
                        raise ValueError("tabular dataset was not found")
                    if dataset.manifest.get("manifest_version") == "0.4.0":
                        dataset_type = str(dataset.manifest.get("dataset_type", ""))
                        case_id = (
                            "cmapss-fd001"
                            if dataset_type == "cmapss_fd001"
                            else "hydraulic"
                        )
                        rights = check_rights_action(
                            self.workspace_root,
                            case_id=case_id,
                            action="train",
                        )
                        if not rights["allowed"]:
                            raise PermissionError(
                                f"training blocked: {rights['reason']} "
                                f"(rights_evidence_status={rights['rights_evidence_status']})"
                            )
                    if self.path == "/api/train/tabular":
                        result = train_tabular_gradient_boosting(
                            dataset.contract,
                            self.workspace_root,
                            scenario_id,
                        )
                    else:
                        model_name = request_document.get("model_name")
                        if not isinstance(model_name, str):
                            raise ValueError("model_name is required")
                        result = train_regression_model(
                            dataset.contract,
                            self.workspace_root,
                            scenario_id,
                            model_name,
                        )
                    self._send_json(
                        201,
                        {
                            "run_id": result.run_id,
                            "artifact_id": result.artifact_id,
                            "metrics": result.metrics,
                            "manifest": result.manifest,
                        },
                    )
                elif self.path == "/api/artifacts/rollback":
                    scenario_id = request_document.get("scenario_id")
                    task = request_document.get("task")
                    reason = request_document.get("reason")
                    target_type = request_document.get("target_type")
                    if not isinstance(scenario_id, str) or not scenario_id:
                        raise ValueError("scenario_id is required")
                    if not isinstance(task, str) or not isinstance(reason, str):
                        raise ValueError("task and reason are required")
                    if target_type is None:
                        target_type = (
                            "binary_classification"
                            if task == "classification"
                            else "continuous_generic"
                        )
                    if not isinstance(target_type, str):
                        raise ValueError("target_type must be a string")
                    reference = rollback_artifact(
                        self.workspace_root,
                        scenario_id,
                        task,
                        target_type,
                        reason,
                    )
                    self._send_json(200, reference)
                elif self.path == "/api/evaluate/regression-test":
                    run_id = request_document.get("run_id")
                    if not isinstance(run_id, str) or not run_id:
                        raise ValueError("run_id is required")
                    if request_document.get("confirm") is not True:
                        raise ValueError("explicit confirmation is required to evaluate the final test set")
                    result = evaluate_regression_test_set(
                        self.workspace_root,
                        run_id,
                        confirmed=True,
                    )
                    self._send_json(
                        200,
                        {
                            "run_id": result.run_id,
                            "artifact_id": result.artifact_id,
                            "metrics": result.metrics,
                            "manifest": result.manifest,
                        },
                    )
                else:
                    artifact_id = request_document.get("artifact_id")
                    scenario_id = request_document.get("scenario_id")
                    task = request_document.get("task")
                    reason = request_document.get("reason")
                    target_type = request_document.get("target_type")
                    if not isinstance(artifact_id, str) or not isinstance(scenario_id, str):
                        raise ValueError("artifact_id and scenario_id are required")
                    if not isinstance(task, str) or not isinstance(reason, str):
                        raise ValueError("task and reason are required")
                    if target_type is None:
                        target_type = (
                            "binary_classification"
                            if task == "classification"
                            else "continuous_generic"
                        )
                    if not isinstance(target_type, str):
                        raise ValueError("target_type must be a string")
                    reference = activate_artifact(
                        self.workspace_root,
                        artifact_id,
                        scenario_id,
                        task,
                        reason,
                        target_type,
                    )
                    self._send_json(200, reference)
            except TestSetAlreadyConsumed as error:
                self._send_json(409, {"error": str(error)})
            except OfflineTestSetAlreadyConsumed as error:
                self._send_json(409, {"error": str(error)})
            except (
                ValueError,
                RuntimeError,
                OSError,
                MemoryError,
                OverflowError,
                TimeoutError,
                PermissionError,
            ) as error:
                self._send_json(400, {"error": str(error)})
            return
        if self.path == "/api/models/reimport":
            if self.headers.get("Transfer-Encoding") is not None:
                self._send_json(400, {"error": "Chunked package uploads are not supported."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "A valid Content-Length header is required."})
                return
            if content_length <= 0:
                self._send_json(400, {"error": "The package upload is empty."})
                return
            if content_length > 512 * 1024 * 1024:
                self._send_json(413, {"error": "Model package exceeds the 512 MiB limit."})
                return
            if self.headers.get_content_type() not in {"application/zip", "application/octet-stream"}:
                self._send_json(415, {"error": "Content-Type must be application/zip."})
                return
            body = self.rfile.read(content_length)
            try:
                with TemporaryDirectory(prefix="maintora-model-upload-") as directory:
                    package_path = Path(directory) / "package.zip"
                    package_path.write_bytes(body)
                    result = reimport_model_package(self.workspace_root, package_path)
                self._send_json(201, result)
            except (
                ValueError,
                RuntimeError,
                OSError,
                MemoryError,
                TimeoutError,
                PermissionError,
            ) as error:
                self._send_json(400, {"error": str(error)})
            return
        if self.path == "/api/infer/batch":
            if self.headers.get("Transfer-Encoding") is not None:
                self._send_json(400, {"error": "Chunked CSV uploads are not supported."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "A valid Content-Length header is required."})
                return
            if content_length <= 0 or content_length > 10 * 1024 * 1024:
                self._send_json(413, {"error": "CSV upload exceeds the approved limit."})
                return
            if self.headers.get_content_type() != "text/csv":
                self._send_json(415, {"error": "Content-Type must be text/csv."})
                return
            scenario_id = unquote(self.headers.get("X-Scenario-ID", "")).strip()
            task = unquote(self.headers.get("X-Task", "")).strip()
            target_type = unquote(
                self.headers.get("X-Target-Type", "")
            ).strip() or "binary_classification"
            source_name = unquote(self.headers.get("X-Source-Filename", "")).strip()
            source_name = Path(source_name.replace("\\", "/")).name
            if not scenario_id or task not in {"classification", "regression"} or not source_name:
                self._send_json(400, {"error": "Scenario, supported task and source filename are required."})
                return
            body = self.rfile.read(content_length)
            try:
                with TemporaryDirectory(prefix="maintora-batch-upload-") as directory:
                    upload_path = Path(directory) / source_name
                    upload_path.write_bytes(body)
                    result = run_batch_inference(
                        self.workspace_root,
                        scenario_id,
                        task,
                        upload_path,
                        target_type,
                    )
            except (ValueError, OSError, RuntimeError) as error:
                self._send_json(400, {"error": str(error)})
                return
            self._send_json(
                201,
                {
                    "batch_id": result.batch_id,
                    "batch_path": str(result.batch_path),
                    "artifact_id": result.artifact_id,
                    "row_count": result.row_count,
                    "manifest": result.manifest,
                    "preview_rows": result.preview_rows,
                },
            )
            return
        if self.headers.get("Transfer-Encoding") is not None:
            self._send_json(400, {"error": "Chunked CSV uploads are not supported."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "A valid Content-Length header is required."})
            return
        if content_length <= 0:
            self._send_json(400, {"error": "The CSV upload is empty."})
            return
        if content_length > MAX_CSV_BYTES:
            self._send_json(413, {"error": f"CSV exceeds the {MAX_CSV_BYTES}-byte limit."})
            return
        if self.headers.get_content_type() != "text/csv":
            self._send_json(415, {"error": "Content-Type must be text/csv."})
            return

        body = self.rfile.read(content_length)
        if len(body) != content_length:
            self._send_json(400, {"error": "CSV upload ended before Content-Length bytes arrived."})
            return
        try:
            source_name = unquote(self.headers.get("X-Source-Filename", ""))
            source_name = Path(source_name.replace("\\", "/")).name
            if not source_name or Path(source_name).suffix.lower() != ".csv":
                raise ValueError("The uploaded file must have a .csv filename")
            with TemporaryDirectory(prefix="maintora-csv-upload-") as directory:
                upload_path = Path(directory) / source_name
                upload_path.write_bytes(body)
                if self.path == TEMPORAL_CSV_IMPORT_PATH:
                    column_mapping = self._json_header("X-Column-Mapping")
                    scenario = self._json_header("X-Scenario-Metadata")
                    if not isinstance(column_mapping, dict) or not isinstance(scenario, dict):
                        raise ValueError("CSV mapping and scenario metadata must be JSON objects")
                    timezone_convention = unquote(
                        self.headers.get("X-Timezone-Convention", "")
                    ) or None
                    result = import_temporal_csv_to_workspace(
                        upload_path,
                        column_mapping,
                        scenario,
                        self.workspace_root,
                        timezone_convention=timezone_convention,
                    )
                else:
                    profile = self._json_header("X-Tabular-Profile")
                    if not isinstance(profile, dict):
                        raise ValueError("Tabular profile must be a JSON object")
                    result = import_tabular_csv_to_workspace(
                        upload_path,
                        profile,
                        self.workspace_root,
                    )
        except (json.JSONDecodeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return
        except OSError as error:
            self.log_error("Could not import CSV into workspace: %s", error)
            self._send_json(500, {"error": f"CSV could not be saved to the workspace: {error}"})
            return

        if self.path == TEMPORAL_CSV_IMPORT_PATH:
            scenario_id = f"dataset-{result.dataset_id}"
            scenario_record = result.contract["scenario"]
            descriptor = {
                "scenario_id": scenario_id,
                "scenario_name": str(
                    scenario_record.get("scenario_name", scenario_record["scenario_id"])
                ),
                "scenario_type": str(scenario_record["scenario_type"]),
            }
            payload = json.dumps(result.contract, allow_nan=False).encode("utf-8")
            if self.scenario_lock is None:
                self.scenario_payloads[scenario_id] = payload
                self.scenario_descriptors.append(descriptor)
            else:
                with self.scenario_lock:
                    self.scenario_payloads[scenario_id] = payload
                    self.scenario_descriptors.append(descriptor)
            self._send_json(
                201,
                {
                    **descriptor,
                    "dataset_id": result.dataset_id,
                    "asset_count": len(result.contract["assets"]),
                    "observation_count": len(result.contract["observations"]),
                    "rejected_count": result.contract["validation"]["rejected_count"],
                },
            )
        else:
            self._send_json(
                201,
                {
                    "dataset_id": result.dataset_id,
                    "dataset_type": "tabular_training",
                    "row_count": result.contract["row_count"],
                },
            )

    def _json_header(self, name: str) -> object:
        value = self.headers.get(name)
        if not value:
            raise ValueError(f"{name} header is required")
        try:
            return json.loads(unquote(value))
        except json.JSONDecodeError as error:
            raise ValueError(f"{name} must contain URL-encoded JSON") from error

    def _send_json(self, status: int, document: dict[str, object]) -> None:
        content = json.dumps(document, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)


def main() -> None:
    scenario_ids = ("nasa-ims-2nd-test", "synthetic-multi-asset")
    scenario_documents = {
        scenario_id: build_payload(scenario_id)
        for scenario_id in scenario_ids
    }
    scenario_payloads = {
        scenario_id: json.dumps(document, allow_nan=False).encode("utf-8")
        for scenario_id, document in scenario_documents.items()
    }
    payload = scenario_payloads["nasa-ims-2nd-test"]
    scenario_descriptors = [
        {
            "scenario_id": scenario_id,
            "scenario_name": str(document["scenario"]["scenario_name"]),
            "scenario_type": str(document["scenario"]["scenario_type"]),
        }
        for scenario_id, document in scenario_documents.items()
    ]
    workspace_value = os.environ.get(
        "MAINTORA_WORKSPACE", str(Path.home() / ".maintora" / "workspace")
    )
    workspace_root = Path(workspace_value).expanduser().resolve()
    workspace_scenarios, workspace_descriptors = _load_workspace_scenarios(
        workspace_root
    )
    scenario_payloads.update(workspace_scenarios)
    scenario_descriptors.extend(workspace_descriptors)
    server = ThreadingHTTPServer(
        ("127.0.0.1", 8502),
        partial(
            DashboardHandler,
            payload=payload,
            scenario_payloads=scenario_payloads,
            scenario_descriptors=scenario_descriptors,
            workspace_root=workspace_root,
            scenario_lock=threading.Lock(),
        ),
    )
    print("Maintora demo: http://127.0.0.1:8502", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
