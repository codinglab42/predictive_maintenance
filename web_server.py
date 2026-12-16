#!/usr/bin/env python3
"""Serve the local, browser-driven IMS demonstration."""

from __future__ import annotations

import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from urllib.parse import unquote

from plotly.offline import get_plotlyjs

from backend import build_dashboard_contract, load_dashboard_data
from src.dashboard_contract import normalize_dashboard_contract
from src.csv_import import MAX_CSV_BYTES
from src.local_workspace import import_temporal_csv_to_workspace, load_workspace_datasets


WEB_DIR = Path(__file__).resolve().parent / "web"
SYNTHETIC_SCENARIO_PATH = Path(__file__).resolve().parent / "data/samples/dashboard-synthetic.json"
TEMPORAL_CSV_IMPORT_PATH = "/api/import/temporal-csv"


def build_payload(scenario_id: str = "nasa-ims-2nd-test") -> dict[str, object]:
    if scenario_id == "nasa-ims-2nd-test":
        return build_dashboard_contract(load_dashboard_data())
    if scenario_id == "synthetic-multi-asset":
        scenario_document = json.loads(SYNTHETIC_SCENARIO_PATH.read_text(encoding="utf-8"))
        if not isinstance(scenario_document, dict):
            raise ValueError("Synthetic dashboard scenario must be a JSON object.")
        return normalize_dashboard_contract(scenario_document)
    raise ValueError(f"Unknown dashboard scenario: {scenario_id}")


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
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
        }
        if self.path in {"/api/replay", "/api/scenario/nasa-ims-2nd-test"}:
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
        if self.path != TEMPORAL_CSV_IMPORT_PATH:
            self.send_error(404)
            return
        if self.workspace_root is None or self.scenario_descriptors is None:
            self._send_json(503, {"error": "CSV import is not configured on this server."})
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
            column_mapping = self._json_header("X-Column-Mapping")
            scenario = self._json_header("X-Scenario-Metadata")
            if not isinstance(column_mapping, dict) or not isinstance(scenario, dict):
                raise ValueError("CSV mapping and scenario metadata must be JSON objects")
            source_name = unquote(self.headers.get("X-Source-Filename", ""))
            source_name = Path(source_name.replace("\\", "/")).name
            if not source_name or Path(source_name).suffix.lower() != ".csv":
                raise ValueError("The uploaded file must have a .csv filename")
            timezone_convention = unquote(
                self.headers.get("X-Timezone-Convention", "")
            ) or None
            with TemporaryDirectory(prefix="maintora-csv-upload-") as directory:
                upload_path = Path(directory) / source_name
                upload_path.write_bytes(body)
                result = import_temporal_csv_to_workspace(
                    upload_path,
                    column_mapping,
                    scenario,
                    self.workspace_root,
                    timezone_convention=timezone_convention,
                )
        except (json.JSONDecodeError, ValueError) as error:
            self._send_json(400, {"error": str(error)})
            return
        except OSError as error:
            self.log_error("Could not import CSV into workspace: %s", error)
            self._send_json(500, {"error": f"CSV could not be saved to the workspace: {error}"})
            return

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
    for imported in load_workspace_datasets(workspace_root):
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
