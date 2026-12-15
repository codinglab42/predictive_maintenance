#!/usr/bin/env python3
"""Serve the local, browser-driven IMS demonstration."""

from __future__ import annotations

import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from plotly.offline import get_plotlyjs

from backend import build_dashboard_contract, load_dashboard_data
from src.dashboard_contract import normalize_dashboard_contract


WEB_DIR = Path(__file__).resolve().parent / "web"
SYNTHETIC_SCENARIO_PATH = Path(__file__).resolve().parent / "data/samples/dashboard-synthetic.json"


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
        **kwargs,
    ):
        self.payload = payload
        self.scenario_payloads = scenario_payloads or {}
        self.scenarios = scenarios
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
        }
        if self.path in {"/api/replay", "/api/scenario/nasa-ims-2nd-test"}:
            content, content_type = self.payload, "application/json; charset=utf-8"
        elif self.path == "/api/scenarios" and self.scenarios is not None:
            content, content_type = self.scenarios, "application/json; charset=utf-8"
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
    scenarios = json.dumps(
        [
            {
                "scenario_id": scenario_id,
                "scenario_name": document["scenario"]["scenario_name"],
                "scenario_type": document["scenario"]["scenario_type"],
            }
            for scenario_id, document in scenario_documents.items()
        ],
        allow_nan=False,
    ).encode("utf-8")
    server = ThreadingHTTPServer(
        ("127.0.0.1", 8502),
        partial(
            DashboardHandler,
            payload=payload,
            scenario_payloads=scenario_payloads,
            scenarios=scenarios,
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
