from __future__ import annotations

import json
import subprocess
import sys
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from web_server import DashboardHandler


class DashboardServerTests(unittest.TestCase):
    def test_server_import_does_not_require_streamlit(self) -> None:
        code = """
import builtins
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "streamlit" or name.startswith("streamlit."):
        raise ModuleNotFoundError("streamlit is not installed")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import web_server
import scripts.dashboard
"""
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

    def test_serves_replay_and_only_known_assets(self) -> None:
        payload = json.dumps({"threshold": 0.9, "series": []}).encode()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(DashboardHandler, payload=payload)
        )
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        root = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(f"{root}/api/replay") as response:
                self.assertEqual(json.load(response)["threshold"], 0.9)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
            for path, content_type in (
                ("/", "text/html"),
                ("/api.js", "text/javascript"),
                ("/app.js", "text/javascript"),
                ("/style.css", "text/css"),
                ("/plotly.min.js", "text/javascript"),
            ):
                with urlopen(f"{root}{path}") as response:
                    self.assertTrue(response.headers["Content-Type"].startswith(content_type))
                    self.assertGreater(len(response.read()), 0)
            with self.assertRaises(HTTPError) as error:
                urlopen(f"{root}/backend.py")
            self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_imports_tabular_training_csv_profile(self) -> None:
        with TemporaryDirectory() as directory:
            workspace_root = Path(directory) / "workspace"
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                partial(
                    DashboardHandler,
                    payload=b"{}",
                    workspace_root=workspace_root,
                    scenario_descriptors=[],
                    scenario_payloads={},
                    scenario_lock=threading.Lock(),
                ),
            )
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            root = f"http://127.0.0.1:{server.server_port}"
            profile = {
                "profile_version": "0.2.0",
                "task": "classification",
                "feature_columns": ["temperature", "vibration"],
                "target_column": "failure",
                "class_mapping": {"0": 0, "1": 1},
                "group_column": "asset",
                "time_column": None,
                "excluded_columns": [],
                "missing_values": "reject",
                "label_nature": "synthetic",
                "split": {
                    "strategy": "grouped_by_asset",
                    "seed": 42,
                    "train_fraction": 0.6,
                    "validation_fraction": 0.2,
                    "test_fraction": 0.2,
                },
            }
            headers = {
                "Content-Type": "text/csv; charset=utf-8",
                "X-Source-Filename": quote("training.csv", safe=""),
                "X-Tabular-Profile": quote(json.dumps(profile), safe=""),
            }
            request = Request(
                f"{root}/api/import/tabular-csv",
                data=(
                    "temperature,vibration,asset,failure\n"
                    "20.5,0.3,A,0\n"
                    "21.0,0.8,B,1\n"
                ).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urlopen(request) as response:
                    self.assertEqual(response.status, 201)
                    imported = json.load(response)
                self.assertEqual(imported["dataset_type"], "tabular_training")
                self.assertEqual(imported["row_count"], 2)
            finally:
                server.shutdown()
                thread.join()
                server.server_close()

    def test_imports_and_trains_synthetic_regression_profile(self) -> None:
        with TemporaryDirectory() as directory:
            workspace_root = Path(directory) / "workspace"
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                partial(
                    DashboardHandler,
                    payload=b"{}",
                    workspace_root=workspace_root,
                    scenario_descriptors=[],
                    scenario_payloads={},
                    scenario_lock=threading.Lock(),
                ),
            )
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            root = f"http://127.0.0.1:{server.server_port}"
            profile = {
                "profile_version": "0.3.0",
                "task": "regression",
                "target_type": "rul",
                "feature_columns": ["cycle", "temperature"],
                "target_column": "rul",
                "group_column": "asset",
                "time_column": "time",
                "event_time_column": "event_time",
                "excluded_columns": [],
                "missing_values": "reject",
                "label_nature": "synthetic",
                "horizon": {"unit": "cycles", "event": "failure"},
                "rul_derivation": "provided",
                "rul_tolerance": {"type": "absolute", "value": 0.0, "unit": "cycles"},
                "censored_policy": "exclude_with_count",
                "negative_rul_policy": "reject_file",
                "rul_cap": None,
                "split": {
                    "strategy": "grouped_by_asset",
                    "seed": 42,
                    "train_fraction": 0.6,
                    "validation_fraction": 0.2,
                    "test_fraction": 0.2,
                },
            }
            headers = {
                "Content-Type": "text/csv; charset=utf-8",
                "X-Source-Filename": quote("rul.csv", safe=""),
                "X-Tabular-Profile": quote(json.dumps(profile), safe=""),
            }
            csv_content = (
                "cycle,temperature,asset,time,rul\n"
                "1,20,A,2026-01-01T00:00:00Z,10\n"
                "2,21,A,2026-01-02T00:00:00Z,9\n"
                "3,22,B,2026-01-03T00:00:00Z,8\n"
                "4,23,B,2026-01-04T00:00:00Z,7\n"
                "5,24,C,2026-01-05T00:00:00Z,6\n"
                "6,25,C,2026-01-06T00:00:00Z,5\n"
                "7,26,D,2026-01-07T00:00:00Z,4\n"
                "8,27,D,2026-01-08T00:00:00Z,3\n"
                "9,28,E,2026-01-09T00:00:00Z,2\n"
                "10,29,E,2026-01-10T00:00:00Z,1\n"
                "11,30,F,2026-01-11T00:00:00Z,0\n"
                "12,31,F,2026-01-12T00:00:00Z,0\n"
            ).encode("utf-8")
            import_request = Request(
                f"{root}/api/import/tabular-csv",
                data=csv_content,
                headers=headers,
                method="POST",
            )
            try:
                with urlopen(import_request) as response:
                    imported = json.load(response)
                self.assertEqual(imported["dataset_type"], "tabular_training")

                train_request = Request(
                    f"{root}/api/train/regression",
                    data=json.dumps({
                        "dataset_id": imported["dataset_id"],
                        "scenario_id": "synthetic-rul",
                        "model_name": "constant",
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(train_request) as response:
                    trained = json.load(response)
                self.assertEqual(trained["manifest"]["target_type"], "rul")
                self.assertEqual(trained["manifest"]["test_set_status"], "consumed")
            finally:
                server.shutdown()
                thread.join()
                server.server_close()

    def test_serves_registered_scenarios_and_rejects_unknown_scenario_ids(self) -> None:
        primary_payload = json.dumps({"scenario": {"scenario_id": "ims"}}).encode()
        synthetic_payload = json.dumps({"scenario": {"scenario_id": "synthetic"}}).encode()
        scenario_list = json.dumps(
            [{"scenario_id": "ims"}, {"scenario_id": "synthetic"}]
        ).encode()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            partial(
                DashboardHandler,
                payload=primary_payload,
                scenario_payloads={"synthetic-multi-asset": synthetic_payload},
                scenarios=scenario_list,
            ),
        )
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        root = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(f"{root}/api/scenarios") as response:
                self.assertEqual(len(json.load(response)), 2)
            with urlopen(f"{root}/api/scenario/synthetic-multi-asset") as response:
                self.assertEqual(json.load(response)["scenario"]["scenario_id"], "synthetic")
            with self.assertRaises(HTTPError) as error:
                urlopen(f"{root}/api/scenario/not-registered")
            self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_imports_temporal_csv_and_exposes_it_as_a_scenario(self) -> None:
        with TemporaryDirectory() as directory:
            workspace_root = Path(directory) / "workspace"
            scenario_payloads: dict[str, bytes] = {}
            scenario_descriptors: list[dict[str, str]] = []
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                partial(
                    DashboardHandler,
                    payload=b"{}",
                    scenario_payloads=scenario_payloads,
                    scenario_descriptors=scenario_descriptors,
                    workspace_root=workspace_root,
                    scenario_lock=threading.Lock(),
                ),
            )
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            root = f"http://127.0.0.1:{server.server_port}"
            csv_content = (
                "asset,time,signal,value\n"
                "UNIT-01,2026-01-15T10:00:00Z,temperature,20.5\n"
            ).encode("utf-8")
            headers = {
                "Content-Type": "text/csv; charset=utf-8",
                "X-Source-Filename": quote("observations.csv", safe=""),
                "X-Column-Mapping": quote(
                    json.dumps(
                        {
                            "asset_id": "asset",
                            "timestamp": "time",
                            "signal_name": "signal",
                            "value": "value",
                        }
                    ),
                    safe="",
                ),
                "X-Scenario-Metadata": quote(
                    json.dumps(
                        {
                            "scenario_id": "uploaded-observations",
                            "scenario_name": "Uploaded observations",
                            "scenario_type": "historical",
                        }
                    ),
                    safe="",
                ),
            }
            request = Request(
                f"{root}/api/import/temporal-csv",
                data=csv_content,
                headers=headers,
                method="POST",
            )
            try:
                with urlopen(request) as response:
                    self.assertEqual(response.status, 201)
                    imported = json.load(response)
                self.assertEqual(imported["asset_count"], 1)
                self.assertEqual(imported["observation_count"], 1)

                with urlopen(f"{root}/api/scenarios") as response:
                    scenarios = json.load(response)
                self.assertIn(imported["scenario_id"], [
                    scenario["scenario_id"] for scenario in scenarios
                ])
                with urlopen(
                    f"{root}/api/scenario/{imported['scenario_id']}"
                ) as response:
                    contract = json.load(response)
                self.assertEqual(
                    contract["scenario"]["scenario_id"], "uploaded-observations"
                )
                self.assertEqual(len(contract["observations"]), 1)
            finally:
                server.shutdown()
                thread.join()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
