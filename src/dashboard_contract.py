"""Validation and normalization for the dataset-neutral dashboard contract."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
from typing import Mapping


_OUTPUT_TYPES = {"score", "label", "flag"}
_CALIBRATION_STATES = {"calibrated", "not_calibrated", "unknown", "not_applicable"}
_SCOPES = {"asset", "scenario"}
_CONTRACT_VERSIONS = {"0.1.0", "0.2.0"}
_CONTRACT_V2_COLLECTIONS = ("assets", "observations", "results", "alerts")


def normalize_dashboard_contract(document: Mapping[str, object]) -> dict[str, object]:
    """Validate a scenario contract and report rejected records without hiding valid siblings."""
    contract_version = document.get("contract_version")
    if not isinstance(contract_version, str) or not contract_version.strip():
        raise ValueError("dashboard contract is missing a valid contract_version")
    if contract_version not in _CONTRACT_VERSIONS:
        raise ValueError(f"unsupported dashboard contract version: {contract_version}")
    if contract_version == "0.2.0":
        missing_collections = [
            key for key in _CONTRACT_V2_COLLECTIONS if key not in document
        ]
        if missing_collections:
            raise ValueError(
                "dashboard contract 0.2.0 is missing required collections: "
                + ", ".join(missing_collections)
            )

    scenario_value = document.get("scenario")
    if not isinstance(scenario_value, dict):
        raise ValueError("dashboard contract is missing a scenario object")
    scenario = dict(scenario_value)
    if not _non_empty_string(scenario.get("scenario_id")):
        raise ValueError("scenario_id must be a non-empty string")
    scenario_type = scenario.get("scenario_type")
    if not isinstance(scenario_type, str) or scenario_type not in {"historical", "simulated"}:
        raise ValueError("scenario_type must be 'historical' or 'simulated'")

    timeline_value = scenario.get("timeline")
    if not isinstance(timeline_value, dict):
        raise ValueError("scenario timeline must be an object")
    timeline = dict(timeline_value)
    timeline_kind = timeline.get("kind")
    if not isinstance(timeline_kind, str) or timeline_kind not in {"global", "none"}:
        raise ValueError("scenario timeline kind must be 'global' or 'none'")
    if contract_version == "0.2.0" and "timestamps" not in timeline:
        raise ValueError("scenario timeline is missing timestamps")
    timestamps_value = timeline.get("timestamps", [])
    if not isinstance(timestamps_value, list) or not all(
        _valid_timestamp(value) for value in timestamps_value
    ):
        raise ValueError("scenario timeline contains an invalid timestamp")
    timestamps = [str(value) for value in timestamps_value]
    if len(set(timestamps)) != len(timestamps):
        raise ValueError("scenario timeline contains duplicate timestamps")
    if timeline_kind == "none" and timestamps:
        raise ValueError("a scenario without a time axis cannot provide timeline timestamps")
    timeline["timestamps"] = timestamps
    scenario["timeline"] = timeline
    timeline_values = set(timestamps)

    rejected: Counter[tuple[str, str]] = Counter()
    notices: Counter[tuple[str, str]] = Counter()
    unsupported_results = 0

    assets: list[dict[str, object]] = []
    asset_ids: set[str] = set()
    for raw_asset in _record_list(document, "assets"):
        asset = _record(raw_asset, "asset", rejected)
        if asset is None:
            continue
        asset_id = asset.get("asset_id")
        if not _non_empty_string(asset_id):
            rejected[("asset", "missing_asset_id")] += 1
            continue
        if asset_id in asset_ids:
            rejected[("asset", "duplicate_asset_id")] += 1
            continue
        asset_ids.add(asset_id)
        asset_name = asset.get("asset_name")
        if asset_name is not None and not isinstance(asset_name, str):
            notices[("asset", "invalid_asset_name")] += 1
            asset.pop("asset_name", None)
        components = asset.get("components", [])
        if not isinstance(components, list) or not all(
            isinstance(component, str) for component in components
        ):
            notices[("asset", "invalid_components")] += 1
            asset.pop("components", None)
        assets.append(asset)

    observations: list[dict[str, object]] = []
    observation_keys: set[tuple[object, ...]] = set()
    for raw_observation in _record_list(document, "observations"):
        observation = _record(raw_observation, "observation", rejected)
        if observation is None:
            continue
        asset_id = observation.get("asset_id")
        signal_name = observation.get("signal_name")
        timestamp = observation.get("timestamp")
        value = observation.get("value")
        reason = _record_scope_error(asset_id, asset_ids)
        if reason is None and not _non_empty_string(signal_name):
            reason = "missing_signal_name"
        if reason is None and timeline_kind == "global" and not _valid_timestamp(timestamp):
            reason = "missing_or_invalid_timestamp"
        if reason is None and timestamp is not None and not _valid_timestamp(timestamp):
            reason = "invalid_timestamp"
        if reason is None and timeline_kind == "global" and timestamp not in timeline_values:
            reason = "timestamp_outside_scenario_timeline"
        if reason is None and not _finite_number(value):
            reason = "missing_or_invalid_value"
        if reason is None and contract_version == "0.2.0":
            for identifier in ("sensor_id", "observation_id"):
                if identifier in observation and not _non_empty_string(observation[identifier]):
                    reason = f"invalid_{identifier}"
                    break
        if reason is not None:
            rejected[("observation", reason)] += 1
            continue
        key: tuple[object, ...] = (asset_id, signal_name, timestamp)
        if contract_version == "0.2.0":
            key += (observation.get("sensor_id"), observation.get("observation_id"))
        if key in observation_keys:
            rejected[("observation", "duplicate_observation")] += 1
            continue
        observation_keys.add(key)
        unit = observation.get("unit")
        if unit is not None and not isinstance(unit, str):
            notices[("observation", "invalid_unit")] += 1
            observation.pop("unit", None)
        quality_status = observation.get("quality_status")
        if quality_status is None:
            observation["quality_status"] = "unknown"
        elif not isinstance(quality_status, str):
            notices[("observation", "invalid_quality_status")] += 1
            observation["quality_status"] = "unknown"
        observation["value"] = float(value)
        observations.append(observation)

    results: list[dict[str, object]] = []
    result_ids: set[str] = set()
    for raw_result in _record_list(document, "results"):
        result = _record(raw_result, "result", rejected)
        if result is None:
            continue
        result_id = result.get("result_id")
        if result_id is not None and not _non_empty_string(result_id):
            rejected[("result", "invalid_result_id")] += 1
            continue
        if result_id is not None and result_id in result_ids:
            rejected[("result", "duplicate_result_id")] += 1
            continue
        output_type = result.get("output_type")
        output = result.get("output")
        scope = result.get("scope")
        asset_id = result.get("asset_id")
        timestamp = result.get("timestamp")
        reason = _scope_error(scope, asset_id, asset_ids)
        if reason is None and not _non_empty_string(output_type):
            reason = "missing_output_type"
        if reason is None and "output" not in result:
            reason = "missing_output"
        if reason is None and timestamp is not None and not _valid_timestamp(timestamp):
            reason = "invalid_timestamp"
        if reason is None and timestamp is not None and timeline_kind == "global" and timestamp not in timeline_values:
            reason = "timestamp_outside_scenario_timeline"
        if reason is None and scope == "asset" and timeline_kind == "global" and timestamp is None:
            reason = "missing_timestamp"
        if reason is None and output_type == "score" and not _finite_number(output):
            reason = "invalid_score"
        if reason is None and output_type == "label" and not _non_empty_string(output):
            reason = "invalid_label"
        if reason is None and output_type == "flag" and not isinstance(output, bool):
            reason = "invalid_flag"
        if reason is not None:
            rejected[("result", reason)] += 1
            continue

        supported = isinstance(output_type, str) and output_type in _OUTPUT_TYPES
        if not supported:
            unsupported_results += 1
            result["supported"] = False
            result["output"] = None
        else:
            result["supported"] = True
            if output_type == "score":
                result["output"] = float(output)
            calibration_status = result.get("calibration_status")
            if output_type in {"label", "flag"}:
                if calibration_status is not None and calibration_status != "not_applicable":
                    notices[("result", "calibration_not_applicable")] += 1
                result["calibration_status"] = "not_applicable"
            elif calibration_status is None:
                result["calibration_status"] = "unknown"
            elif not isinstance(calibration_status, str) or calibration_status not in _CALIBRATION_STATES - {"not_applicable"}:
                notices[("result", "invalid_calibration_status")] += 1
                result["calibration_status"] = "unknown"
            if (
                result["calibration_status"] == "calibrated"
                and not _non_empty_string(result.get("calibration_reference"))
            ):
                notices[("result", "missing_calibration_reference")] += 1
                result["calibration_status"] = "unknown"
        if result_id is not None:
            result_ids.add(result_id)
        results.append(result)

    alerts: list[dict[str, object]] = []
    alert_ids: set[str] = set()
    for raw_alert in _record_list(document, "alerts"):
        alert = _record(raw_alert, "alert", rejected)
        if alert is None:
            continue
        alert_id = alert.get("alert_id")
        scope = alert.get("scope")
        asset_id = alert.get("asset_id")
        timestamp = alert.get("timestamp")
        reason = _scope_error(scope, asset_id, asset_ids)
        if reason is None and not _non_empty_string(alert_id):
            reason = "missing_alert_id"
        if reason is None and alert_id in alert_ids:
            reason = "duplicate_alert_id"
        if reason is None and not _non_empty_string(alert.get("alert_type")):
            reason = "missing_alert_type"
        if reason is None and not _non_empty_string(alert.get("criterion")):
            reason = "missing_criterion"
        if reason is None and timeline_kind == "global" and not _valid_timestamp(timestamp):
            reason = "missing_or_invalid_timestamp"
        if reason is None and timestamp is not None and not _valid_timestamp(timestamp):
            reason = "invalid_timestamp"
        if reason is None and timeline_kind == "global" and timestamp not in timeline_values:
            reason = "timestamp_outside_scenario_timeline"
        if reason is not None:
            rejected[("alert", reason)] += 1
            continue
        source_result_id = alert.get("source_result_id")
        if source_result_id is not None and (
            not isinstance(source_result_id, str) or source_result_id not in result_ids
        ):
            alert["source_result_unavailable"] = True
            notices[("alert", "source_result_unavailable")] += 1
        if alert_id is not None:
            alert_ids.add(alert_id)
        alerts.append(alert)

    normalized = dict(document)
    normalized["scenario"] = scenario
    normalized["assets"] = assets
    normalized["observations"] = observations
    normalized["results"] = results
    normalized["alerts"] = alerts
    normalized["validation"] = {
        "rejected_count": sum(rejected.values()),
        "rejected_by_reason": _counts_as_records(rejected),
        "notice_count": sum(notices.values()),
        "notices": _counts_as_records(notices),
        "unsupported_results_count": unsupported_results,
    }
    return normalized


def _record_list(document: Mapping[str, object], key: str) -> list[object]:
    records = document.get(key, [])
    if not isinstance(records, list):
        raise ValueError(f"{key} must be a list")
    return records


def _record(
    value: object,
    record_type: str,
    rejected: Counter[tuple[str, str]],
) -> dict[str, object] | None:
    if not isinstance(value, dict):
        rejected[(record_type, "invalid_record")] += 1
        return None
    return dict(value)


def _record_scope_error(asset_id: object, asset_ids: set[str]) -> str | None:
    if not _non_empty_string(asset_id):
        return "missing_asset_id"
    if asset_id not in asset_ids:
        return "unknown_asset_id"
    return None


def _scope_error(scope: object, asset_id: object, asset_ids: set[str]) -> str | None:
    if not isinstance(scope, str) or scope not in _SCOPES:
        return "missing_or_invalid_scope"
    if scope == "asset":
        return _record_scope_error(asset_id, asset_ids)
    if asset_id is not None:
        return "scenario_scope_must_not_have_asset_id"
    return None


def _non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_number(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _valid_timestamp(value: object) -> bool:
    if not isinstance(value, str) or not value:
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _counts_as_records(counts: Counter[tuple[str, str]]) -> list[dict[str, object]]:
    return [
        {"record_type": record_type, "reason": reason, "count": count}
        for (record_type, reason), count in sorted(counts.items())
    ]
