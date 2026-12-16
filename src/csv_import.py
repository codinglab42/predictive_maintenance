"""Explicit, bounded CSV adapters for the application data contract."""

from __future__ import annotations

import csv
from datetime import datetime
import math
from pathlib import Path
from typing import Mapping

from src.dashboard_contract import normalize_dashboard_contract


MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_CSV_DATA_ROWS = 100_000
_TEMPORAL_FIELDS = {
    "asset_id",
    "timestamp",
    "signal_name",
    "value",
    "sensor_id",
    "observation_id",
    "unit",
    "quality_status",
}
_REQUIRED_TEMPORAL_FIELDS = {"asset_id", "timestamp", "signal_name", "value"}
_OPTIONAL_TEMPORAL_FIELDS = ("sensor_id", "observation_id", "unit", "quality_status")


def import_temporal_observations_csv(
    path: Path,
    column_mapping: Mapping[str, str],
    scenario: Mapping[str, object],
    *,
    timezone_convention: str | None = None,
) -> dict[str, object]:
    """Convert explicitly mapped observation rows into dashboard contract 0.2.0."""
    mapping = _validate_mapping(column_mapping)
    if not isinstance(scenario, Mapping):
        raise ValueError("scenario metadata must be a mapping")
    scenario_id = scenario.get("scenario_id")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("scenario metadata requires a non-empty scenario_id")
    scenario_type = scenario.get("scenario_type")
    if not isinstance(scenario_type, str) or scenario_type not in {"historical", "simulated"}:
        raise ValueError("scenario metadata requires scenario_type 'historical' or 'simulated'")
    if timezone_convention is not None and (
        not isinstance(timezone_convention, str) or not timezone_convention.strip()
    ):
        raise ValueError("timezone_convention must be non-empty when provided")

    try:
        file_size = path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect CSV file {path}: {error}") from error
    if file_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV file exceeds the {MAX_CSV_BYTES}-byte limit")

    assets: list[dict[str, str]] = []
    asset_ids: set[str] = set()
    observations: list[dict[str, object]] = []
    timestamps: list[str] = []
    timestamp_set: set[str] = set()

    try:
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.reader(source)
            try:
                header = next(reader)
            except StopIteration as error:
                raise ValueError("CSV file is empty; a header row is required") from error
            if not header or any(not name for name in header):
                raise ValueError("CSV header contains an empty column name")
            if len(set(header)) != len(header):
                raise ValueError("CSV header contains duplicate column names")

            missing_columns = set(mapping.values()) - set(header)
            if missing_columns:
                raise ValueError(
                    "CSV is missing mapped columns: " + ", ".join(sorted(missing_columns))
                )
            column_indices = {
                field: header.index(column_name)
                for field, column_name in mapping.items()
            }

            row_count = 0
            for line_number, row in enumerate(reader, start=2):
                if not row:
                    continue
                row_count += 1
                if row_count > MAX_CSV_DATA_ROWS:
                    raise ValueError(
                        f"CSV exceeds the {MAX_CSV_DATA_ROWS}-row data limit"
                    )
                if len(row) != len(header):
                    raise ValueError(
                        f"CSV line {line_number} has {len(row)} fields; expected {len(header)}"
                    )

                values = {
                    field: row[index]
                    for field, index in column_indices.items()
                }
                asset_id = values["asset_id"]
                signal_name = values["signal_name"]
                if not asset_id.strip():
                    raise ValueError(f"CSV line {line_number} has an empty asset_id")
                if not signal_name.strip():
                    raise ValueError(f"CSV line {line_number} has an empty signal_name")

                timestamp_value = values["timestamp"]
                try:
                    if "T" not in timestamp_value and " " not in timestamp_value:
                        raise ValueError("timestamp must include a time component")
                    parsed_timestamp = datetime.fromisoformat(
                        timestamp_value.replace("Z", "+00:00")
                    )
                except ValueError as error:
                    raise ValueError(
                        f"CSV line {line_number} has an invalid ISO 8601 timestamp: {error}"
                    ) from error
                if parsed_timestamp.utcoffset() is None and timezone_convention is None:
                    raise ValueError(
                        f"CSV line {line_number} has a timezone-naive timestamp "
                        "without a declared timezone_convention"
                    )

                try:
                    numeric_value = float(values["value"])
                except ValueError as error:
                    raise ValueError(
                        f"CSV line {line_number} has a non-numeric observation value"
                    ) from error
                if not math.isfinite(numeric_value):
                    raise ValueError(
                        f"CSV line {line_number} has a non-finite observation value"
                    )

                if asset_id not in asset_ids:
                    asset_ids.add(asset_id)
                    assets.append({"asset_id": asset_id})

                timestamp = parsed_timestamp.isoformat()
                if timestamp not in timestamp_set:
                    timestamp_set.add(timestamp)
                    timestamps.append(timestamp)
                observation: dict[str, object] = {
                    "asset_id": asset_id,
                    "timestamp": timestamp,
                    "signal_name": signal_name,
                    "value": numeric_value,
                }
                for field in _OPTIONAL_TEMPORAL_FIELDS:
                    optional_value = values.get(field)
                    if optional_value:
                        observation[field] = optional_value
                observations.append(observation)
    except UnicodeDecodeError as error:
        raise ValueError(f"CSV file is not valid UTF-8: {path}") from error
    except csv.Error as error:
        raise ValueError(f"invalid CSV syntax in {path}: {error}") from error
    except OSError as error:
        raise OSError(f"could not read CSV file {path}: {error}") from error

    if not observations:
        raise ValueError("CSV contains no observation rows")

    scenario_record = dict(scenario)
    if timezone_convention is not None:
        scenario_record["timestamp_timezone_convention"] = timezone_convention
    scenario_record["timeline"] = {"kind": "global", "timestamps": timestamps}
    document: dict[str, object] = {
        "contract_version": "0.2.0",
        "scenario": scenario_record,
        "assets": assets,
        "observations": observations,
        "results": [],
        "alerts": [],
    }
    return normalize_dashboard_contract(document)


def _validate_mapping(column_mapping: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(column_mapping, Mapping):
        raise ValueError("column_mapping must be a mapping of logical fields to CSV columns")
    mapping = dict(column_mapping)
    if any(not isinstance(field, str) for field in mapping):
        raise ValueError("logical mapping fields must be strings")
    unknown_fields = set(mapping) - _TEMPORAL_FIELDS
    if unknown_fields:
        raise ValueError(
            "unsupported temporal mapping fields: " + ", ".join(sorted(unknown_fields))
        )
    missing_fields = _REQUIRED_TEMPORAL_FIELDS - set(mapping)
    if missing_fields:
        raise ValueError(
            "temporal mapping is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )
    if any(not isinstance(column, str) or not column for column in mapping.values()):
        raise ValueError("mapped CSV column names must be non-empty strings")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("each logical field must map to a distinct CSV column")
    return mapping
