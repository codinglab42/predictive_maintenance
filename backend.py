"""Data access and report generation for the StoneCut PdM dashboard."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
from typing import Literal

from src.dashboard_data import IMSBearingSeries, load_ims_dashboard_data
from src.dashboard_contract import normalize_dashboard_contract


SHARED_ROOT = Path("/mnt/shared/ai-devel/predictive-maintenance/processed")
LEGACY_SHARED_ROOT = Path("/mnt/shared/predictive-maintenance/processed")
if not SHARED_ROOT.is_dir() and LEGACY_SHARED_ROOT.is_dir():
    SHARED_ROOT = LEGACY_SHARED_ROOT
DEFAULT_FEATURES_PATH = SHARED_ROOT / "ims_test_features.npz"
DEFAULT_PREDICTIONS_PATH = SHARED_ROOT / "ims_test_predictions.csv"
DEFAULT_METRICS_PATH = SHARED_ROOT / "ims_test_metrics.json"

BEARING_ORDER = tuple(f"2nd_test_bearing_{index}" for index in range(1, 5))
COMPONENT_NAMES = {
    "2nd_test_bearing_1": "Main blade spindle (front)",
    "2nd_test_bearing_2": "Main blade spindle (rear)",
    "2nd_test_bearing_3": "Drive flywheel",
    "2nd_test_bearing_4": "Gearmotor transfer shaft",
}

MachineStatus = Literal["operational", "prealarm", "critical"]


@dataclass(frozen=True)
class DashboardData:
    series_by_bearing: dict[str, IMSBearingSeries]
    model_metrics: dict[str, dict[str, object]]
    selected_threshold: float
    active_model: str
    model_thresholds: dict[str, float]


@dataclass(frozen=True)
class BearingReading:
    bearing_id: str
    timestamp: str
    probability: float
    health_index: float
    rms: float
    kurtosis: float
    label: int
    status: MachineStatus


def load_dashboard_data() -> DashboardData:
    return _load_dashboard_data(
        DEFAULT_FEATURES_PATH,
        DEFAULT_PREDICTIONS_PATH,
        DEFAULT_METRICS_PATH,
    )


def _load_dashboard_data(
    features_path: Path,
    predictions_path: Path,
    metrics_path: Path,
) -> DashboardData:
    try:
        metrics_document = json.loads(metrics_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid model metrics JSON: {metrics_path}") from error
    models = metrics_document.get("models")
    if not isinstance(models, dict):
        raise ValueError(f"Model metrics are missing from {metrics_path}.")
    try:
        active_model = str(metrics_document.get("active_model", "neural_network_cpp"))
        selected_threshold = float(metrics_document["threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Selected alarm threshold is missing from {metrics_path}.") from error
    if not math.isfinite(selected_threshold) or not 0.0 <= selected_threshold <= 1.0:
        raise ValueError(f"Selected alarm threshold is invalid in {metrics_path}.")
    thresholds_document = metrics_document.get("thresholds_by_model")
    if isinstance(thresholds_document, dict):
        try:
            model_thresholds = {
                str(model_id): float(threshold)
                for model_id, threshold in thresholds_document.items()
            }
        except (TypeError, ValueError) as error:
            raise ValueError(f"Model alarm thresholds are invalid in {metrics_path}.") from error
    else:
        model_thresholds = {active_model: selected_threshold}
    if active_model not in model_thresholds or not math.isclose(
        model_thresholds[active_model], selected_threshold, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(f"Active model threshold is inconsistent in {metrics_path}.")
    if any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in model_thresholds.values()
    ):
        raise ValueError(f"Model alarm thresholds are invalid in {metrics_path}.")

    series_by_bearing = load_ims_dashboard_data(
        features_path,
        predictions_path,
        active_model=active_model,
    )
    probability_values = {
        float(probability)
        for series in series_by_bearing.values()
        for probabilities in series.probabilities_by_model.values()
        for probability in probabilities
    }
    if len(probability_values) <= 2:
        raise ValueError(
            "IMS predictions contain class-like scores; continuous sigmoid probabilities are required."
        )
    if set(series_by_bearing) != set(BEARING_ORDER):
        raise ValueError(
            "The IMS 2nd_test dashboard requires exactly four bearings "
            "named bearing_1 through bearing_4."
        )

    sample_counts = {series.timestamps.size for series in series_by_bearing.values()}
    if len(sample_counts) != 1:
        raise ValueError("IMS bearing sequences do not have matching sample counts.")
    reference_timestamps = series_by_bearing[BEARING_ORDER[0]].timestamps
    for bearing_id in BEARING_ORDER[1:]:
        if not (series_by_bearing[bearing_id].timestamps == reference_timestamps).all():
            raise ValueError("IMS bearing timestamps are not aligned across acquisition files.")
    for series in series_by_bearing.values():
        if series.alert_thresholds != model_thresholds:
            raise ValueError("Prediction CSV and metrics JSON use different model thresholds.")

    model_metrics: dict[str, dict[str, object]] = {}
    for model_key in sorted(model_thresholds):
        model = models.get(model_key)
        if not isinstance(model, dict):
            raise ValueError(f"Metrics for {model_key} are missing from {metrics_path}.")
        values: dict[str, float] = {}
        for metric_name in ("precision", "recall", "f1_score"):
            try:
                value = float(model[metric_name])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid {metric_name} metric for {model_key}."
                ) from error
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid {metric_name} metric for {model_key}.")
            values[metric_name] = value
        for metric_name in (
            "display_name",
            "training_seconds",
            "inference_seconds",
            "first_alarm_bearing_1_file",
            "healthy_false_alarm_episodes",
            "false_alarm_episodes_by_bearing",
        ):
            if metric_name in model:
                values[metric_name] = model[metric_name]
        model_metrics[model_key] = values

    if set(model_metrics) != set(model_thresholds):
        raise ValueError(f"Model metrics and thresholds differ in {metrics_path}.")
    return DashboardData(
        series_by_bearing,
        model_metrics,
        selected_threshold,
        active_model,
        model_thresholds,
    )


def classify_probability(probability: float, threshold: float) -> MachineStatus:
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError("Failure probability must be finite and in [0, 1].")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Alarm threshold must be finite and in [0, 1].")
    if probability > threshold:
        return "critical"
    if probability >= 0.45:
        return "prealarm"
    return "operational"


def readings_at_position(
    series_by_bearing: dict[str, IMSBearingSeries],
    position: int,
    threshold: float,
) -> tuple[BearingReading, ...]:
    readings = []
    for bearing_id in BEARING_ORDER:
        series = series_by_bearing[bearing_id]
        if not 0 <= position < series.timestamps.size:
            raise IndexError("Replay position is outside the IMS acquisition range.")
        probability = float(series.probabilities[position])
        readings.append(
            BearingReading(
                bearing_id=bearing_id,
                timestamp=str(series.timestamps[position]),
                probability=probability,
                health_index=(1.0 - probability) * 100.0,
                rms=float(series.rms[position]),
                kurtosis=float(series.kurtosis[position]),
                label=int(series.labels[position]),
                status=classify_probability(probability, threshold),
            )
        )
    return tuple(readings)


def build_maintenance_reports(
    readings: tuple[BearingReading, ...],
    threshold: float,
) -> tuple[str | None, str | None]:
    critical_readings = tuple(
        reading for reading in readings if reading.status == "critical"
    )
    if not critical_readings:
        return None, None

    csv_buffer = io.StringIO(newline="")
    columns = (
        "timestamp",
        "bearing_id",
        "component",
        "failure_probability",
        "health_index_percent",
        "rms",
        "kurtosis",
        "label",
        "alarm_threshold",
        "recommended_action",
    )
    writer = csv.DictWriter(csv_buffer, fieldnames=columns)
    writer.writeheader()
    report_lines = [
        "STONECUT PREDICTIVE MAINTENANCE — INSPECTION ORDER",
        f"Acquisition: {critical_readings[0].timestamp}",
        f"Failure alarm threshold: {threshold:.3f}",
        "",
    ]
    for reading in critical_readings:
        component = COMPONENT_NAMES[reading.bearing_id]
        writer.writerow(
            {
                "timestamp": reading.timestamp,
                "bearing_id": reading.bearing_id,
                "component": component,
                "failure_probability": f"{reading.probability:.6f}",
                "health_index_percent": f"{reading.health_index:.2f}",
                "rms": f"{reading.rms:.6f}",
                "kurtosis": f"{reading.kurtosis:.6f}",
                "label": reading.label,
                "alarm_threshold": f"{threshold:.3f}",
                "recommended_action": "Inspect; replacement requires human assessment",
            }
        )
        report_lines.extend(
            (
                f"Component: {component} ({reading.bearing_id})",
                f"Failure probability: {reading.probability:.1%}",
                f"Health index: {reading.health_index:.1f}%",
                f"RMS: {reading.rms:.5f} | Kurtosis: {reading.kurtosis:.5f}",
                "Action: inspect; replacement requires human assessment.",
                "",
            )
        )

    report_lines.append(
        "Benchmark scores are retrospective and are not calibrated for autonomous maintenance decisions."
    )
    return csv_buffer.getvalue(), "\n".join(report_lines)


def build_dashboard_contract(data: DashboardData) -> dict[str, object]:
    """Adapt the IMS replay into the dataset-neutral dashboard contract."""
    first_series = data.series_by_bearing[BEARING_ORDER[0]]
    timestamps = [str(timestamp) for timestamp in first_series.timestamps]
    assets = [
        {"asset_id": asset_id, "asset_name": asset_id}
        for asset_id in BEARING_ORDER
    ]
    observations: list[dict[str, object]] = []
    results: list[dict[str, object]] = []

    for asset_id in BEARING_ORDER:
        series = data.series_by_bearing[asset_id]
        for position, timestamp in enumerate(timestamps):
            observations.extend(
                (
                    {
                        "asset_id": asset_id,
                        "signal_name": "rms",
                        "value": float(series.rms[position]),
                        "timestamp": timestamp,
                    },
                    {
                        "asset_id": asset_id,
                        "signal_name": "kurtosis",
                        "value": float(series.kurtosis[position]),
                        "timestamp": timestamp,
                    },
                )
            )
            results.append(
                {
                    "result_id": f"ims-label:{asset_id}:{position}",
                    "scope": "asset",
                    "asset_id": asset_id,
                    "timestamp": timestamp,
                    "output_type": "label",
                    "output": str(int(series.labels[position])),
                    "origin": "IMS proxy label",
                }
            )
            for model_id, scores in series.probabilities_by_model.items():
                results.append(
                    {
                        "result_id": f"ims-score:{asset_id}:{model_id}:{position}",
                        "scope": "asset",
                        "asset_id": asset_id,
                        "timestamp": timestamp,
                        "output_type": "score",
                        "output": float(scores[position]),
                        "origin": "Precomputed IMS model output",
                        "model_id": model_id,
                        "calibration_status": "not_calibrated",
                    }
                )

    document: dict[str, object] = {
        "contract_version": "0.1.0",
        "scenario": {
            "scenario_id": "nasa-ims-2nd-test",
            "scenario_type": "historical",
            "scenario_name": "NASA IMS 2nd_test",
            "scenario_origin": "NASA IMS bearing dataset",
            "limitations": [
                "Scores are not calibrated.",
                "Labels are proxy labels, not observed failure times.",
                "Results are exploratory and do not establish industrial validation.",
            ],
            "timeline": {"kind": "global", "timestamps": timestamps},
        },
        "assets": assets,
        "observations": observations,
        "results": results,
        "alerts": [],
        "controls": {
            "active_model": data.active_model,
            "model_options": [
                {
                    "model_id": model_id,
                    "display_name": metrics.get("display_name", model_id),
                }
                for model_id, metrics in data.model_metrics.items()
            ],
            "thresholds_by_model": data.model_thresholds,
            "threshold_range": {
                "minimum": 0.5,
                "maximum": 0.999,
                "step": 0.001,
            },
            "score_alarm_rule": {
                "rolling_window": 5,
                "confirmation_count": 3,
                "intermediate_threshold": 0.45,
            },
        },
        "diagnostics": {
            "context": (
                "IMS 2nd_test: precision, recall and F1 use proxy labels and "
                "the selected threshold; inference time is measured on the test inputs. "
                "Training time is measured on the training data. "
                "Threshold selection is exploratory, not an independent test."
            ),
            "models": data.model_metrics,
        },
    }
    return normalize_dashboard_contract(document)
