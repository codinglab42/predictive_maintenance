"""Offline adapters for the 0.4.0 C-MAPSS and Hydraulic case studies."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import shutil
import tempfile
import time
import uuid

from src.rights_evidence import check_rights_action


MAX_OFFLINE_RSS_BYTES = 512 * 1024 * 1024
MAX_OFFLINE_SPACE_BYTES = 2 * 1024 * 1024 * 1024
MAX_OFFLINE_SECONDS = 30 * 60

HYDRAULIC_SENSORS = (
    "PS1",
    "PS2",
    "PS3",
    "PS4",
    "PS5",
    "PS6",
    "EPS1",
    "FS1",
    "FS2",
    "TS1",
    "TS2",
    "TS3",
    "TS4",
    "VS1",
)

CASE_CATALOG = {
    "cmapss-fd001": {
        "case_id": "cmapss-fd001",
        "dataset_type": "cmapss_fd001",
        "task": "regression",
        "target_type": "rul",
        "label_nature": "synthetic",
        "validation_status": "exploratory",
        "source_files": ("train_FD001.txt",),
    },
    "hydraulic": {
        "case_id": "hydraulic",
        "dataset_type": "hydraulic",
        "task": "classification",
        "target_type": "binary_classification",
        "label_nature": "observed",
        "validation_status": "exploratory",
        "source_files": ("profile.txt", *(f"{sensor}.txt" for sensor in HYDRAULIC_SENSORS)),
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_output(path: Path) -> str:
    return _sha256_file(path)


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.sys.platform == "darwin":
        return int(usage)
    return int(usage * 1024)


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )


def _safe_source_files(
    authorized_root: Path,
    case_id: str,
) -> list[Path]:
    if case_id not in CASE_CATALOG:
        raise ValueError(f"unsupported offline adapter case: {case_id}")
    try:
        root = authorized_root.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"authorized data folder is unavailable: {authorized_root}") from error
    if not root.is_dir():
        raise ValueError("authorized data folder is not a directory")

    expected = CASE_CATALOG[case_id]["source_files"]
    root_candidates = (
        root / "cmapss",
        root / "hydraulic",
        root,
    )
    selected_root = next(
        (
            candidate
            for candidate in root_candidates
            if candidate.is_dir()
            and all((candidate / name).is_file() for name in expected)
        ),
        None,
    )
    if selected_root is None:
        raise ValueError("required source files are missing from the authorized folder")

    files: list[Path] = []
    for name in expected:
        path = selected_root / str(name)
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as error:
            raise ValueError(f"source file is outside the authorized folder: {name}") from error
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"source file is not a regular non-symbolic-link file: {name}")
        files.append(path)
    return files


def list_case_catalog(workspace_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for case_id, case in CASE_CATALOG.items():
        rights = check_rights_action(
            workspace_root,
            case_id=case_id,
            action="import_experiment",
        )
        records.append(
            {
                **case,
                "source_files": list(case["source_files"]),
                "rights_evidence_status": rights["rights_evidence_status"],
            }
        )
    return records


def prepare_offline_import(
    workspace_root: Path,
    *,
    authorized_root: Path,
    case_id: str,
) -> dict[str, object]:
    rights = check_rights_action(
        workspace_root,
        case_id=case_id,
        action="import_experiment",
    )
    if not rights["allowed"]:
        raise PermissionError(
            f"offline import blocked: {rights['reason']} "
            f"(rights_evidence_status={rights['rights_evidence_status']})"
        )

    source_files = _safe_source_files(authorized_root, case_id)
    import_id = uuid.uuid4().hex
    import_root = workspace_root / ".offline-imports" / import_id
    output_root = import_root / "output"
    output_root.mkdir(parents=True)

    started = time.monotonic()
    try:
        if case_id == "cmapss-fd001":
            records, feature_columns, task_contract = _process_cmapss(source_files[0], output_root)
        else:
            records, feature_columns, task_contract = _process_hydraulic(source_files, output_root)

        elapsed = time.monotonic() - started
        if elapsed > MAX_OFFLINE_SECONDS:
            raise TimeoutError("offline import exceeded the 30-minute processing budget")
        if _rss_bytes() > MAX_OFFLINE_RSS_BYTES:
            raise MemoryError("offline import exceeded the 512 MiB RSS budget")
        if _directory_size(output_root) > MAX_OFFLINE_SPACE_BYTES:
            raise OverflowError("offline import exceeded the 2 GiB temporary output budget")

        jsonl_path = output_root / "records.jsonl"
        jsonl_digest = _sha256_output(jsonl_path)
        source_entries = []
        for source in source_files:
            source_entries.append(
                {
                    "role": "source",
                    "path": source.name,
                    "size_bytes": source.stat().st_size,
                    "sha256": _sha256_file(source),
                }
            )

        manifest = {
            "manifest_version": "0.4.0",
            "schema_version": "1.0.0",
            "dataset_id": uuid.uuid4().hex,
            "dataset_type": CASE_CATALOG[case_id]["dataset_type"],
            "contract_version": "0.4.0",
            "contract_file": "records.jsonl",
            "contract_sha256": jsonl_digest,
            "created_at_utc": _utc_now(),
            "source_files": source_entries,
            "quality_status": "valid",
            "import_status": "pending",
            "rights_evidence_status": rights["rights_evidence_status"],
            "extract_metadata": task_contract,
            "budget_usage": {
                "rss_bytes": _rss_bytes(),
                "output_bytes": _directory_size(output_root),
                "elapsed_seconds": elapsed,
            },
            "feature_columns": feature_columns,
            "record_count": records,
        }
        (output_root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        status = {
            "import_id": import_id,
            "dataset_id": manifest["dataset_id"],
            "case_id": case_id,
            "import_status": "pending",
            "created_at_utc": manifest["created_at_utc"],
            "manifest": manifest,
            "source_verification": [
                {
                    "path": str(source),
                    "size_bytes": source.stat().st_size,
                    "sha256": _sha256_file(source),
                }
                for source in source_files
            ],
        }
        (import_root / "status.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return status
    except Exception:
        shutil.rmtree(import_root, ignore_errors=True)
        raise


def publish_offline_import(
    workspace_root: Path,
    *,
    import_id: str,
    confirm: bool,
) -> dict[str, object]:
    if confirm is not True:
        raise ValueError("explicit confirmation is required to publish the offline import")
    import_root = workspace_root / ".offline-imports" / import_id
    status_path = import_root / "status.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"offline import was not found or is invalid: {import_id}") from error
    if not isinstance(status, dict) or status.get("import_status") != "pending":
        raise ValueError("offline import is not pending publication")

    output_root = import_root / "output"
    manifest_path = output_root / "manifest.json"
    records_path = output_root / "records.jsonl"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"offline import output manifest is invalid: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError("offline import output manifest must be a JSON object")
    if _sha256_output(records_path) != manifest.get("contract_sha256"):
        raise ValueError("offline import output checksum mismatch")

    current_rights = check_rights_action(
        workspace_root,
        case_id=str(status["case_id"]),
        action="import_experiment",
    )
    if not current_rights["allowed"]:
        raise PermissionError(
            f"offline import blocked during publication: {current_rights['reason']}"
        )
    source_verification = status.get("source_verification")
    if not isinstance(source_verification, list):
        raise ValueError("offline import has no source verification metadata")
    for source_entry in source_verification:
        if not isinstance(source_entry, dict):
            raise ValueError("offline import source verification is invalid")
        source_path = Path(str(source_entry.get("path", "")))
        if not source_path.is_file() or source_path.is_symlink():
            status["import_status"] = "interrupted"
            status_path.write_text(
                json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            raise InterruptedError("source file changed or is no longer a regular file")
        if source_path.stat().st_size != source_entry.get("size_bytes"):
            status["import_status"] = "interrupted"
            status_path.write_text(
                json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            raise InterruptedError("source file size changed during offline import")
        if _sha256_file(source_path) != source_entry.get("sha256"):
            status["import_status"] = "interrupted"
            status_path.write_text(
                json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            raise InterruptedError("source file changed during offline import")

    datasets_root = workspace_root / "datasets"
    datasets_root.mkdir(parents=True, exist_ok=True)
    dataset_id = str(status["dataset_id"])
    dataset_path = datasets_root / dataset_id
    if dataset_path.exists():
        raise FileExistsError(f"dataset ID already exists: {dataset_id}")

    manifest["import_status"] = "completed"
    manifest["rights_evidence_status"] = current_rights["rights_evidence_status"]
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(output_root, dataset_path)
    status["import_status"] = "completed"
    status["manifest"] = manifest
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return status


def cancel_offline_import(workspace_root: Path, import_id: str) -> dict[str, object]:
    import_root = workspace_root / ".offline-imports" / import_id
    status_path = import_root / "status.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"offline import was not found or is invalid: {import_id}") from error
    status["import_status"] = "cancelled"
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(import_root / "output", ignore_errors=True)
    return status


def load_offline_import_statuses(workspace_root: Path) -> list[dict[str, object]]:
    imports_root = workspace_root / ".offline-imports"
    if not imports_root.exists():
        return []
    statuses: list[dict[str, object]] = []
    for import_root in sorted(imports_root.iterdir()):
        if not import_root.is_dir():
            continue
        status_path = import_root / "status.json"
        if not status_path.exists():
            continue
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read offline import status {import_root.name}: {error}") from error
        if not isinstance(status, dict):
            raise ValueError(f"offline import status is invalid: {import_root.name}")
        statuses.append(status)
    return statuses


def _process_cmapss(
    source_path: Path,
    output_root: Path,
) -> tuple[int, list[str], dict[str, object]]:
    engine_cycles: dict[int, list[tuple[int, int, list[float]]]] = {}
    with source_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 26:
                raise ValueError(
                    f"C-MAPSS FD001 line {line_number} has {len(fields)} values; expected 26"
                )
            try:
                values = [float(field) for field in fields]
            except ValueError as error:
                raise ValueError(f"C-MAPSS FD001 line {line_number} contains a non-numeric value") from error
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"C-MAPSS FD001 line {line_number} contains a non-finite value")
            engine = int(values[0])
            cycle = int(values[1])
            if values[0] != engine or values[1] != cycle or engine <= 0 or cycle < 0:
                raise ValueError(f"C-MAPSS FD001 line {line_number} has an invalid engine or cycle")
            engine_cycles.setdefault(engine, []).append((line_number, cycle, values))

    if set(engine_cycles) != set(range(1, 101)):
        raise ValueError("C-MAPSS FD001 must contain engines 1 through 100")

    engine_ids = [str(engine) for engine in sorted(engine_cycles)]
    shuffled = list(engine_ids)
    random.Random(42).shuffle(shuffled)
    split_by_asset = {
        asset: "train"
        for asset in shuffled[:60]
    }
    split_by_asset.update({asset: "validation" for asset in shuffled[60:80]})
    split_by_asset.update({asset: "test" for asset in shuffled[80:]})

    feature_columns = [
        "setting_1",
        "setting_2",
        "setting_3",
        *(f"sensor_{index}" for index in range(1, 22)),
    ]
    records = 0
    records_path = output_root / "records.jsonl"
    with records_path.open("x", encoding="utf-8", newline="\n") as stream:
        for engine in sorted(engine_cycles):
            trajectory = sorted(engine_cycles[engine], key=lambda item: item[1])
            cycles = [cycle for _, cycle, _ in trajectory]
            if cycles != list(range(cycles[0], cycles[-1] + 1)):
                raise ValueError(f"C-MAPSS FD001 engine {engine} cycles are not consecutive")
            terminal_cycle = cycles[-1]
            for line_number, cycle, values in trajectory:
                if cycle == terminal_cycle:
                    continue
                rul = terminal_cycle - cycle
                record = {
                    "record_id": f"train_FD001.txt:{line_number}",
                    "values": {
                        feature: value
                        for feature, value in zip(feature_columns, [*values[2:5], *values[5:26]])
                    },
                    "asset_id": str(engine),
                    "axis": {"name": "cycle", "unit": "cycles", "value": cycle},
                    "target": rul,
                    "split": split_by_asset[str(engine)],
                }
                stream.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                )
                records += 1

    contract = {
        "asset": "engine",
        "range": "all FD001 training engines; terminal cycle excluded",
        "selection_rule": "ordered engine split 60/20/20 with seed 42; RUL = terminal_cycle - current_cycle",
        "row_count": 20531,
        "included_row_count": records,
        "excluded_row_count": 100,
        "hash": _sha256_file(source_path),
    }
    if records != 20531:
        raise ValueError(
            f"C-MAPSS FD001 produced {records} samples; expected 20531"
        )
    return records, feature_columns, contract


def _process_hydraulic(
    source_files: list[Path],
    output_root: Path,
) -> tuple[int, list[str], dict[str, object]]:
    source_by_name = {path.name: path for path in source_files}
    profile_path = source_by_name["profile.txt"]
    profile: list[tuple[int, int, int, int, int]] = []
    with profile_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(
                    f"Hydraulic profile line {line_number} has {len(fields)} values; expected 5"
                )
            try:
                row = tuple(int(field) for field in fields)
            except ValueError as error:
                raise ValueError(
                    f"Hydraulic profile line {line_number} contains a non-integer value"
                ) from error
            profile.append(row)
    if len(profile) != 2205:
        raise ValueError(f"Hydraulic profile must contain 2205 cycles; found {len(profile)}")

    split_by_cycle: dict[int, str] = {}
    train_end = int(round(2205 * 0.60))
    validation_end = int(round(2205 * 0.80))
    for line_number in range(1, 2206):
        if line_number <= train_end:
            split_by_cycle[line_number] = "train"
        elif line_number <= validation_end:
            split_by_cycle[line_number] = "validation"
        else:
            split_by_cycle[line_number] = "test"

    feature_columns = [
        f"{sensor}_{stat}"
        for sensor in HYDRAULIC_SENSORS
        for stat in ("mean", "std", "min", "max")
    ]
    records = 0
    records_path = output_root / "records.jsonl"
    sensor_streams = {
        sensor: source_by_name[f"{sensor}.txt"].open("r", encoding="utf-8")
        for sensor in HYDRAULIC_SENSORS
    }
    try:
        with records_path.open("x", encoding="utf-8", newline="\n") as stream:
            for line_number, row in enumerate(profile, start=1):
                sensor_lines = {}
                for sensor in HYDRAULIC_SENSORS:
                    sensor_line = sensor_streams[sensor].readline()
                    if not sensor_line:
                        raise ValueError(
                            f"Hydraulic sensor {sensor} has no cycle {line_number}"
                        )
                    sensor_lines[sensor] = sensor_line

                stable = row[4]
                if stable != 0:
                    continue
                accumulator_pressure = row[3]
                target = 0 if accumulator_pressure == 130 else 1
                if accumulator_pressure not in {90, 100, 115, 130}:
                    raise ValueError(
                        f"Hydraulic profile line {line_number} has unsupported accumulator pressure"
                    )

                feature_values: list[float] = []
                for sensor in HYDRAULIC_SENSORS:
                    fields = sensor_lines[sensor].strip().split()
                    try:
                        samples = [float(field) for field in fields]
                    except ValueError as error:
                        raise ValueError(
                            f"Hydraulic sensor {sensor} cycle {line_number} contains a non-numeric value"
                        ) from error
                    if not samples or not all(math.isfinite(value) for value in samples):
                        raise ValueError(
                            f"Hydraulic sensor {sensor} cycle {line_number} contains missing or non-finite values"
                        )
                    mean = sum(samples) / len(samples)
                    variance = sum((value - mean) ** 2 for value in samples) / len(samples)
                    feature_values.extend(
                        [mean, math.sqrt(variance), min(samples), max(samples)]
                    )

                record = {
                    "record_id": f"profile.txt:{line_number}",
                    "values": {
                        **{
                            feature: value
                            for feature, value in zip(feature_columns, feature_values)
                        },
                        "accumulator_pressure": accumulator_pressure,
                    },
                    "asset_id": "hydraulic-test-rig",
                    "axis": {"name": "cycle", "unit": "cycles", "value": line_number},
                    "target": target,
                    "split": split_by_cycle[line_number],
                }
                stream.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                )
                records += 1
    finally:
        for sensor_stream in sensor_streams.values():
            sensor_stream.close()

    if records != 1449:
        raise ValueError(f"Hydraulic produced {records} stable cycles; expected 1449")
    contract = {
        "asset": "hydraulic-test-rig",
        "range": "stable cycles in 2205-cycle profile",
        "selection_rule": "three consecutive blocks 60/20/20 before stable-cycle exclusion",
        "row_count": 2205,
        "included_row_count": records,
        "excluded_row_count": 2205 - records,
        "hash": _sha256_file(profile_path),
    }
    return records, feature_columns, contract
