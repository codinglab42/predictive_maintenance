"""File-based dataset persistence for the local application workspace."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import uuid

from src.csv_import import (
    MAX_CSV_BYTES,
    import_tabular_training_csv,
    import_temporal_observations_csv,
    validate_regression_profile,
    validate_tabular_training_profile,
)
from src.dashboard_contract import normalize_dashboard_contract


@dataclass(frozen=True)
class DatasetImportResult:
    dataset_id: str
    dataset_path: Path
    contract: dict[str, object]
    manifest: dict[str, object]


def import_temporal_csv_to_workspace(
    source_path: Path,
    column_mapping: dict[str, str],
    scenario: dict[str, object],
    workspace_root: Path,
    *,
    timezone_convention: str | None = None,
) -> DatasetImportResult:
    """Validate a temporal CSV and persist its source, contract, and checksums."""
    try:
        source_size = source_path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect source CSV {source_path}: {error}") from error
    if source_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV file exceeds the {MAX_CSV_BYTES}-byte limit")
    if not source_path.is_file():
        raise ValueError(f"source CSV is not a regular file: {source_path}")

    source_digest_before = _sha256_file(source_path)
    contract = import_temporal_observations_csv(
        source_path,
        column_mapping,
        scenario,
        timezone_convention=timezone_convention,
    )

    dataset_id = uuid.uuid4().hex
    datasets_root = workspace_root / "datasets"
    datasets_root.mkdir(parents=True, exist_ok=True)
    dataset_path = datasets_root / dataset_id

    with TemporaryDirectory(prefix=f".{dataset_id}-", dir=datasets_root) as staging_name:
        staging_path = Path(staging_name)
        source_directory = staging_path / "source"
        source_directory.mkdir()
        stored_source = source_directory / source_path.name
        _copy_and_verify_source(source_path, stored_source, source_digest_before)

        contract_path = staging_path / "contract.json"
        contract_path.write_text(
            json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        manifest: dict[str, object] = {
            "manifest_version": contract["contract_version"],
            "dataset_id": dataset_id,
            "dataset_type": "temporal_observations",
            "contract_version": contract["contract_version"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_files": [
                {
                    "path": f"source/{stored_source.name}",
                    "size_bytes": stored_source.stat().st_size,
                    "sha256": source_digest_before,
                }
            ],
            "contract_file": "contract.json",
            "contract_sha256": _sha256_file(contract_path),
            "column_mapping": dict(column_mapping),
        }
        (staging_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if dataset_path.exists():
            raise FileExistsError(f"dataset ID already exists: {dataset_id}")
        os.replace(staging_path, dataset_path)

    return DatasetImportResult(dataset_id, dataset_path, contract, manifest)


def import_tabular_csv_to_workspace(
    source_path: Path,
    profile: dict[str, object],
    workspace_root: Path,
) -> DatasetImportResult:
    """Validate a tabular training CSV and persist it with its versioned profile."""
    try:
        source_size = source_path.stat().st_size
    except OSError as error:
        raise OSError(f"could not inspect source CSV {source_path}: {error}") from error
    if source_size > MAX_CSV_BYTES:
        raise ValueError(f"CSV file exceeds the {MAX_CSV_BYTES}-byte limit")
    if not source_path.is_file():
        raise ValueError(f"source CSV is not a regular file: {source_path}")

    source_digest_before = _sha256_file(source_path)
    contract = import_tabular_training_csv(source_path, profile)

    dataset_id = uuid.uuid4().hex
    datasets_root = workspace_root / "datasets"
    datasets_root.mkdir(parents=True, exist_ok=True)
    dataset_path = datasets_root / dataset_id

    with TemporaryDirectory(prefix=f".{dataset_id}-", dir=datasets_root) as staging_name:
        staging_path = Path(staging_name)
        source_directory = staging_path / "source"
        source_directory.mkdir()
        stored_source = source_directory / source_path.name
        _copy_and_verify_source(source_path, stored_source, source_digest_before)

        contract_path = staging_path / "contract.json"
        contract_path.write_text(
            json.dumps(contract, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        manifest: dict[str, object] = {
            "manifest_version": contract["contract_version"],
            "dataset_id": dataset_id,
            "dataset_type": "tabular_training",
            "contract_version": contract["contract_version"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_files": [
                {
                    "path": f"source/{stored_source.name}",
                    "size_bytes": stored_source.stat().st_size,
                    "sha256": source_digest_before,
                }
            ],
            "contract_file": "contract.json",
            "contract_sha256": _sha256_file(contract_path),
            "profile": contract["profile"],
        }
        (staging_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if dataset_path.exists():
            raise FileExistsError(f"dataset ID already exists: {dataset_id}")
        os.replace(staging_path, dataset_path)

    return DatasetImportResult(dataset_id, dataset_path, contract, manifest)


def load_workspace_datasets(workspace_root: Path) -> list[DatasetImportResult]:
    """Load persisted temporal datasets after verifying their manifest checksums."""
    datasets_root = workspace_root / "datasets"
    if not datasets_root.exists():
        return []
    if not datasets_root.is_dir():
        raise ValueError(f"workspace datasets path is not a directory: {datasets_root}")

    datasets = []
    for dataset_path in sorted(datasets_root.iterdir()):
        if dataset_path.name.startswith("."):
            continue
        if not dataset_path.is_dir():
            raise ValueError(f"unexpected file in workspace datasets: {dataset_path}")
        manifest_path = dataset_path / "manifest.json"
        try:
            initial_manifest = (
                json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists()
                else None
            )
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read persisted dataset manifest {manifest_path}: {error}") from error
        if isinstance(initial_manifest, dict) and initial_manifest.get("manifest_version") == "0.4.0":
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(f"could not read persisted 0.4.0 dataset {dataset_path}: {error}") from error
            if not isinstance(manifest, dict):
                raise ValueError(f"persisted 0.4.0 dataset manifest must be an object: {manifest_path}")
            if (
                manifest.get("dataset_id") != dataset_path.name
                or manifest.get("contract_version") != "0.4.0"
                or manifest.get("contract_file") != "records.jsonl"
                or manifest.get("import_status") != "completed"
            ):
                raise ValueError(f"unsupported or inconsistent 0.4.0 dataset manifest: {manifest_path}")
            records_path = dataset_path / "records.jsonl"
            if not records_path.is_file():
                raise ValueError(f"0.4.0 dataset records are missing: {records_path}")
            expected_contract_digest = manifest.get("contract_sha256")
            if not isinstance(expected_contract_digest, str) or (
                _sha256_file(records_path) != expected_contract_digest
            ):
                raise ValueError(f"dataset records checksum mismatch: {records_path}")
            record_count = 0
            try:
                with records_path.open("r", encoding="utf-8") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            raise ValueError("0.4.0 JSON Lines record must be an object")
                        record_count += 1
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(f"could not read persisted 0.4.0 records {records_path}: {error}") from error
            if manifest.get("record_count") != record_count:
                raise ValueError(f"0.4.0 dataset record count mismatch: {records_path}")
            if manifest.get("dataset_type") not in {"cmapss_fd001", "hydraulic"}:
                raise ValueError(f"unsupported 0.4.0 dataset type: {manifest_path}")
            datasets.append(
                DatasetImportResult(
                    str(manifest["dataset_id"]),
                    dataset_path,
                    {
                        "dataset_type": manifest["dataset_type"],
                        "contract_version": "0.4.0",
                        "row_count": record_count,
                    },
                    manifest,
                )
            )
            continue
        contract_path = dataset_path / "contract.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"could not read persisted dataset {dataset_path}: {error}") from error
        if not isinstance(manifest, dict) or not isinstance(contract, dict):
            raise ValueError(f"persisted dataset metadata must be JSON objects: {dataset_path}")
        dataset_type = manifest.get("dataset_type")
        if (
            manifest.get("manifest_version") not in {"0.2.0", "0.3.0"}
            or dataset_type not in {"temporal_observations", "tabular_training"}
            or manifest.get("dataset_id") != dataset_path.name
            or manifest.get("contract_file") != "contract.json"
        ):
            raise ValueError(f"unsupported or inconsistent dataset manifest: {manifest_path}")
        expected_contract_digest = manifest.get("contract_sha256")
        if not isinstance(expected_contract_digest, str) or (
            _sha256_file(contract_path) != expected_contract_digest
        ):
            raise ValueError(f"dataset contract checksum mismatch: {contract_path}")
        if manifest.get("contract_version") != contract.get("contract_version"):
            raise ValueError(f"dataset contract version mismatch: {contract_path}")
        if dataset_type == "temporal_observations":
            try:
                normalize_dashboard_contract(contract)
            except ValueError as error:
                raise ValueError(f"persisted dataset contract is invalid: {contract_path}: {error}") from error
        elif (
            contract.get("contract_version") not in {"0.2.0", "0.3.0"}
            or contract.get("dataset_type") != "tabular_training"
            or not isinstance(contract.get("profile"), dict)
            or not isinstance(contract.get("rows"), list)
        ):
            raise ValueError(f"persisted tabular dataset contract is invalid: {contract_path}")
        else:
            profile = contract["profile"]
            try:
                if profile.get("task") == "regression":
                    validate_regression_profile(profile)
                else:
                    validate_tabular_training_profile(profile)
            except ValueError as error:
                raise ValueError(
                    f"persisted tabular profile is invalid: {contract_path}: {error}"
                ) from error
            if manifest.get("profile") != contract["profile"]:
                raise ValueError(f"dataset profile mismatch: {manifest_path}")

        source_files = manifest.get("source_files")
        if not isinstance(source_files, list) or not source_files:
            raise ValueError(f"dataset manifest has no source files: {manifest_path}")
        for source_entry in source_files:
            if not isinstance(source_entry, dict):
                raise ValueError(f"invalid source-file entry in {manifest_path}")
            relative_path = source_entry.get("path")
            if not isinstance(relative_path, str):
                raise ValueError(f"invalid source path in {manifest_path}")
            relative_source = Path(relative_path)
            if relative_source.is_absolute() or relative_source.parts[:1] != ("source",):
                raise ValueError(f"source file path escapes dataset directory: {relative_path}")
            source_path = dataset_path / relative_source
            try:
                source_path.resolve().relative_to(dataset_path.resolve())
            except ValueError as error:
                raise ValueError(f"source file path escapes dataset directory: {relative_path}") from error
            expected_size = source_entry.get("size_bytes")
            expected_digest = source_entry.get("sha256")
            if (
                not isinstance(expected_size, int)
                or isinstance(expected_size, bool)
                or not isinstance(expected_digest, str)
                or not source_path.is_file()
                or source_path.stat().st_size != expected_size
                or _sha256_file(source_path) != expected_digest
            ):
                raise ValueError(f"dataset source checksum mismatch: {source_path}")
        datasets.append(
            DatasetImportResult(
                str(manifest["dataset_id"]),
                dataset_path,
                contract,
                manifest,
            )
        )
    return datasets


def _copy_and_verify_source(source_path: Path, destination: Path, expected_digest: str) -> None:
    digest = hashlib.sha256()
    with source_path.open("rb") as source, destination.open("xb") as target:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            target.write(chunk)
    if digest.hexdigest() != expected_digest:
        raise ValueError("source CSV changed during import; dataset was not persisted")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
