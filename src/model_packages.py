"""Verified export and reimport of 0.4.0 model packages."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
import uuid
import zipfile

from src.rights_evidence import check_rights_action


MAX_ZIP_BYTES = 512 * 1024 * 1024
MAX_EXTRACTED_BYTES = 2 * 1024 * 1024 * 1024
MAX_ENTRIES = 1000
MAX_RSS_BYTES = 512 * 1024 * 1024
MAX_DURATION_SECONDS = 30 * 60


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_model_package(workspace_root: Path, artifact_id: str) -> Path:
    artifact_path = workspace_root / "artifacts" / artifact_id
    manifest_path = artifact_path / "manifest.json"
    model_path = artifact_path / "model.bin"
    if not artifact_path.is_dir() or not manifest_path.is_file() or not model_path.is_file():
        raise ValueError("model artifact is missing or incomplete")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read artifact manifest: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != "0.4.0":
        raise ValueError("artifact is not a supported 0.4.0 package")
    if manifest.get("artifact_id") != artifact_id:
        raise ValueError("artifact manifest ID mismatch")
    if _sha256_file(model_path) != manifest.get("model_sha256"):
        raise ValueError("artifact model checksum mismatch")

    case_id = manifest.get("case_id")
    if isinstance(case_id, str):
        rights = check_rights_action(
            workspace_root,
            case_id=case_id,
            action="export_model",
        )
        if not rights["allowed"]:
            raise PermissionError(
                f"model export blocked: {rights['reason']} "
                f"(rights_evidence_status={rights['rights_evidence_status']})"
            )

    exports_root = workspace_root / "exports"
    exports_root.mkdir(parents=True, exist_ok=True)
    package_path = exports_root / f"{artifact_id}.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.write(manifest_path, "manifest.json")
        package.write(model_path, "model.bin")
    return package_path


def reimport_model_package(
    workspace_root: Path,
    package_path: Path,
) -> dict[str, object]:
    started = time.monotonic()
    if not package_path.is_file() or package_path.is_symlink():
        raise ValueError("model package is not a regular file")
    package_size = package_path.stat().st_size
    if package_size > MAX_ZIP_BYTES:
        raise ValueError("model package archive exceeds the 512 MiB limit")

    temp_root = workspace_root / ".model-reimport"
    temp_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix="reimport-", dir=temp_root))
    try:
        with zipfile.ZipFile(package_path, "r") as package:
            infos = package.infolist()
            if len(infos) > MAX_ENTRIES:
                raise ValueError("model package contains too many entries")
            names = [info.filename for info in infos]
            if len(set(names)) != len(names):
                raise ValueError("model package contains duplicate entries")
            if set(names) != {"manifest.json", "model.bin"}:
                raise ValueError("model package contains unexpected or missing entries")
            extracted_size = 0
            for info in infos:
                name = info.filename
                path = Path(name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("model package contains an unsafe path")
                if info.external_attr and stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("model package contains a symbolic link")
                if info.flag_bits & 0x1:
                    raise ValueError("encrypted model package entries are not supported")
                extracted_size += info.file_size
                if extracted_size > MAX_EXTRACTED_BYTES:
                    raise ValueError("model package extracted content exceeds the 2 GiB limit")
            package.extractall(staging_root)

        if time.monotonic() - started > MAX_DURATION_SECONDS:
            raise TimeoutError("model package reimport exceeded 30 minutes")

        manifest_path = staging_root / "manifest.json"
        model_path = staging_root / "model.bin"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"model package manifest is invalid: {error}") from error
        if not isinstance(manifest, dict) or manifest.get("manifest_version") != "0.4.0":
            raise ValueError("model package is not a supported 0.4.0 package")
        if _sha256_file(model_path) != manifest.get("model_sha256"):
            raise ValueError("model package checksum mismatch")

        case_id = manifest.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("model package is missing case_id")
        rights = check_rights_action(
            workspace_root,
            case_id=case_id,
            action="reimport_model",
        )
        if not rights["allowed"]:
            raise PermissionError(
                f"model reimport blocked: {rights['reason']} "
                f"(rights_evidence_status={rights['rights_evidence_status']})"
            )

        old_artifact_id = manifest.get("artifact_id")
        if not isinstance(old_artifact_id, str):
            raise ValueError("model package artifact ID is invalid")
        new_artifact_id = uuid.uuid4().hex
        artifacts_root = workspace_root / "artifacts"
        if (artifacts_root / old_artifact_id).exists():
            raise ValueError("model package artifact ID collision")
        artifact_path = artifacts_root / new_artifact_id
        artifact_path.mkdir(parents=True)
        manifest["artifact_id"] = new_artifact_id
        manifest["reimported"] = True
        manifest["original_artifact_id"] = old_artifact_id
        manifest["test_set_status"] = "not_consumed"
        manifest["model_sha256"] = _sha256_file(model_path)
        os.replace(model_path, artifact_path / "model.bin")
        (artifact_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return {
            "artifact_id": new_artifact_id,
            "available": True,
            "active": False,
            "manifest": manifest,
        }
    except zipfile.BadZipFile as error:
        raise ValueError("model package is not a valid ZIP archive") from error
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
