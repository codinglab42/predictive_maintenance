"""Persistent rights evidence and action gates for local workspaces."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid


RIGHTS_STATUSES = {"verified_allowed", "not_verified", "not_allowed"}
ACTIONS = {
    "import_experiment",
    "train",
    "export_report",
    "export_model",
    "reimport_model",
    "batch_inference",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_json(path: Path, document: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    with tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _record_evidence_hash(record: dict[str, object]) -> str:
    stable = dict(record)
    stable.pop("evidence_hash", None)
    payload = json.dumps(
        stable,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    return _sha256_bytes(payload)


def register_rights_evidence(
    workspace_root: Path,
    *,
    case_id: str,
    action: str,
    status: str,
    basis: str,
    conditions: str,
    attribution: str,
    source: str,
    confirmation_reason: str,
) -> dict[str, object]:
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id is required")
    if action not in ACTIONS:
        raise ValueError(f"unsupported rights action: {action}")
    if status not in RIGHTS_STATUSES:
        raise ValueError(f"unsupported rights status: {status}")
    for name, value in (
        ("basis", basis),
        ("conditions", conditions),
        ("attribution", attribution),
        ("source", source),
        ("confirmation_reason", confirmation_reason),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} is required")

    record: dict[str, object] = {
        "rights_evidence_id": uuid.uuid4().hex,
        "case_id": case_id,
        "action": action,
        "status": status,
        "basis": basis,
        "conditions": conditions,
        "attribution": attribution,
        "source": source,
        "verified_at_utc": _utc_now(),
        "confirmation_reason": confirmation_reason,
        "superseded_at_utc": None,
    }
    record["evidence_hash"] = _record_evidence_hash(record)

    evidence_path = workspace_root / "rights" / "evidence.json"
    history_path = workspace_root / "rights" / "history.jsonl"
    current = load_rights_evidence(workspace_root)

    superseded = [
        dict(existing)
        for existing in current
        if existing["case_id"] == case_id
        and existing["action"] == action
        and existing["superseded_at_utc"] is None
    ]
    for existing in superseded:
        existing["superseded_at_utc"] = _utc_now()
        existing["evidence_hash"] = _record_evidence_hash(existing)

    superseded_ids = {str(existing["rights_evidence_id"]) for existing in superseded}
    active = [
        existing
        for existing in current
        if str(existing["rights_evidence_id"]) not in superseded_ids
    ]
    active.append(record)

    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(
        evidence_path,
        {
            "manifest_version": "0.4.0",
            "evidence": active,
        },
    )
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8") as stream:
        for existing in superseded:
            stream.write(
                json.dumps(existing, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            )
        stream.write(
            json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        )
        stream.flush()
        os.fsync(stream.fileno())
    return record


def load_rights_evidence(workspace_root: Path) -> list[dict[str, object]]:
    evidence_path = workspace_root / "rights" / "evidence.json"
    if not evidence_path.exists():
        return []
    try:
        document = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read rights evidence: {error}") from error
    if not isinstance(document, dict) or document.get("manifest_version") != "0.4.0":
        raise ValueError("unsupported or invalid rights evidence document")
    evidence = document.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError("rights evidence must contain an evidence list")

    verified: list[dict[str, object]] = []
    for record in evidence:
        if not isinstance(record, dict):
            raise ValueError("rights evidence record must be an object")
        if record.get("action") not in ACTIONS:
            raise ValueError("rights evidence contains an unsupported action")
        if record.get("status") not in RIGHTS_STATUSES:
            raise ValueError("rights evidence contains an unsupported status")
        expected_hash = record.get("evidence_hash")
        if not isinstance(expected_hash, str) or _record_evidence_hash(record) != expected_hash:
            raise ValueError("rights evidence checksum mismatch")
        verified.append(record)
    return verified


def check_rights_action(
    workspace_root: Path,
    *,
    case_id: str,
    action: str,
) -> dict[str, object]:
    if action not in ACTIONS:
        raise ValueError(f"unsupported rights action: {action}")
    matches = [
        record
        for record in load_rights_evidence(workspace_root)
        if record["case_id"] == case_id
        and record["action"] == action
        and record["superseded_at_utc"] is None
    ]
    if not matches:
        return {
            "rights_evidence_status": "not_verified",
            "allowed": False,
            "reason": "No current rights evidence exists for this action.",
        }
    record = matches[-1]
    if record["status"] == "verified_allowed":
        return {
            "rights_evidence_status": "verified_allowed",
            "allowed": True,
            "reason": record["confirmation_reason"],
            "record": record,
        }
    if record["status"] == "not_allowed":
        reason = "Rights evidence marks this action as not allowed."
    else:
        reason = "Rights evidence is not verified for this action."
    return {
        "rights_evidence_status": record["status"],
        "allowed": False,
        "reason": reason,
        "record": record,
    }
