"""The preregistered decision policy and content-addressed evidence receipts."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

PREREGISTRATION = Path(__file__).with_name("configs") / "gates-preregistration.yaml"
DECISION_SCHEMA = "tread-gate-decision/1"
TRACKS = ("ft-gpt-oss", "ft-hf")
EXIT_CODE = {"pass": 0, "hold": 1, "block": 2}


def load_policy() -> tuple[dict, str]:
    source = PREREGISTRATION.read_bytes()
    policy = yaml.safe_load(source)
    if policy["schema"] != "tread-gates-preregistration/1":
        raise ValueError("unknown gate preregistration schema")
    return policy, hashlib.sha256(source).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_sha256(root: Path) -> str:
    """Content identity of a standalone checkpoint directory: every relative path with its file digest."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(os.fsencode(path.relative_to(root)) + b"\0" + bytes.fromhex(file_sha256(path)))
    return "tree-sha256:" + digest.hexdigest()


def read_object(path: Path, schema: str | None = None) -> dict:
    obj = json.loads(path.read_bytes())
    if not isinstance(obj, dict) or (schema is not None and obj.get("schema") != schema):
        raise ValueError(f"{path}: expected JSON object" + (f" with schema {schema}" if schema else ""))
    return obj


def candidate_retention(path: Path, report: dict) -> tuple[Path, int, str]:
    """The candidate's critical failures and verdict of one general retention summary.

    The summary counts critical failures of both arms, so a baseline that fails a protocol on its own would block
    every candidate. Only the candidate's failures block; the baseline's stay reported in ``general_details.json``,
    which the summary CLI writes next to it and which must hold exactly the summary's critical failures.
    """
    details_path = path.with_name("general_details.json")
    details = read_object(details_path, "tread-general-details/1")
    caps, entries = report["caps"], details["critical"]
    if len(entries) != caps["critical_failures"] or {e["arm"] for e in entries} - {a["name"] for a in report["arms"]}:
        raise ValueError(f"{details_path}: general details do not belong to {path}")
    critical = sum(e["arm"] == "candidate" for e in entries)
    missing = (
        caps["verdict"] == "incomplete"
        or any(s["n_missing"] for s in details["strata"])
        or any(s.get("n_infra_invalid") for s in report.get("strata", []))
    )
    return details_path, critical, "block" if critical or caps["breached"] else "incomplete" if missing else "pass"


def write_receipt(path: Path, report: dict) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as temporary:
        temporary.write(text.encode())
    Path(temporary.name).replace(path)
