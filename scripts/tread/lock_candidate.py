"""Write the v2 candidate lock: what will be scored on the fresh split, frozen before that split opens.

A PIVOT gate is refused unless one decision records the exception, so a lock cannot quietly outlive the rule
that produced it. Everything the lock names is hashed from the files on disk; nothing is taken on trust.

Usage:
  python -m scripts.tread.lock_candidate --export DIR --adapter DIR --recipe YAML --commit SHA \
      --gate GATE.json --decision D-120 [--decision D-121] [--exception D-122] --out LOCK.json
"""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = "tread-candidate-lock/2"
VERDICTS = ("GO", "PIVOT")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root: Path) -> str:
    """One digest over every regular file's relative path and content hash, so the lock names the whole export."""
    digest = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"{root}: empty export directory")
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + sha256_file(path).encode() + b"\n")
    return "tree-sha256:" + digest.hexdigest()


def build(
    export: Path,
    adapter: Path,
    recipe: Path,
    commit: str,
    gate: Path,
    decisions: list[str],
    exception: str | None,
    now: datetime | None = None,
) -> dict:
    for required in (export / "config.json", adapter / "adapter_model.safetensors", recipe, gate):
        if not required.exists():
            raise SystemExit(f"{required}: not found")
    gate_doc = json.loads(gate.read_text())
    verdict = gate_doc.get("binding_verdict")
    if verdict not in VERDICTS:
        raise SystemExit(f"{gate}: binding_verdict {verdict!r} is not one of {VERDICTS}")
    if verdict == "PIVOT" and exception is None:
        raise SystemExit(
            f"{gate}: the gate says PIVOT; pass --exception D-<id> with the decision that records why this "
            "checkpoint proceeds anyway"
        )
    if not decisions:
        raise SystemExit("a lock names at least one decision")
    if exception is not None and exception not in decisions:
        raise SystemExit(f"{exception}: the exception must also appear in --decision")
    config = json.loads((export / "config.json").read_text())
    return {
        "schema": SCHEMA,
        "track": "ft-gpt-oss",
        "created_utc": (now or datetime.now(UTC)).isoformat(),
        "candidate": {
            "export": str(export),
            "export_tree_sha256": tree_digest(export),
            "adapter": str(adapter),
            "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            "base_model": config.get("_name_or_path"),
            "architectures": config.get("architectures"),
        },
        "recipe": {"yaml": str(recipe), "sha256": sha256_file(recipe)},
        "gate": {"path": str(gate), "sha256": sha256_file(gate), "verdict": verdict, "exception": exception},
        "decisions": decisions,
        "repo_head": commit,
        "selection_frozen": True,
        "fresh_opened": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True, help="merged checkpoint directory to score")
    parser.add_argument("--adapter", type=Path, required=True, help="the adapter the export was folded from")
    parser.add_argument("--recipe", type=Path, required=True, help="the training config that produced it")
    parser.add_argument("--commit", required=True, help="repository commit the recipe ran at")
    parser.add_argument("--gate", type=Path, required=True, help="go_gate.json or equivalent")
    parser.add_argument("--decision", action="append", default=[], help="decision id, repeatable")
    parser.add_argument("--exception", help="decision id that records a PIVOT exception")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    lock = build(args.export, args.adapter, args.recipe, args.commit, args.gate, args.decision, args.exception)
    args.out.write_text(json.dumps(lock, indent=1) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "verdict": lock["gate"]["verdict"],
                "export_tree_sha256": lock["candidate"]["export_tree_sha256"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
