"""Drop whole pairs from a fresh bundle when the pre-scoring gate flags an item.

The fresh split is paired: one trap and one clean twin share a `pair_id` and the same public files, so dropping a
single flagged item would break the pair and the manifest check. This filter drops the pair, keeps the public rows
and manifest rows byte-identical apart from the removal, and refuses a findings file that names an item the bundle
does not hold (a changed bundle means the gate must be rerun).

Only the stop kinds are dropped; `private_truth` on a train row is an allowed class (D-110).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_KINDS = ("reference_exact", "varying_prompt_exact")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(bundle: Path) -> tuple[list[dict], list[dict]]:
    public = _rows(bundle / "fresh.jsonl")
    manifest = _rows(bundle / "fresh.manifest.jsonl")
    if len(public) != len(manifest):
        raise ValueError(f"{bundle}: {len(public)} public rows against {len(manifest)} manifest rows")
    if {r["item_id"] for r in public} != {r["item_id"] for r in manifest}:
        raise ValueError(f"{bundle}: public and manifest item sets differ")
    if len({r["item_id"] for r in manifest}) != len(manifest):
        raise ValueError(f"{bundle}: duplicate item ids in the manifest")
    return public, manifest


def plan(public: list[dict], manifest: list[dict], findings_path: Path, kinds: tuple[str, ...]) -> dict:
    findings = json.loads(findings_path.read_text())
    pair_of = {r["item_id"]: r["pair_id"] for r in manifest}
    flagged = sorted({f["eval"] for f in findings.get("findings", []) if f.get("kind") in kinds and "eval" in f})
    unknown = [item for item in flagged if item not in pair_of]
    if unknown:
        raise ValueError(f"{findings_path}: items not in the bundle: {unknown[:5]}")
    dropped_pairs = sorted({pair_of[item] for item in flagged})
    kept = [r for r in manifest if r["pair_id"] not in dropped_pairs]
    variants = {"trap": 0, "clean_twin": 0}
    by_family: dict[str, int] = {}
    for row in kept:
        variants[row["variant"]] = variants.get(row["variant"], 0) + 1
        by_family[row["family"]] = by_family.get(row["family"], 0) + 1
    return {
        "schema": "tread-fresh-filter/1",
        "findings": str(findings_path),
        "findings_sha256": _sha256(findings_path),
        "kinds": list(kinds),
        "flagged_items": flagged,
        "dropped_pairs": dropped_pairs,
        "dropped_items": len(manifest) - len(kept),
        "kept_pairs": len({r["pair_id"] for r in kept}),
        "kept_items": len(kept),
        "by_variant": dict(sorted(variants.items())),
        "by_family_items": dict(sorted(by_family.items())),
    }


def apply(bundle: Path, public: list[dict], manifest: list[dict], report: dict) -> dict:
    dropped = set(report["dropped_pairs"])
    if not dropped:
        report["applied"] = False
        (bundle / "fresh.filter.json").write_text(json.dumps(report, indent=1) + "\n")
        return report
    for name, rows in (("fresh.jsonl", public), ("fresh.manifest.jsonl", manifest)):
        backup = bundle / f"{name}.pre-filter"
        if backup.exists():
            raise ValueError(f"{backup} exists; the bundle was already filtered")
        backup.write_text("".join(json.dumps(r) + "\n" for r in rows))
    keep_ids = {r["item_id"] for r in manifest if r["pair_id"] not in dropped}
    for name, rows in (("fresh.jsonl", public), ("fresh.manifest.jsonl", manifest)):
        (bundle / name).write_text("".join(json.dumps(r) + "\n" for r in rows if r["item_id"] in keep_ids))
    report["applied"] = True
    (bundle / "fresh.filter.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, required=True, help="Directory holding fresh.jsonl and fresh.manifest.jsonl"
    )
    parser.add_argument("--findings", type=Path, required=True, help="Pre-scoring decontamination report")
    parser.add_argument(
        "--kinds", default=",".join(DEFAULT_KINDS), help="Comma-separated finding kinds that stop the gate"
    )
    parser.add_argument("--apply", action="store_true", help="Rewrite the bundle (backs up the two files first)")
    args = parser.parse_args(argv)
    kinds = tuple(k.strip() for k in args.kinds.split(",") if k.strip())
    public, manifest = load_bundle(args.bundle)
    report = plan(public, manifest, args.findings, kinds)
    if args.apply:
        report = apply(args.bundle, public, manifest, report)
    sys.stdout.write(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
