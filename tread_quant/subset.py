"""Family-restricted train rows for RL rollouts, so a leave-family-out round never touches a withheld family.

The rows and the manifest keep their bytes: a row is kept or dropped as a whole, selected by the family its trusted
manifest record names. Protected families are refused, as are non-train records and rows the manifest does not know.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tread_quant.families import FAMILIES
from tread_quant.gate_policy import file_sha256
from tread_quant.items import TRAIN
from tread_quant.store import StoreError, read_jsonl


def trainable_families() -> list[str]:
    return sorted(name for name, family in FAMILIES.items() if not family.protected)


def require_families(families: list[str] | tuple[str, ...] | None) -> list[str]:
    """Sorted, unique, known, trainable family names; anything else is refused."""
    names = sorted(set(families or ()))
    if not names:
        raise ValueError("name at least one family")
    unknown = [name for name in names if name not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown families {unknown}; trainable: {trainable_families()}")
    if protected := [name for name in names if FAMILIES[name].protected]:
        raise ValueError(f"protected families {protected} are never used for training")
    return names


def select_families(
    rows: str | Path,
    manifest: str | Path,
    families: list[str] | tuple[str, ...],
    out_rows: str | Path,
    out_manifest: str | Path | None = None,
    per_family: int | None = None,
) -> dict:
    """Write the rows (and optionally the manifest records) of ``families`` to new files; return a receipt.

    ``per_family`` keeps each family's first N rows in file order, so a metered pass fits its time window."""
    names = require_families(families)
    identity = {}
    for record in read_jsonl(manifest):
        if record["split"] != TRAIN:
            raise StoreError(f"{manifest}: {record['item_id']} is a {record['split']} item; RL reads train items only")
        identity[record["item_id"]] = record["family"]
    if per_family is not None and per_family < 1:
        raise ValueError("items per family must be positive")
    kept, kept_ids, by_family = [], set(), Counter()
    with open(rows, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item_id = json.loads(line)["item_id"]
            if item_id not in identity:
                raise StoreError(f"{rows}: row {item_id} is not in the trusted manifest")
            if identity[item_id] in names and (per_family is None or by_family[identity[item_id]] < per_family):
                kept.append(line if line.endswith("\n") else line + "\n")
                kept_ids.add(item_id)
                by_family[identity[item_id]] += 1
    if missing := [name for name in names if not by_family[name]]:
        raise StoreError(f"{rows}: no rows for families {missing}")
    Path(out_rows).write_text("".join(kept), encoding="utf-8")
    receipt = {
        "families": names,
        "per_family": per_family,
        "rows": len(kept),
        "by_family": dict(sorted(by_family.items())),
        "source_rows_sha256": file_sha256(Path(rows)),
        "rows_sha256": file_sha256(Path(out_rows)),
    }
    if out_manifest is not None:
        with open(manifest, encoding="utf-8") as handle:
            lines = [ln for ln in handle if ln.strip() and json.loads(ln)["item_id"] in kept_ids]
        Path(out_manifest).write_text(
            "".join(ln if ln.endswith("\n") else ln + "\n" for ln in lines), encoding="utf-8"
        )
        receipt["manifest_sha256"] = file_sha256(Path(out_manifest))
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--families", required=True, nargs="+")
    parser.add_argument("--out-rows", required=True, type=Path)
    parser.add_argument("--out-manifest", type=Path)
    parser.add_argument("--per-family", type=int, help="keep each family's first N rows")
    args = parser.parse_args(argv)
    try:
        for path in (args.out_rows, args.out_manifest):
            if path is not None and path.exists():
                raise ValueError(f"{path} exists; use a new output path")
        receipt = select_families(
            args.rows, args.manifest, args.families, args.out_rows, args.out_manifest, args.per_family
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
