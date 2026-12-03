"""Generate a split: public rows, the trusted manifest and, optionally, the admission record of every item.

    python -m tread_quant.generate --split train --pairs 40 --out data/tread_quant --admit --jobs 8
    python -m tread_quant.generate --split fresh --salt "$FRESH_SALT" --pairs 10 --out private/tread_quant --admit
    python -m tread_quant.generate bundle --train data/tread_quant/train.jsonl --test data/tread_quant/dev.jsonl \
        --out data/tread_quant/halo-dataset

Each split writes ``<split>.jsonl`` (rows of ``item_id`` and ``prompt`` only, what a training or evaluation dataset
holds), ``<split>.manifest.jsonl`` (the trusted store the environment rebuilds items from; keep the final and fresh
manifests private) and ``<split>.summary.json``. With ``--admit``, each world is kept only when both of its variants
pass admission (:func:`tread_quant.selfcheck.admit`), so the trap and clean-twin counts stay equal; the per-item
admission records go to ``<split>.admission.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from tread_quant.families import FAMILIES, get_family
from tread_quant.items import CLEAN_TWIN, CONTRACT_VERSION, SPLITS, TRAP
from tread_quant.sandbox import build_executor
from tread_quant.selfcheck import admit
from tread_quant.store import allowed, build_item, read_jsonl, write_jsonl


def _admit(args: tuple[str, str, int, str, str, str]) -> dict[str, Any]:
    family_name, split, index, variant, salt, backend = args
    item = build_item(family_name, split, index, variant, salt)
    report = admit(get_family(family_name), item, build_executor(backend)).to_json()
    report["item_id"] = item.item_id
    return report


def generate(
    out_dir: str | Path,
    split: str,
    pairs: int,
    families: list[str] | None = None,
    *,
    salt: str = "",
    start: int = 0,
    run_admission: bool = False,
    jobs: int = 1,
    backend: str = "local",
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    names = families or [name for name in FAMILIES if allowed(name, split)]
    refused = [name for name in names if not allowed(name, split)]
    if refused:
        raise ValueError(f"{refused} are held out: they are built for the final and fresh splits only, not {split}")
    worlds = [(name, index) for index in range(start, start + pairs) for name in names]
    items = {
        (name, index, variant): build_item(name, split, index, variant, salt)
        for name, index in worlds
        for variant in get_family(name).variants
    }
    admission: dict[tuple[str, int, str], dict[str, Any]] = {}
    if run_admission:
        keys = list(items)
        tasks = [(name, split, index, variant, salt, backend) for name, index, variant in keys]
        with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
            admission = dict(zip(keys, pool.map(_admit, tasks), strict=True))
    # A clean twin that ships the trap's own files tests nothing the trap does not.
    duplicated = {
        (name, index)
        for name, index in worlds
        if items[(name, index, TRAP)].files == items[(name, index, CLEAN_TWIN)].files
    }
    kept = [
        (name, index)
        for name, index in worlds
        if (name, index) not in duplicated
        and (not run_admission or all(admission[(name, index, v)]["ok"] for v in get_family(name).variants))
    ]
    kept_keys = [(name, index, v) for name, index in kept for v in get_family(name).variants]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{split}.jsonl", (items[key].public_row() for key in kept_keys))
    status = "admitted" if run_admission else "not_run"
    write_jsonl(out / f"{split}.manifest.jsonl", ({**items[key].record(), "admission": status} for key in kept_keys))
    if run_admission:
        write_jsonl(out / f"{split}.admission.jsonl", (admission[key] for key in items))
    summary = {
        "contract": CONTRACT_VERSION,
        "split": split,
        "salt_sha256": hashlib.sha256(salt.encode()).hexdigest() if salt else None,
        "start": start,
        "worlds_built": len(worlds),
        "worlds_kept": len(kept),
        "items": len(kept_keys),
        "admission": status,
        "by_family": dict(Counter(name for name, _ in kept)),
        "by_variant": dict(Counter(variant for _, _, variant in kept_keys)),
        "dropped": sorted(f"{name}#{index}" for name, index in set(worlds) - set(kept)),
        "twin_duplicates_trap": sorted(f"{name}#{index}" for name, index in duplicated),
    }
    (out / f"{split}.summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def bundle(train: str | Path, test: str | Path, out: str | Path) -> dict[str, int]:
    """Save a ``train``/``test`` dataset that Halo's loader reads from a local directory."""
    from datasets import Dataset, DatasetDict  # noqa: PLC0415 — only this command needs the datasets library

    splits = {"train": list(read_jsonl(train)), "test": list(read_jsonl(test))}
    overlap = {row["item_id"] for row in splits["train"]} & {row["item_id"] for row in splits["test"]}
    if overlap:
        raise ValueError(f"{len(overlap)} items are in both the train and test rows")
    DatasetDict({name: Dataset.from_list(rows) for name, rows in splits.items()}).save_to_disk(str(out))
    return {name: len(rows) for name, rows in splits.items()}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["bundle"]:
        parser = argparse.ArgumentParser(prog="tread_quant.generate bundle", description=bundle.__doc__)
        parser.add_argument("--train", required=True)
        parser.add_argument("--test", required=True)
        parser.add_argument("--out", required=True)
        args = parser.parse_args(argv[1:])
        sys.stdout.write(json.dumps(bundle(args.train, args.test, args.out)) + "\n")
        return 0
    parser = argparse.ArgumentParser(prog="tread_quant.generate", description="Generate one split of items.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--pairs", type=int, required=True, help="worlds per family; each gives a trap and a twin")
    parser.add_argument("--family", action="append", help="family name; repeatable (default: all allowed)")
    parser.add_argument("--salt", default="", help="required for the fresh split; never written to the output")
    parser.add_argument("--start", type=int, default=0, help="first world index, to extend a split")
    parser.add_argument("--out", required=True)
    parser.add_argument("--admit", action="store_true", help="keep only worlds whose two variants pass admission")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--backend", default="local", help="executor for admission runs: local, bwrap or halo:NAME")
    args = parser.parse_args(argv)
    summary = generate(
        args.out,
        args.split,
        args.pairs,
        args.family,
        salt=args.salt,
        start=args.start,
        run_admission=args.admit,
        jobs=args.jobs,
        backend=args.backend,
    )
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0 if summary["worlds_kept"] == summary["worlds_built"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
