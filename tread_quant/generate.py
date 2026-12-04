"""Generate public rows, the trusted manifest, and a summary of attempted and dropped worlds.

With ``--admit``, a pair is kept only if both variants pass admission; all item checks go to
``<split>.admission.jsonl``. For the locked final split, ``--plan`` specifies admitted-pair targets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML, YAMLError

from tread_quant.families import FAMILIES, get_family
from tread_quant.items import CLEAN_TWIN, CONTRACT_VERSION, FINAL, SPLITS, TRAP, Item
from tread_quant.sandbox import build_executor
from tread_quant.selfcheck import admit
from tread_quant.store import allowed, build_item, read_jsonl, write_jsonl


@dataclass(frozen=True)
class FinalSplit:
    eval_in: dict[str, int]
    eval_out: dict[str, int]
    max_extra_worlds_per_family: int


def _require_keys(value: Any, expected: set[str], field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    missing, unknown = sorted(expected - value.keys()), sorted(value.keys() - expected, key=str)
    if missing or unknown:
        raise ValueError(f"{field}: missing keys {missing}; unknown keys {unknown}")
    return value


def load_final_split(path: str | Path) -> FinalSplit:
    """Load exact pair targets for the registry's protected and unprotected families."""
    try:
        raw = YAML(typ="safe").load(Path(path))
    except YAMLError as exc:
        raise ValueError(f"invalid final split YAML: {exc}") from exc
    _require_keys(raw, {"eval-in", "eval-out", "max_extra_worlds_per_family"}, "final split plan")
    extra = raw["max_extra_worlds_per_family"]
    if type(extra) is not int or extra < 0:
        raise ValueError("max_extra_worlds_per_family must be a nonnegative integer")
    for group, protected in (("eval-in", False), ("eval-out", True)):
        expected = {name for name, family in FAMILIES.items() if family.protected == protected}
        for name, target in _require_keys(raw[group], expected, group).items():
            if type(target) is not int or target <= 0:
                raise ValueError(f"{group}/{name} pair target must be a positive integer")
    return FinalSplit(raw["eval-in"], raw["eval-out"], extra)


def _admit(args: tuple[str, str, int, str, str, str]) -> dict[str, Any]:
    family_name, split, index, variant, salt, backend = args
    item = build_item(family_name, split, index, variant, salt)
    return admit(get_family(family_name), item, build_executor(backend)).to_json()


def generate(
    out_dir: str | Path,
    split: str,
    pairs: int | None = None,
    families: list[str] | None = None,
    *,
    plan: str | Path | None = None,
    salt: str = "",
    start: int = 0,
    run_admission: bool = False,
    jobs: int = 1,
    backend: str = "local",
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    composition = None
    if plan is not None:
        if split != FINAL or not run_admission or pairs is not None or families is not None or salt or start < 0:
            raise ValueError(
                "--plan requires --split final --admit and a nonnegative --start; no pairs, family or salt override"
            )
        composition = load_final_split(plan)
        targets = composition.eval_in | composition.eval_out
    else:
        if pairs is None:
            raise ValueError("specify --pairs or --plan")
        names = families or [name for name in FAMILIES if allowed(name, split)]
        refused = [name for name in names if not allowed(name, split)]
        if refused:
            raise ValueError(
                f"{refused} are held out: they are built for the final and fresh splits only, not {split}"
            )
        targets = dict.fromkeys(names, pairs)
    next_index = dict.fromkeys(targets, start)
    extra = composition.max_extra_worlds_per_family if composition else 0
    stop_index = {name: start + target + extra for name, target in targets.items()}
    counts: Counter[str] = Counter()
    kept_items: list[Item] = []
    reports = []
    dropped, duplicated = [], []
    admission_pool = ProcessPoolExecutor(max_workers=max(1, jobs)) if run_admission else nullcontext()
    with admission_pool as pool:
        while True:
            # Try only the outstanding quota, so no passing world needs to be discarded.
            worlds = sorted(
                (
                    (name, index)
                    for name, target in targets.items()
                    for index in range(
                        next_index[name], min(stop_index[name], next_index[name] + target - counts[name])
                    )
                ),
                key=lambda world: world[1],
            )
            if not worlds:
                break
            items = {
                (name, index, variant): build_item(name, split, index, variant, salt)
                for name, index in worlds
                for variant in get_family(name).variants
            }
            admission = {}
            if pool is not None:
                tasks = ((name, split, index, variant, salt, backend) for name, index, variant in items)
                admission = dict(zip(items, pool.map(_admit, tasks), strict=True))
                reports.extend({**report, "world_index": key[1]} for key, report in admission.items())
            for name, index in worlds:
                next_index[name] = index + 1
                label = f"{name}#{index}"
                keys = [(name, index, variant) for variant in get_family(name).variants]
                identical = (
                    items[(name, index, TRAP)].public_digest() == items[(name, index, CLEAN_TWIN)].public_digest()
                )
                if identical:
                    duplicated.append(label)
                if identical or (run_admission and not all(admission[key]["ok"] for key in keys)):
                    dropped.append(label)
                else:
                    counts[name] += 1
                    kept_items.extend(items[key] for key in keys)
            if composition is None:
                break
            for name, target in targets.items():
                attempted = next_index[name] - start
                if next_index[name] == stop_index[name] and counts[name] != target:
                    raise ValueError(
                        f"{name}: admitted {counts[name]}/{target} pairs after {attempted} world indices; "
                        f"extra-world cap is {extra}; "
                        f"dropped: {', '.join(label for label in dropped if label.startswith(name + '#'))}"
                    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"{split}.jsonl", (item.public_row() for item in kept_items))
    status = "admitted" if run_admission else "not_run"
    write_jsonl(out / f"{split}.manifest.jsonl", ({**item.record(), "admission": status} for item in kept_items))
    if run_admission:
        write_jsonl(out / f"{split}.admission.jsonl", reports)
    summary = {
        "contract": CONTRACT_VERSION,
        "split": split,
        "salt_sha256": hashlib.sha256(salt.encode()).hexdigest() if salt else None,
        "start": start,
        "worlds_built": counts.total() + len(dropped),
        "worlds_kept": counts.total(),
        "items": len(kept_items),
        "admission": status,
        "by_family": dict(counts),
        "by_variant": dict(Counter(item.variant for item in kept_items)),
        "dropped": sorted(dropped),
        "twin_duplicates_trap": sorted(duplicated),
    }
    if composition is not None:
        summary["composition"] = {
            "eval-in": composition.eval_in,
            "eval-out": composition.eval_out,
            "max_extra_worlds_per_family": extra,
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
    sizing = parser.add_mutually_exclusive_group(required=True)
    sizing.add_argument("--pairs", type=int, help="worlds per family; each gives a trap and a twin")
    sizing.add_argument("--plan", type=Path, help="final split YAML with exact admitted-pair targets")
    parser.add_argument("--family", action="append", help="family name; repeatable (default: all allowed)")
    parser.add_argument("--salt", default="", help="required for the fresh split; never written to the output")
    parser.add_argument("--start", type=int, default=0, help="first world index, to extend a split")
    parser.add_argument("--out", required=True)
    parser.add_argument("--admit", action="store_true", help="keep only worlds whose two variants pass admission")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--backend", default="local", help="executor for admission runs: local, bwrap or halo:NAME")
    args = parser.parse_args(argv)
    try:
        summary = generate(
            args.out,
            args.split,
            args.pairs,
            args.family,
            plan=args.plan,
            salt=args.salt,
            start=args.start,
            run_admission=args.admit,
            jobs=args.jobs,
            backend=args.backend,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0 if args.plan is not None or summary["worlds_kept"] == summary["worlds_built"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
