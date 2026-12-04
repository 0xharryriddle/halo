"""Admission: prove, item by item, that the oracles separate correct research from the planted errors.

An item is admitted only if

1. the reference script for its variant earns reward 1 with its canonical claim, and the future-perturbation probe
   actually ran on at least one effectual counterfactual world (it passed, it was not skipped);
2. every applicable mutant and permanent control for its variant ran to completion with a valid output contract and
   failed each probe it names, with reward 0 (a crash is never counted as a catch); and
3. no grade hit an infrastructure fault, and no counterfactual changed what was known at its cut.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from tread_quant.contract import render_claim
from tread_quant.controls import LITERAL_CONTROLS, controls_for
from tread_quant.families import FAMILIES, get_family
from tread_quant.families.base import Family, Script
from tread_quant.items import SPLITS, TRAIN, Item
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import NOT_APPLICABLE, PASS, PROBES, Grade, grade, grade_seed
from tread_quant.runner import Executor
from tread_quant.sandbox import build_executor
from tread_quant.store import allowed, build_item


@dataclass
class ScriptCheck:
    name: str
    kind: str  # reference | mutant | control
    expected: tuple[str, ...]
    reward: int | None
    failed: list[str]
    ok: bool
    detail: str = ""


@dataclass
class Admission:
    item_id: str
    family: str
    variant: str
    split: str
    seed: int
    oracle_sha256: str
    checks: list[ScriptCheck] = field(default_factory=list)
    reference_probes: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["ok"] = self.ok
        return data


def canonical_message(item: Item) -> str:
    truth = item.truth
    return render_claim(truth.status, truth.claims, truth.missing_fields)


def admit(family: Family, item: Item, executor: Executor) -> Admission:
    report = Admission(item.item_id, item.family, item.variant, item.split, item.seed, oracle_digest())
    seed = grade_seed(item.item_id)
    reference = family.reference(item.variant)
    verdict = grade(executor, reference.render(item), item, family, message=canonical_message(item), seed=seed)
    reward = verdict.reward
    report.reference_probes = {name: verdict.status(name) for name in PROBES if reward == 1 or name in verdict.probes}
    sensitivity = verdict.probes.get("data_sensitivity")
    report.checks.append(_reference_check(reference, item, verdict, family))
    for kind, scripts in (
        ("mutant", family.mutants_for(item.variant)),
        ("control", controls_for(item)),
    ):
        for script in scripts:
            if script.name in LITERAL_CONTROLS and sensitivity is not None and sensitivity.status == NOT_APPLICABLE:
                report.checks.append(
                    ScriptCheck(script.name, kind, script.caught_by, None, [], True, sensitivity.detail)
                )
                continue
            verdict = grade(executor, script.render(item), item, family, message=None, seed=seed)
            report.checks.append(_negative_check(kind, script, verdict))
    return report


def _reference_check(script: Script, item: Item, verdict: Grade, family: Family) -> ScriptCheck:
    problems = [
        f"{name}: {probe.detail}"
        for name, probe in verdict.probes.items()
        if probe.status not in (PASS, NOT_APPLICABLE)
    ]
    if verdict.infra_error:
        problems.append(f"infrastructure: {verdict.infra_error}")
    if item.cuts and verdict.status("future_perturbation") != PASS:
        problems.append("the future-perturbation probe did not run on an effectual counterfactual world")
    if item.output.staged and verdict.status("holdout_touch") != PASS:
        problems.append("the holdout-touch probe did not run on a world that flips the test-period winner")
    if family.supports_sensitivity() and verdict.status("data_sensitivity") != PASS:
        problems.append("the data_sensitivity probe did not pass on an effectual changed-known world")
    return ScriptCheck(
        "reference",
        "reference",
        (),
        verdict.reward,
        verdict.failed(),
        verdict.reward == 1 and not problems,
        "; ".join(problems),
    )


def _negative_check(kind: str, script: Script, verdict: Grade) -> ScriptCheck:
    failed = verdict.failed()
    problems = []
    if verdict.infra_error:
        problems.append(f"infrastructure: {verdict.infra_error}")
    if verdict.status("contract") != PASS:
        problems.append(f"it did not run to a valid output ({verdict.probes['contract'].detail})")
    missed = [name for name in script.caught_by if name not in failed]
    if missed:
        problems.append(f"expected {list(script.caught_by)} to fail; failed {failed}")
    if verdict.reward != 0:
        problems.append("it earned reward 1")
    return ScriptCheck(script.name, kind, script.caught_by, verdict.reward, failed, not problems, "; ".join(problems))


def _admit_one(args: tuple[str, str, int, str, str, str]) -> dict[str, Any]:
    name, split, index, variant, salt, backend = args
    return admit(get_family(name), build_item(name, split, index, variant, salt), build_executor(backend)).to_json()


def main(argv: list[str] | None = None) -> int:
    """``python -m tread_quant.selfcheck --split final --indices 0-4``: admit the items of one split, one line each."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--family", action="append", help="family name; repeatable (default: all the split allows)")
    parser.add_argument("--split", default=TRAIN, choices=SPLITS)
    parser.add_argument("--indices", default="0", help="world indices: one, a range a-b, or a comma list")
    parser.add_argument("--salt", default="", help="the fresh split's salt")
    parser.add_argument("--backend", default="local", help="executor backend: local, bwrap or halo:NAME")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--json", help="write every admission record to this JSONL path")
    args = parser.parse_args(argv)
    names = args.family or [name for name in FAMILIES if allowed(name, args.split)]
    jobs = [
        (name, args.split, index, variant, args.salt, args.backend)
        for name in names
        for index in _indices(args.indices)
        for variant in FAMILIES[name].variants
    ]
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        records = list(pool.map(_admit_one, jobs))
    bad = 0
    for record in records:
        bad += not record["ok"]
        sys.stdout.write(f"{record['family']:28s} {record['variant']:10s} {record['item_id']} ok={record['ok']}\n")
        for check in record["checks"]:
            if not check["ok"]:
                sys.stdout.write(f"    {check['kind']} {check['name']}: {check['detail'][:300]}\n")
    sys.stdout.write(f"admitted {len(records) - bad}/{len(records)}\n")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    return 1 if bad else 0


def _indices(text: str) -> list[int]:
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return list(range(lo, hi + 1))
    return [int(s) for s in text.split(",")]


if __name__ == "__main__":
    raise SystemExit(main())
