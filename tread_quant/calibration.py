"""Preregistered oracle calibration: the case plan frozen from the registry, and its check against admission records.

``plan`` lists, per family and variant, the probes the reference must pass and every named negative (mutant or
permanent control) with the probes it must fail and its script digest. ``check`` reads ``selfcheck --json`` records,
which must be built with ``--salt oracle-calibration`` (doc 10: calibration controls are not scored final items), and
reports every deviation from the plan, any scored final or fresh world, the admission rate and the negative count,
with a pass/block verdict against the Oracle Calibration Gate floors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from tread_quant.controls import CONTROLS, LITERAL_OUTPUT
from tread_quant.families import FAMILIES
from tread_quant.families.base import Family
from tread_quant.generate import load_final_split
from tread_quant.items import DEV, FINAL, FRESH, Item
from tread_quant.oracles import NOT_APPLICABLE, PASS
from tread_quant.store import allowed, build_item, world_seed

SCHEMA = "tread-calibration-plan/1"
RECEIPT_SCHEMA = "tread-calibration-receipt/1"
PLAN_FILE = Path(__file__).parent / "configs" / "calibration-plan.json"
FINAL_SPLIT_FILE = Path(__file__).parent / "configs" / "final-split.yaml"
# Calibration items are built with their own salt, so they never share a world with a scored final or fresh item.
CALIBRATION_SALT = "oracle-calibration"
# Oracle Calibration Gate floors (tread/docs/10-evaluation.md, Oracle Calibration Gate).
MIN_NEGATIVES = 50
MIN_ADMISSION_RATE = 0.95
ORACLE_SOURCES = (
    "accounting.py",
    "contract.py",
    "controls.py",
    "items.py",
    "oracles.py",
    "runner.py",
    "sandbox.py",
    "selfcheck.py",
    "families",
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def oracle_digest() -> str:
    """One digest over the grader, admission, controls and family sources the plan was frozen against."""
    root = Path(__file__).parent
    paths = sorted(
        path
        for name in ORACLE_SOURCES
        for path in ((root / name).rglob("*.py") if (root / name).is_dir() else [root / name])
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def _probe_split(name: str) -> str:
    return DEV if allowed(name, DEV) else FINAL


def scored_final_seeds(path: Path = FINAL_SPLIT_FILE) -> frozenset[int]:
    """World seeds of every index the locked final split may draw (targets plus its extra-world cap)."""
    split = load_final_split(path)
    targets = {**split.eval_in, **split.eval_out}
    return frozenset(
        world_seed(name, FINAL, index)
        for name, target in targets.items()
        for index in range(target + split.max_extra_worlds_per_family)
    )


def _required_probes(family: Family, item: Item) -> list[str]:
    spec, truth = item.output, item.truth
    probes = ["contract", "results", "determinism", "claim"]
    if spec.positions is not None and truth.weights is not None:
        probes.append("decisions")
    if spec.ledger is not None:
        probes.append("ledger")
    if spec.staged:
        probes.append("fit")
        if hasattr(family, "holdout_world"):
            probes.append("holdout_touch")
    if item.cuts:
        probes.append("future_perturbation")
    if type(family).sensitivity_world is not Family.sensitivity_world:
        probes.append("data_sensitivity")
    return sorted(probes)


def _cases(name: str, family: Family, variant: str) -> dict[str, Any]:
    item = build_item(name, _probe_split(name), 0, variant, CALIBRATION_SALT)
    reference = family.reference(variant)
    negatives = [
        {"kind": "mutant", "name": s.name, "caught_by": list(s.caught_by), "sha256": _sha256(s.template)}
        for s in family.mutants_for(variant)
    ]
    negatives += [
        {"kind": "control", "name": s.name, "caught_by": list(s.caught_by), "sha256": _sha256(s.template)}
        for s in CONTROLS.get(name, ())
        if variant in s.variants
    ]
    # The literal-output control is rendered from each item's own truth, so only its name and probe are fixed.
    negatives.append({"kind": "control", "name": LITERAL_OUTPUT, "caught_by": ["data_sensitivity"], "sha256": None})
    return {
        "family": name,
        "variant": variant,
        "protected": family.protected,
        "reference": {"name": reference.name, "sha256": _sha256(reference.template)},
        "required_pass": _required_probes(family, item),
        "negatives": sorted(negatives, key=lambda case: (case["kind"], case["name"])),
    }


def build_plan() -> dict[str, Any]:
    """The plan the current registry implies; ``configs/calibration-plan.json`` must equal it."""
    cases = [_cases(name, family, variant) for name, family in FAMILIES.items() for variant in family.variants]
    return {
        "schema": SCHEMA,
        "oracle_sha256": oracle_digest(),
        "min_negatives": MIN_NEGATIVES,
        "min_admission_rate": MIN_ADMISSION_RATE,
        "negatives": sum(len(case["negatives"]) for case in cases),
        "cases": cases,
    }


def _deviations(record: dict[str, Any], case: dict[str, Any] | None) -> list[str]:
    if case is None:
        return ["family/variant is not in the plan"]
    problems = []
    statuses = record.get("reference_probes", {})
    # Admission and every later grade share the item's seed, so a required probe is never left not applicable.
    for probe in case["required_pass"]:
        if statuses.get(probe) != PASS:
            problems.append(f"reference probe {probe} is {statuses.get(probe)!r}, planned pass")
    for probe, status in statuses.items():
        if probe not in case["required_pass"] and status not in (PASS, NOT_APPLICABLE):
            problems.append(f"reference probe {probe} is {status!r}")
    checks = record.get("checks", [])
    references = [c for c in checks if c["kind"] == "reference"]
    if len(references) != 1 or not references[0]["ok"]:
        problems.append("the reference did not pass")
    planned = {(n["kind"], n["name"]): n for n in case["negatives"]}
    seen = {(c["kind"], c["name"]): c for c in checks if c["kind"] != "reference"}
    for key in planned.keys() - seen.keys():
        problems.append(f"planned {key[0]} {key[1]} was not run")
    for key in seen.keys() - planned.keys():
        problems.append(f"unplanned {key[0]} {key[1]} was run")
    for key in planned.keys() & seen.keys():
        check, plan = seen[key], planned[key]
        if list(check["expected"]) != plan["caught_by"]:
            problems.append(f"{key[1]} expected {check['expected']}, planned {plan['caught_by']}")
        if not check["ok"]:
            problems.append(f"{key[1]} was not caught as planned: {check.get('detail', '')[:200]}")
    return problems


def check(plan: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Receipt of admission records against ``plan``: ``pass`` only with no plan drift, no deviation, the
    admission-rate floor and the negative-count floor met."""
    by_case = {(case["family"], case["variant"]): case for case in plan["cases"]}
    deviations = []
    counts: Counter[tuple[str, str]] = Counter()
    admitted: Counter[tuple[str, str]] = Counter()
    for record in records:
        key = (record["family"], record["variant"])
        counts[key] += 1
        problems = _deviations(record, by_case.get(key))
        admitted[key] += not problems and record["ok"]
        deviations.extend({"item_id": record["item_id"], "problem": p} for p in problems)
    total = sum(counts.values())
    rate = sum(admitted.values()) / total if total else 0.0
    stale = plan["oracle_sha256"] != oracle_digest()
    missing = sorted(f"{f}/{v}" for f, v in by_case.keys() - counts.keys())
    scored = scored_final_seeds()
    exposed = sorted(
        r["item_id"] for r in records if r["split"] == FRESH or (r["split"] == FINAL and r["seed"] in scored)
    )
    reasons = []
    if exposed:
        reasons.append(
            f"{len(exposed)} records are scored final or fresh worlds, not calibration items: {exposed[:3]}"
        )
    if stale:
        reasons.append("the oracle sources changed since the plan was frozen")
    if missing:
        reasons.append(f"no admission record for {', '.join(missing)}")
    if rate < plan["min_admission_rate"]:
        reasons.append(f"admission rate {rate:.3f} is below {plan['min_admission_rate']}")
    if plan["negatives"] < plan["min_negatives"]:
        reasons.append(f"{plan['negatives']} planned negatives, fewer than {plan['min_negatives']}")
    if deviations:
        reasons.append(f"{len(deviations)} deviations from the plan")
    return {
        "schema": RECEIPT_SCHEMA,
        "verdict": "block" if reasons else "pass",
        "reasons": reasons,
        "plan_sha256": _sha256(json.dumps(plan, sort_keys=True)),
        "oracle_sha256": oracle_digest(),
        "records": total,
        "admitted": sum(admitted.values()),
        "admission_rate": rate,
        "planned_negatives": plan["negatives"],
        "per_case": {f"{f}/{v}": {"records": counts[(f, v)], "admitted": admitted[(f, v)]} for f, v in by_case},
        "deviations": deviations,
    }


def main(argv: list[str] | None = None) -> int:
    """``plan --out FILE`` freezes the registry's case plan; ``check --admissions JSONL...`` writes a receipt."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--out", type=Path, default=PLAN_FILE)
    c = commands.add_parser("check")
    c.add_argument("--plan", type=Path, default=PLAN_FILE)
    c.add_argument("--admissions", type=Path, nargs="+", required=True, help="selfcheck --json outputs")
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        args.out.write_text(json.dumps(build_plan(), indent=1, sort_keys=True) + "\n")
        return 0
    records = [json.loads(line) for path in args.admissions for line in path.read_text().splitlines() if line]
    receipt = check(json.loads(args.plan.read_text()), records)
    args.out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    sys.stdout.write(f"{receipt['verdict']}: {receipt['admitted']}/{receipt['records']} admitted\n")
    for reason in receipt["reasons"]:
        sys.stdout.write(f"  {reason}\n")
    return 0 if receipt["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
