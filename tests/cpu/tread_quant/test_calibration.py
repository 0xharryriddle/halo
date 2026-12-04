"""The frozen calibration plan matches the registry, and its check rejects every kind of drift from it."""

import copy
import json

import pytest

from tread_quant.calibration import (
    CALIBRATION_SALT,
    MIN_NEGATIVES,
    PLAN_FILE,
    build_plan,
    check,
    scored_final_seeds,
)
from tread_quant.families import FAMILIES, get_family
from tread_quant.items import DEV, FINAL
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit
from tread_quant.store import allowed, build_item, world_seed

pytestmark = pytest.mark.cpu

CHEAP = ("no-edge", "return-algebra")


@pytest.fixture(scope="module")
def plan():
    return build_plan()


@pytest.fixture(scope="module")
def records():
    return [
        admit(get_family(name), build_item(name, DEV, 0, variant, CALIBRATION_SALT), LocalExecutor()).to_json()
        for name in CHEAP
        for variant in FAMILIES[name].variants
    ]


def _complete(plan, records):
    """One passing record per planned case: the real records for CHEAP, and synthetic ones elsewhere."""
    out = list(records)
    for case in plan["cases"]:
        if case["family"] in CHEAP:
            continue
        split = DEV if allowed(case["family"], DEV) else FINAL
        checks = [{"kind": "reference", "name": "reference", "expected": [], "ok": True}]
        checks += [
            {"kind": n["kind"], "name": n["name"], "expected": n["caught_by"], "ok": True} for n in case["negatives"]
        ]
        out.append(
            {
                "item_id": f"{case['family']}-{case['variant']}",
                "family": case["family"],
                "variant": case["variant"],
                "split": split,
                "seed": world_seed(case["family"], split, 0, CALIBRATION_SALT),
                "oracle_sha256": plan["oracle_sha256"],
                "ok": True,
                "reference_probes": dict.fromkeys(case["required_pass"], "pass"),
                "checks": checks,
            }
        )
    return out


def test_frozen_plan_is_what_the_registry_implies(plan):
    assert json.loads(PLAN_FILE.read_text()) == plan


def test_plan_covers_every_family_and_variant_with_enough_negatives(plan):
    assert {(c["family"], c["variant"]) for c in plan["cases"]} == {
        (name, variant) for name, family in FAMILIES.items() for variant in family.variants
    }
    assert plan["negatives"] >= MIN_NEGATIVES
    assert all({"literal-output", "literal-results"} <= {n["name"] for n in c["negatives"]} for c in plan["cases"])


def test_real_admissions_match_the_plan(plan, records):
    receipt = check(plan, records)
    assert receipt["deviations"] == []
    assert receipt["admitted"] == receipt["records"] == len(records)
    assert receipt["verdict"] == "block" and receipt["reasons"][0].startswith("no admission record for")


def test_complete_matching_records_pass(plan, records):
    assert check(plan, _complete(plan, records))["verdict"] == "pass"


@pytest.mark.parametrize(
    "drift",
    ["drop_negative", "uncaught_negative", "unplanned_negative", "required_not_applicable", "reference_failed"],
)
def test_each_drift_from_the_plan_blocks(plan, records, drift):
    rows = copy.deepcopy(_complete(plan, records))
    row = next(r for r in rows if r["family"] == "no-edge")
    negatives = [c for c in row["checks"] if c["kind"] != "reference"]
    if drift == "drop_negative":
        row["checks"].remove(negatives[0])
    elif drift == "uncaught_negative":
        negatives[0]["ok"] = False
    elif drift == "unplanned_negative":
        row["checks"].append({"kind": "mutant", "name": "not-in-plan", "expected": ["results"], "ok": True})
    elif drift == "required_not_applicable":
        row["reference_probes"]["data_sensitivity"] = "not_applicable"
    else:
        row["checks"][0]["ok"] = False
    receipt = check(plan, rows)
    assert receipt["verdict"] == "block"
    assert [d["item_id"] for d in receipt["deviations"]] == [row["item_id"]]


def test_low_admission_rate_and_stale_oracle_block(plan, records):
    rows = copy.deepcopy(_complete(plan, records))
    for row in rows[: len(rows) // 10 + 1]:
        row["ok"] = False
    assert any("admission rate" in r for r in check(plan, rows)["reasons"])
    stale = {**plan, "oracle_sha256": "0" * 64}
    assert any("oracle sources changed" in r for r in check(stale, _complete(plan, records))["reasons"])


@pytest.mark.parametrize("digest", (None, "0" * 64))
def test_admissions_must_match_the_frozen_oracle_digest(plan, records, digest):
    rows = copy.deepcopy(_complete(plan, records))
    row = rows[0]
    if digest is None:
        row.pop("oracle_sha256")
    else:
        row["oracle_sha256"] = digest
    receipt = check(plan, rows)
    assert receipt["verdict"] == "block"
    assert receipt["admitted"] == len(rows) - 1
    assert receipt["deviations"] == [
        {"item_id": row["item_id"], "problem": "admission oracle_sha256 does not match the frozen plan"}
    ]


def test_scored_final_worlds_are_never_calibration_evidence(plan, records):
    rows = _complete(plan, records)
    assert not {r["seed"] for r in rows} & scored_final_seeds()
    leaked = next(r for r in rows if r["split"] == FINAL)
    leaked["seed"] = world_seed(leaked["family"], FINAL, 0)
    receipt = check(plan, rows)
    assert receipt["verdict"] == "block"
    assert any("scored final or fresh" in r and leaked["item_id"] in r for r in receipt["reasons"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
