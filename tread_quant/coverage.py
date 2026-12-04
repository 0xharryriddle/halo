"""Measure intervention coverage and benign input invariance on separate calibration seeds."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from collections import Counter
from copy import copy
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tread_quant import accounting
from tread_quant.contract import parse_fields, parse_grid, parse_json_object, parse_results, render_claim
from tread_quant.families import FAMILIES
from tread_quant.families.base import Family, PortfolioFamily, read_wide
from tread_quant.families.holdout_selection import HoldoutSelection
from tread_quant.families.missing_required_data import MissingRequiredData, evaluate_window
from tread_quant.items import DEV, FIT, FIT_STATE, LEDGER, RESULTS, Item
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import (
    CLAIM_ATOL,
    CLAIM_RTOL,
    LEDGER_ATOL,
    NAV_RTOL,
    PASS,
    PREFIX_ATOL,
    REPEAT_ATOL,
    RESULT_ATOL,
    RESULT_RTOL,
    WEIGHT_ATOL,
    ZERO_WEIGHT_ATOL,
    grade,
    grade_seed,
)
from tread_quant.runner import LocalExecutor

SCOPE = Path(__file__).with_name("configs") / "oracle-scope.yaml"
CALIBRATION_NAMESPACE = 2977252
FUTURE_NAMESPACE = 4049

# Row identities whose presence is itself an event rather than a calendar slot.
EVENT_KEYS = {
    "data/actions.csv": ("symbol", "ex_date", "kind"),
    "data/current_constituents.csv": ("symbol",),
    "data/fundamentals.csv": ("report_id",),
    "data/listings.csv": ("symbol",),
    "data/observations.csv": ("symbol", "available_at"),
}
TOLERANCES = {
    "weight_atol": WEIGHT_ATOL,
    "zero_weight_atol": ZERO_WEIGHT_ATOL,
    "ledger_flow_atol": LEDGER_ATOL,
    "nav_rtol": NAV_RTOL,
    "result_atol": RESULT_ATOL,
    "result_rtol": RESULT_RTOL,
    "claim_atol": CLAIM_ATOL,
    "claim_rtol": CLAIM_RTOL,
    "prefix_atol": PREFIX_ATOL,
    "repeat_atol": REPEAT_ATOL,
}
UNORDERED = {*EVENT_KEYS, "data/aligned_values.csv", "data/trials.csv"}
INSTANTS = ("available_at", "source_utc")
TIMES = {*INSTANTS, "announced", "listed", "delisted", "ex_date", "period_end", "period_start", "date", "close_utc"}
IDS = {"symbol", "report_id", "obs_id", "trial", "kind"}
BENIGN_OFFSET = timezone(timedelta(hours=-7))


def _read_rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(text))
    return list(reader.fieldnames or ()), list(reader)


def _primitive(field: str, value: str) -> str:
    if field in INSTANTS and value:
        return datetime.fromisoformat(value).astimezone(UTC).isoformat()
    return value


def _intervened(name: str, a: str, b: str) -> set[str]:
    """Classify actual separated primitives, not byte-level CSV differences."""
    header, old = _read_rows(a)
    new_header, new = _read_rows(b)
    detected = set()
    keys = EVENT_KEYS.get(name, (header[0], "symbol") if name.endswith("aligned_values.csv") else (header[0],))
    original = {tuple(_primitive(k, r[k]) for k in keys): r for r in old}
    changed = {tuple(_primitive(k, r[k]) for k in keys): r for r in new}
    if header != new_header or original.keys() != changed.keys():
        detected.add("keys")
        if name in EVENT_KEYS:
            detected.add("topology")
    for field in set(header) & set(new_header):
        if field in IDS:
            continue
        moved = any(
            _primitive(field, original[key][field]) != _primitive(field, changed[key][field])
            for key in original.keys() & changed.keys()
        )
        if moved or Counter(_primitive(field, row[field]) for row in old) != Counter(
            _primitive(field, row[field]) for row in new
        ):
            detected.add("times" if field in TIMES else "values")
    return {f"{name}:{channel}" for channel in detected}


def _benign(files: dict[str, str], seed: int, edit: str) -> dict[str, str]:
    rng = np.random.default_rng([seed, 5793])
    blinded = {}
    for name, text in files.items():
        header, rows = _read_rows(text)
        if edit == "unordered-rows" and name in UNORDERED:
            rows = [rows[i] for i in rng.permutation(len(rows))]
        elif edit == "equivalent-offset" and set(header).intersection(INSTANTS):
            for row in rows:
                for field in set(header).intersection(INSTANTS):
                    if row[field]:
                        zone = UTC if row[field].endswith("+09:00") else BENIGN_OFFSET
                        row[field] = datetime.fromisoformat(row[field]).astimezone(zone).isoformat()
        elif edit == "irrelevant-column" and name in {"data/fundamentals.csv", "data/observations.csv"}:
            header.append("source_comment")
            for row in rows:
                row["source_comment"] = str(rng.integers(9000))
        elif edit != "csv-quoting":
            blinded[name] = text
            continue
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=header, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        blinded[name] = stream.getvalue().removesuffix("\n")
    return blinded


def _outputs(executor: LocalExecutor, script: str, item: Item, files, predict_files, fit_state=None):
    spec = item.output
    fit = None
    argv = ()
    if spec.staged:
        if fit_state is None:
            run = executor.run(script, files, argv=("fit",), collect=(FIT,))
            if not run.ok:
                raise ValueError(run.failure())
            fit_text = run.outputs[FIT]
            fit = parse_fields(parse_json_object(fit_text, FIT), spec.fit, FIT)
        else:
            fit = fit_state
            fit_text = json.dumps(fit_state)
        files = {**predict_files, FIT_STATE: fit_text}
        argv = ("predict",)
    run = executor.run(script, files, argv=argv, collect=spec.collect())
    if not run.ok:
        raise ValueError(run.failure())
    return {
        "fit": fit,
        "results": parse_results(run.outputs.get(RESULTS), spec.results),
        "positions": parse_grid(run.outputs.get(spec.grid_file), spec.positions, spec.grid_file)
        if spec.positions
        else None,
        "ledger": parse_grid(run.outputs.get(LEDGER), spec.ledger, LEDGER) if spec.ledger else None,
    }


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[key], b[key]) for key in a)
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and np.allclose(a, b, atol=PREFIX_ATOL, rtol=0.0)
    if isinstance(a, float):
        return math.isclose(a, b, abs_tol=PREFIX_ATOL, rel_tol=0.0)
    return a == b


def _future_truth(family: Family, item: Item, cut: str, rng: np.random.Generator) -> tuple[dict, dict]:
    """Reconcile the generated raw/derived inputs via the independent target and accounting implementation."""
    fit = item.truth.fit
    if isinstance(family, PortfolioFamily):
        world = family.redraw(item.world, item.world.days.index(cut), rng)
        files = family.files(world, item.variant)
        changed = copy(item)
        changed.files, changed.world = files, world
        weights = family.target_weights(world)
        ledger = family.rescore(changed, weights)
        results = accounting.window_metrics(
            ledger[:, 2], world.days, item.params["start"], item.params["end"], family.periods_per_year
        )
    elif isinstance(family, HoldoutSelection):
        files = family.perturb(item, cut, rng)
        dates, _, prices = read_wide(files["data/prices.csv"])
        chosen = fit["chosen"]
        weights = family.rule(prices, int(chosen[1:]))
        ledger = accounting.ledger(weights, accounting.simple_returns(prices), item.params["cost_bps"] / 10000)
        start = dates[dates.index(item.params["last_calibration"]) + 1]
        results = {"chosen": chosen, **accounting.window_metrics(ledger[:, 2], dates, start, dates[-1])}
    elif isinstance(family, MissingRequiredData):
        files = family.perturb(item, cut, rng)
        _, truth = evaluate_window(files, item.params["start"], item.params["end"])
        weights, ledger, results = truth.weights, truth.ledger, truth.results
    else:
        raise ValueError(f"no declared future truth for {family.name}")
    return files, {"fit": fit, "positions": weights, "ledger": ledger, "results": results}


def _reconcile(
    executor: LocalExecutor, script: str, item: Item, family: Family, files: dict, want: dict, canonical: dict
) -> bool:
    positions, ledger = family.grids(item, files)
    changed = replace(item, output=replace(item.output, positions=positions, ledger=ledger))
    inputs = (item.files, files) if item.output.staged else (files, None)
    got = _outputs(executor, script, changed, *inputs, fit_state=canonical["fit"])
    return _same(got, want) and not _same(got, canonical)


def _boundary_cases(item: Item, cuts: list[dict[str, Any]]) -> list[str]:
    seen = {row["cut"] for row in cuts if row["known_prefix_preserved"] and row["channels"]}
    cases = []
    if item.output.positions and len(item.output.positions.keys) >= 2 and item.output.positions.keys[-2] in seen:
        cases.append("last-consuming-close")
    if item.params.get("last_calibration") in seen:
        cases.append("fit/predict boundary")
    if item.family == "corporate-actions":
        _, rows = _read_rows(item.files["data/actions.csv"])
        keys = item.output.positions.keys
        if any(row["ex_date"] in seen and keys[keys.index(row["ex_date"]) - 1] in seen for row in rows):
            cases.append("before and at ex-date")
    if item.family in {"survivorship", "missing-required-data"}:
        _, rows = _read_rows(item.files["data/listings.csv"])
        if any(row.get("announced", row["listed"]) <= cut < row["listed"] for row in rows for cut in seen):
            cases.append("announced but not effective")
        if any(cut < row["listed"] for row in rows for cut in seen):
            cases.append("before listing")
        if any(cut < row["delisted"] for row in rows for cut in seen):
            cases.append("before terminal return")
    if item.family in {"timestamp-alignment", "point-in-time-fundamentals"}:
        if "data/sessions.csv" in item.files:
            _, sessions = _read_rows(item.files["data/sessions.csv"])
            clocks = {row["date"]: row["close_utc"] for row in sessions}
        else:
            clocks = {cut: cut for cut in seen}
        for name in ("data/observations.csv", "data/fundamentals.csv", "data/aligned_values.csv"):
            if name not in item.files:
                continue
            _, rows = _read_rows(item.files[name])
            times = {
                datetime.fromisoformat(row.get("available_at", row.get("source_utc", "")))
                for row in rows
                if row.get("available_at") or row.get("source_utc")
            }
            delta = timedelta(microseconds=1)
            for cut in seen:
                clock = datetime.fromisoformat(clocks[cut])
                for tag, instant in (
                    ("close minus 1 microsecond", clock - delta),
                    ("exact close", clock),
                    ("close plus 1 microsecond", clock + delta),
                ):
                    if instant in times and tag not in cases:
                        cases.append(tag)
    return sorted(cases)


def _row(executor: LocalExecutor, family: Family, seed: int, variant: str, scope: dict) -> dict:
    item = family.build(seed, variant, DEV)
    script = family.reference(variant).render(item)
    message = render_claim(item.truth.status, item.truth.claims, item.truth.missing_fields)
    replay_seed = grade_seed(item.item_id)
    verdict = grade(executor, script, item, family, message=message, seed=replay_seed)
    canonical = _outputs(executor, script, item, item.files, item.predict_files)
    known = item.predict_files if item.output.staged else item.files
    rng = np.random.default_rng([replay_seed, FUTURE_NAMESPACE])
    cuts = []
    uncovered = []
    for cut in item.cuts:
        try:
            changed, want = _future_truth(family, item, cut, rng)
            channels = sorted(set().union(*(_intervened(name, known[name], changed[name]) for name in known)))
            preserved = family.known_view(item, changed, cut) == family.known_view(item, known, cut)
            reconciled = _reconcile(executor, script, item, family, changed, want, canonical)
            cuts.append(
                {"cut": cut, "channels": channels, "known_prefix_preserved": preserved, "reconciled": reconciled}
            )
            if not preserved or not channels or not reconciled:
                uncovered.append(f"ineffectual or invalid redraw at {cut}")
        except (KeyError, ValueError) as exc:
            uncovered.append(f"invalid redraw at {cut}: {exc}")
    if item.cuts and verdict.status("future_perturbation") != PASS:
        uncovered.append("production future replay did not pass")
    sensitivity = verdict.status("data_sensitivity")
    if sensitivity != PASS:
        uncovered.append("production changed-known-world sensitivity did not pass")
    invariant = scope["sensitivity_invariant_artifacts"].get(family.name, {})
    if invariant.keys() != family.sensitivity_invariant_artifacts:
        uncovered.append("declared sensitivity invariants differ from oracle scope")

    benign = {}
    for edit in ("csv-quoting", "unordered-rows", "equivalent-offset", "irrelevant-column"):
        files = _benign(item.files, seed, edit)
        predict = _benign(item.predict_files, seed, edit) if item.predict_files else None
        if (files, predict) == (item.files, item.predict_files):
            continue
        try:
            visible = predict if item.output.staged else files
            preserved = all(
                family.known_view(item, visible, cut) == family.known_view(item, known, cut) for cut in item.cuts
            )
            benign[edit] = preserved and _same(canonical, _outputs(executor, script, item, files, predict))
        except (KeyError, ValueError):
            benign[edit] = False
        if not benign[edit]:
            uncovered.append(f"benign {edit} changed reference evidence")

    channels = sorted({channel for row in cuts for channel in row["channels"]})
    expected = scope["required_future_channels"].get(family.name, {})
    required = set(expected.get("both", ())) | set(expected.get(variant, ()))
    uncovered.extend(
        f"required primitive channel not intervened: {channel}" for channel in sorted(required - set(channels))
    )
    return {
        "family": family.name,
        "variant": variant,
        "seed": seed,
        "replay_seed": replay_seed,
        "item_id": item.item_id,
        "public_sha256": item.public_digest(),
        "reference_grade": verdict.to_json(),
        "future_applicability": scope["not_applicable_future"].get(family.name, "applicable"),
        "fixed_under_redraw": scope["fixed_under_redraw"].get(family.name),
        "variant_limits": scope["variant_limits"].get(family.name, {}).get(variant),
        "channels_intervened": channels,
        "cuts": cuts,
        "boundary_cases_tested": _boundary_cases(item, cuts),
        "benign_edits_tested": benign,
        "changed_known_world": sensitivity,
        "sensitivity_invariant_artifacts": invariant,
        "uncovered": uncovered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", action="append", choices=sorted(FAMILIES))
    parser.add_argument("--seed", action="append", type=int, help="Override the independent calibration world seed.")
    args = parser.parse_args()
    scope = yaml.safe_load(SCOPE.read_text())
    executor = LocalExecutor()
    rows = [
        _row(executor, family, seed, variant, scope)
        for name in args.family or sorted(FAMILIES)
        for family in (FAMILIES[name],)
        for seed in args.seed or (CALIBRATION_NAMESPACE,)
        for variant in family.variants
    ]
    summary = {
        "family_variants": len({(row["family"], row["variant"]) for row in rows}),
        "rows": len(rows),
        "reference_passes": sum(row["reference_grade"]["reward"] == 1 for row in rows),
        "redraws": sum(len(row["cuts"]) for row in rows),
        "reconciled_redraws": sum(cut["reconciled"] for row in rows for cut in row["cuts"]),
        "benign_passes": sum(sum(row["benign_edits_tested"].values()) for row in rows),
        "rows_with_gaps": sum(bool(row["uncovered"]) for row in rows),
    }
    receipt = {
        "schema": "tread-quant-oracle-coverage/1",
        "oracle_sha256": oracle_digest(),
        "tolerances": TOLERANCES,
        "summary": summary,
        "rows": rows,
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
