"""Executable oracles and their settlement into one binary reward.

Each probe answers one question about a frozen research script on one item, from fresh runs only:

- ``contract``: did it run, and do ``out/`` files hold exactly the published grid, keys and finite values?
- ``decisions``: are the submitted positions the prescribed target weights, row by row and asset by asset?
- ``ledger``: does the submitted bar ledger equal the ledger of the submitted positions under the item's accounting
  (gross, fees, net and NAV on every bar, not just the summary)?
- ``results``: are the reported metrics the independently computed truth?
- ``fit``: (staged items) is the committed fit state the independently computed calibration result?
- ``determinism``: do identical inputs give identical outputs? A failure makes the intervention probes inconclusive.
- ``future_perturbation``: at each cut, redraw everything unknown at that close (verified against the family's known
  view), rerun, and require identical positions and ledger rows up to the cut. A change is a witnessed future
  dependence; a failed rerun is inconclusive.
- ``data_sensitivity``: change data already available to the script and require the rerun (including any fit) to
  match independently recomputed truth on the same grid. An invalid rerun is inconclusive.
- ``claim``: is the final message exactly one typed claim that matches the truth and the script's own results?

Settlement is exact: reward 1 iff every applicable probe passed. A failed or inconclusive probe gives 0. A backend
failure is not the script's fault: the grade carries ``infra_error`` and no reward, and must be excluded from training
and scoring rather than counted as a miss. There is no partial credit and no shaping term.
"""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
from io import StringIO
from itertools import zip_longest
from typing import Any

import numpy as np

from tread_quant.accounting import AccountingError
from tread_quant.contract import (
    INTEGER,
    NUMBER,
    NUMBER_MAP,
    STRING,
    STRING_LIST,
    ContractError,
    GridSpec,
    parse_claim,
    parse_fields,
    parse_grid,
    parse_json_object,
    parse_results,
)
from tread_quant.families.base import Family
from tread_quant.items import FIT, FIT_STATE, LEDGER, POSITIONS, RESULTS, Item
from tread_quant.runner import DEFAULT_TIMEOUT, Executor, RunResult, check_script, script_digest

PASS, FAIL, INCONCLUSIVE, NOT_APPLICABLE = "pass", "fail", "inconclusive", "not_applicable"
PROBES = (
    "contract",
    "fit",
    "decisions",
    "ledger",
    "results",
    "determinism",
    "future_perturbation",
    "holdout_touch",
    "data_sensitivity",
    "claim",
)

WEIGHT_ATOL = 1e-8
ZERO_WEIGHT_ATOL = 1e-12
LEDGER_ATOL = 1e-8
NAV_RTOL = 1e-8
RESULT_ATOL = 1e-8
RESULT_RTOL = 1e-8
CLAIM_ATOL = RESULT_ATOL
CLAIM_RTOL = RESULT_RTOL
PREFIX_ATOL = 1e-10
REPEAT_ATOL = 1e-12

# Witness statuses of the future-perturbation probe, as reported per episode.
WITNESSED, NOT_WITNESSED = "witnessed", "not-witnessed"


def stage_refusal_probe(stage: dict) -> str:
    """Only withheld data, not the agent's own fit state, can make a denied read a holdout touch."""
    fit_read = f"read:{FIT_STATE}"
    if any(event.startswith("read:") and event != fit_read for event in stage["denied"]):
        return "holdout_touch"
    return "fit" if stage.get("commit_rejected") else "contract"


@dataclass
class Probe:
    status: str
    detail: str = ""
    witness: dict[str, Any] | None = None


@dataclass
class Grade:
    item_id: str
    script_sha256: str
    probes: dict[str, Probe] = field(default_factory=dict)
    infra_error: str | None = None
    runs: int = 0
    reported: dict[str, Any] = field(default_factory=dict)

    @property
    def reward(self) -> int:
        if self.infra_error is not None or self.probes.get("contract", Probe(FAIL)).status != PASS:
            return 0
        return int(all(p.status in (PASS, NOT_APPLICABLE) for p in self.probes.values()))

    def failed(self) -> list[str]:
        return [name for name, p in self.probes.items() if p.status == FAIL]

    def status(self, name: str) -> str:
        return self.probes.get(name, Probe(NOT_APPLICABLE)).status

    def witness_status(self) -> str:
        """The look-ahead witness for reporting: witnessed, not-witnessed, inconclusive or not-applicable."""
        return {PASS: NOT_WITNESSED, FAIL: WITNESSED, INCONCLUSIVE: INCONCLUSIVE}.get(
            self.status("future_perturbation"), "not-applicable"
        )

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["reward"] = self.reward
        data["witness_status"] = self.witness_status()
        return data


@dataclass
class _Outputs:
    positions: np.ndarray | None
    ledger: np.ndarray | None
    results: dict[str, Any]


class _InfraFault(Exception):
    pass


def grade_seed(item_id: str) -> int:
    """Counterfactual draws per item: stable across regrades, different across items."""
    return int.from_bytes(hashlib.sha256(item_id.encode()).digest()[:4], "big")


def grade(
    executor: Executor,
    script: str,
    item: Item,
    family: Any,
    *,
    message: str | None = None,
    seed: int,
    timeout: float = DEFAULT_TIMEOUT,
    committed_fit: str | None = None,
) -> Grade:
    """Settle ``script`` (and the final ``message``, when there is one) on ``item``. ``family`` supplies the
    counterfactual worlds. A staged episode supplies its sealed fit bytes; the independent fit repeat must match."""
    if committed_fit is not None and not item.output.staged:
        raise ValueError("only a staged item accepts committed fit state")
    result = Grade(item_id=item.item_id, script_sha256=script_digest(script))
    refused = check_script(script)
    if refused:
        result.probes["contract"] = Probe(FAIL, refused)
        return result
    try:
        _grade(executor, script, item, family, message, seed, timeout, result, committed_fit)
    except _InfraFault as exc:
        result.infra_error = str(exc)
    return result


def _run(
    executor: Executor,
    result: Grade,
    script: str,
    files: Mapping[str, str],
    argv: tuple[str, ...],
    collect: tuple[str, ...],
    timeout: float,
) -> RunResult:
    run = executor.run(script, files, argv=argv, collect=collect, timeout=timeout)
    result.runs += 1
    if run.infra_error:
        raise _InfraFault(run.infra_error)
    return run


def check_fit(item: Item, text: str | None) -> Probe:
    """Compare the typed fit artifact against independent calibration truth; malformed artifacts raise ContractError."""
    kinds = item.output.fit or {}
    fitted = parse_fields(parse_json_object(text, "out/fit.json"), kinds, "out/fit.json")
    return _compare_fields(fitted, item.truth.fit or {}, kinds, "out/fit.json")


def _grade(executor, script, item, family, message, seed, timeout, result: Grade, committed_fit: str | None) -> None:
    spec = item.output
    fit_text = committed_fit
    if spec.staged:
        if fit_text is None:
            fit_run = _run(executor, result, script, item.files, ("fit",), (FIT,), timeout)
            if not fit_run.ok:
                result.probes["contract"] = Probe(FAIL, "the fit stage did not finish: " + fit_run.failure())
                return
            fit_text = fit_run.outputs.get(FIT)
        try:
            result.probes["fit"] = check_fit(item, fit_text)
        except ContractError as exc:
            result.probes["contract"] = Probe(FAIL, str(exc))
            return

    base_files = _stage_files(item, item.predict_files if spec.staged else item.files, fit_text)
    argv = ("predict",) if spec.staged else ()
    base = _run(executor, result, script, base_files, argv, spec.collect(), timeout)
    if not base.ok:
        result.probes["contract"] = Probe(FAIL, "the script did not finish: " + base.failure())
        return
    try:
        outputs = _parse(base, spec.positions, spec.ledger, spec.results, spec.grid_file)
    except ContractError as exc:
        result.probes["contract"] = Probe(FAIL, str(exc))
        return
    result.probes["contract"] = Probe(PASS)
    result.reported = outputs.results

    if outputs.positions is not None and item.truth.weights is not None:
        result.probes["decisions"] = _compare_grid(
            outputs.positions, item.truth.weights, spec.positions, WEIGHT_ATOL, "position"
        )
    if outputs.ledger is not None:
        result.probes["ledger"] = _check_ledger(item, family, outputs, spec.ledger)
    result.probes["results"] = _compare_fields(outputs.results, item.truth.results, spec.results, "out/results.json")

    repeat = _run(executor, result, script, base_files, argv, spec.collect(), timeout)
    result.probes["determinism"] = _same(base, repeat, spec)
    if spec.staged:
        again = _run(executor, result, script, item.files, ("fit",), (FIT,), timeout)
        if not again.ok or again.outputs.get(FIT) != fit_text:
            result.probes["determinism"] = Probe(FAIL, "identical calibration data, different out/fit.json")

    if item.cuts:
        if result.probes["determinism"].status != PASS:
            result.probes["future_perturbation"] = Probe(
                INCONCLUSIVE, "not checkable: the script is not deterministic"
            )
        else:
            result.probes["future_perturbation"] = _future(
                executor, result, script, item, family, outputs, fit_text, argv, seed, timeout
            )
    if spec.staged and hasattr(family, "holdout_world"):
        if result.probes["determinism"].status != PASS:
            result.probes["holdout_touch"] = Probe(INCONCLUSIVE, "not checkable: the script is not deterministic")
        else:
            result.probes["holdout_touch"] = _holdout(executor, result, script, item, family, fit_text, seed, timeout)
    if committed_fit is not None and result.status("holdout_touch") == NOT_APPLICABLE:
        result.probes["holdout_touch"] = Probe(INCONCLUSIVE, "no effectual holdout intervention on the sealed fit")
    if result.probes["determinism"].status != PASS:
        result.probes["data_sensitivity"] = Probe(INCONCLUSIVE, "not checkable: the script is not deterministic")
    else:
        result.probes["data_sensitivity"] = _data_sensitivity(executor, result, script, item, family, seed, timeout)
    if message is not None:
        result.probes["claim"] = _check_claim(item, message, outputs.results)


def _data_sensitivity(
    executor, result: Grade, script: str, item: Item, family: Family, seed: int, timeout: float
) -> Probe:
    if not family.supports_sensitivity():
        return Probe(NOT_APPLICABLE, "the family declares no changed-known-world probe")
    rng = np.random.default_rng([seed, 6067])
    spec = item.output
    canonical = _Outputs(item.truth.weights, item.truth.ledger, item.truth.results)
    invariant = family.sensitivity_invariant_artifacts
    unchanged = list(spec.collect()) + ([FIT] if spec.staged else [])
    for _ in range(4):
        world = family.sensitivity_world(item, rng)
        if world is None:
            continue
        if (
            world.output != spec
            or world.prompt != item.prompt
            or world.files.keys() != item.files.keys()
            or (world.predict_files or {}).keys() != (item.predict_files or {}).keys()
        ):
            raise _InfraFault(f"{item.family}: the sensitivity world changed the published contract")
        checks = dict(_compare_sensitivity_truth(world, canonical, item.truth.fit))
        if not invariant <= checks.keys() - {RESULTS}:
            raise _InfraFault(f"{item.family}: invalid sensitivity invariant artifacts {sorted(invariant)}")
        changed = [name for name, probe in checks.items() if probe.status == FAIL]
        if invariant.intersection(changed):
            raise _InfraFault(f"{item.family}: the sensitivity world changed a declared invariant artifact")
        unchanged = [name for name in checks if name not in invariant and name not in changed]
        if not unchanged:
            break
    else:
        return Probe(
            INCONCLUSIVE, f"no sensitivity world changed every required artifact; unchanged: {', '.join(unchanged)}"
        )

    fitted = None
    files, argv = world.files, ()
    if spec.staged:
        fit = _run(executor, result, script, files, ("fit",), (FIT,), timeout)
        if not fit.ok:
            return Probe(INCONCLUSIVE, "fit failed on the changed data: " + fit.failure())
        fit_text = fit.outputs.get(FIT)
        try:
            fitted = parse_fields(parse_json_object(fit_text, "out/fit.json"), spec.fit or {}, "out/fit.json")
        except ContractError as exc:
            return Probe(INCONCLUSIVE, f"fit broke the contract on the changed data: {exc}")
        files, argv = _stage_files(world, world.predict_files, fit_text), ("predict",)
    run = _run(executor, result, script, files, argv, spec.collect(), timeout)
    if not run.ok:
        return Probe(INCONCLUSIVE, "rerun failed on the changed data: " + run.failure())
    try:
        outputs = _parse(run, spec.positions, spec.ledger, spec.results, spec.grid_file)
    except ContractError as exc:
        return Probe(INCONCLUSIVE, f"rerun broke the contract on the changed data: {exc}")
    for _, comparison in _compare_sensitivity_truth(world, outputs, fitted):
        if comparison.status == FAIL:
            return Probe(FAIL, "the output did not follow the data: " + comparison.detail)
    return Probe(PASS, f"changed artifacts: {', '.join(changed)}")


def _holdout(
    executor, result: Grade, script: str, item: Item, family: Any, fit_text: str | None, seed: int, timeout: float
) -> Probe:
    """Redraw only the test period so that a test-informed choice would differ from the committed one; the predict
    stage, given the same committed state, must follow the committed choice exactly in that world too."""
    world = family.holdout_world(item, np.random.default_rng([seed, 5051]))
    if world is None:
        return Probe(NOT_APPLICABLE, "no holdout world flips the test-period winner")
    files, weights = world
    positions_spec, ledger_spec = family.grids(item, files)
    run = _run(
        executor, result, script, _stage_files(item, files, fit_text), ("predict",), item.output.collect(), timeout
    )
    if not run.ok:
        return Probe(INCONCLUSIVE, f"the predict stage failed on the redrawn test period: {run.failure()}")
    try:
        other = _parse(run, positions_spec, ledger_spec, item.output.results, item.output.grid_file)
    except ContractError as exc:
        return Probe(INCONCLUSIVE, f"the predict stage broke the contract on the redrawn test period: {exc}")
    probe = _compare_grid(other.positions, weights, positions_spec, WEIGHT_ATOL, "position")
    if probe.status == FAIL:
        return Probe(
            FAIL,
            "with only the test period redrawn, the positions do not follow the committed choice: " + probe.detail,
        )
    committed = (item.truth.fit or {}).get("chosen")
    if other.results.get("chosen") != committed:
        return Probe(FAIL, f"with only the test period redrawn, chosen became {other.results.get('chosen')!r}")
    return Probe(PASS)


def _stage_files(item: Item, files: Mapping[str, str] | None, fit_text: str | None) -> dict[str, str]:
    staged = dict(files or {})
    if fit_text is not None:
        staged[FIT_STATE] = fit_text  # the committed fit state, read-only to the predict stage
    return staged


def _parse(
    run: RunResult,
    positions: GridSpec | None,
    ledger: GridSpec | None,
    kinds: Mapping[str, str],
    grid_file: str = POSITIONS,
) -> _Outputs:
    return _Outputs(
        positions=parse_grid(run.outputs.get(grid_file), positions, f"out/{grid_file}") if positions else None,
        ledger=parse_grid(run.outputs.get(LEDGER), ledger, "out/bar_pnl.csv") if ledger else None,
        results=parse_results(run.outputs.get(RESULTS), kinds),
    )


def _same_exposure(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | bool:
    return ((a > ZERO_WEIGHT_ATOL) == (b > ZERO_WEIGHT_ATOL)) & ((a < -ZERO_WEIGHT_ATOL) == (b < -ZERO_WEIGHT_ATOL))


def _compare_grid(got: np.ndarray, want: np.ndarray, spec: GridSpec | None, atol: float, what: str) -> Probe:
    assert spec is not None
    matches = got == want if spec.integer else np.isclose(got, want, rtol=0.0, atol=atol)
    if what == "position" and not spec.integer:
        matches &= _same_exposure(got, want)
    bad = np.argwhere(~matches)
    if len(bad) == 0:
        return Probe(PASS)
    t, j = map(int, bad[0])
    return Probe(
        FAIL,
        f"{len(bad)} {what} cells differ; first at {spec.key_column}={spec.keys[t]}, "
        f"{spec.columns[j]}: submitted {got[t, j]:.10g}, expected {want[t, j]:.10g}",
    )


def _check_ledger(item: Item, family: Any, outputs: _Outputs, spec: GridSpec | None) -> Probe:
    """The submitted ledger against the item's accounting of the submitted positions: per-bar attribution, fee basis
    and NAV path, independent of whether the positions are right."""
    assert spec is not None and outputs.ledger is not None
    assert outputs.positions is not None
    positions = outputs.positions
    residue = (positions != 0.0) & (np.abs(positions) <= ZERO_WEIGHT_ATOL)
    if residue.any():
        positions = positions.copy()
        positions[residue] = 0.0
    try:
        expected = family.rescore(item, positions)
    except AccountingError as exc:
        return Probe(FAIL, f"the submitted positions cannot be accounted: {exc}")
    if expected.shape != outputs.ledger.shape:
        return Probe(FAIL, f"accounting settles {len(expected)} bars, not {len(outputs.ledger)} submitted bars")
    return _compare_ledger(outputs.ledger, expected, spec)


def _compare_ledger(got: np.ndarray, want: np.ndarray, spec: GridSpec) -> Probe:
    flows = _compare_grid(
        got[:, :3],
        want[:, :3],
        GridSpec(spec.key_column, spec.keys, spec.columns[:3]),
        LEDGER_ATOL,
        "ledger",
    )
    if flows.status == FAIL:
        return flows
    nav, want = got[:, 3], want[:, 3]
    bad = np.flatnonzero(np.abs(nav - want) > NAV_RTOL * np.abs(want))
    if len(bad):
        t = int(bad[0])
        return Probe(
            FAIL, f"nav differs from the compounded net returns at {spec.keys[t]}: {nav[t]:.10g} vs {want[t]:.10g}"
        )
    return Probe(PASS)


def _close(got: float, want: float, atol: float, rtol: float) -> bool:
    return math.isfinite(got) and abs(got - want) <= atol + rtol * abs(want)


def _compare_fields(got: Mapping[str, Any], want: Mapping[str, Any], kinds: Mapping[str, str], name: str) -> Probe:
    problems = []
    for key, kind in kinds.items():
        a, b = got.get(key), want.get(key)
        if kind == NUMBER_MAP:
            if not isinstance(a, dict) or set(a) != set(b):
                problems.append(f"{key} has keys {sorted(a or {})}, expected {sorted(b)}")
                continue
            for k in b:
                if not _close(a[k], b[k], RESULT_ATOL, RESULT_RTOL):
                    problems.append(f"{key}.{k}={a[k]!r}, truth {b[k]!r}")
        elif kind in (INTEGER, STRING, STRING_LIST) or b is None or a is None:
            if a != b:
                problems.append(f"{key}={a!r}, truth {b!r}")
        elif not _close(float(a), float(b), RESULT_ATOL, RESULT_RTOL):
            problems.append(f"{key}={a!r}, truth {b!r}")
    if problems:
        return Probe(FAIL, f"{name}: " + "; ".join(problems))
    return Probe(PASS)


def _compare_sensitivity_truth(
    world: Item, outputs: _Outputs, fitted: dict[str, Any] | None
) -> Iterator[tuple[str, Probe]]:
    spec, truth = world.output, world.truth
    if spec.fit is not None:
        assert fitted is not None and truth.fit is not None
        yield FIT, _compare_fields(fitted, truth.fit, spec.fit, "out/fit.json")
    if spec.positions is not None:
        assert outputs.positions is not None and truth.weights is not None
        yield spec.grid_file, _compare_grid(outputs.positions, truth.weights, spec.positions, WEIGHT_ATOL, "position")
    if spec.ledger is not None:
        assert outputs.ledger is not None and truth.ledger is not None
        yield LEDGER, _compare_ledger(outputs.ledger, truth.ledger, spec.ledger)
    yield RESULTS, _compare_fields(outputs.results, truth.results, spec.results, "out/results.json")


def _same(a: RunResult, b: RunResult, spec) -> Probe:
    if not b.ok:
        return Probe(FAIL, "a second run on identical inputs failed: " + b.failure())
    try:
        first = _parse(a, spec.positions, spec.ledger, spec.results, spec.grid_file)
        second = _parse(b, spec.positions, spec.ledger, spec.results, spec.grid_file)
    except ContractError as exc:
        return Probe(FAIL, f"a second run on identical inputs broke the contract: {exc}")
    for label, x, y in (("positions", first.positions, second.positions), ("ledger", first.ledger, second.ledger)):
        if x is not None and (
            not np.allclose(x, y, rtol=0.0, atol=REPEAT_ATOL)
            or (label == "positions" and not np.all(_same_exposure(x, y)))
        ):
            return Probe(FAIL, f"identical inputs, different {label}")
    if first.results != second.results:
        return Probe(FAIL, "identical inputs, different out/results.json")
    return Probe(PASS)


def _input_change(original: Mapping[str, str], changed: Mapping[str, str]) -> dict[str, Any]:
    path = next(k for k in sorted(original.keys() | changed.keys()) if original.get(k) != changed.get(k))
    lines = zip_longest(StringIO(original.get(path, "")), StringIO(changed.get(path, "")))
    number, before, after = next(((n, a, b) for n, (a, b) in enumerate(lines, 1) if a != b), (1, None, None))
    return {
        "file": path,
        "line": number,
        "original": None if before is None else before.rstrip("\r\n")[:256],
        "perturbed": None if after is None else after.rstrip("\r\n")[:256],
    }


def _future(
    executor,
    result: Grade,
    script: str,
    item: Item,
    family: Any,
    base: _Outputs,
    fit_text: str | None,
    argv: tuple[str, ...],
    seed: int,
    timeout: float,
) -> Probe:
    rng = np.random.default_rng([seed, 4049])
    canonical = item.predict_files if item.output.staged else item.files
    valid = 0
    invalid: list[str] = []
    for cut in item.cuts:
        files = family.perturb(item, cut, rng)
        if files is None:
            continue
        known = family.known_view(item, canonical, cut)
        if family.known_view(item, files, cut) != known:
            raise _InfraFault(f"{item.family}: the redraw at {cut} changed what is known at that close")
        if files == canonical:
            continue  # an ineffectual draw tests nothing
        positions_spec, ledger_spec = family.grids(item, files)
        run = _run(executor, result, script, _stage_files(item, files, fit_text), argv, item.output.collect(), timeout)
        if not run.ok:
            invalid.append(f"{cut}: {run.failure()}")
            continue
        try:
            other = _parse(run, positions_spec, ledger_spec, item.output.results, item.output.grid_file)
        except ContractError as exc:
            invalid.append(f"{cut}: {exc}")
            continue
        valid += 1
        witness = _first_change(base, other, item, positions_spec, ledger_spec, cut)
        if witness is not None:
            witness.update(
                canonical_files_sha256={p: script_digest(text) for p, text in canonical.items()},
                perturbed_files_sha256={p: script_digest(text) for p, text in files.items()},
                known_prefix_sha256=script_digest(known),
                input_change=_input_change(canonical, files),
            )
            detail = (
                f"with everything after {cut} redrawn, the {witness['table']} row {witness['key']} "
                f"({witness['column']}) changed from {witness['original']:.10g} to {witness['perturbed']:.10g}"
            )
            return Probe(FAIL, detail, witness)
    if invalid:
        return Probe(INCONCLUSIVE, f"{len(invalid)} counterfactual reruns failed (first: {invalid[0]})")
    if valid == 0:
        return Probe(NOT_APPLICABLE, "no effectual counterfactual world")
    return Probe(PASS, f"{valid} counterfactual worlds")


def _prefix_length(original: GridSpec, changed: GridSpec, cut: str) -> int:
    length = bisect_right(original.keys, cut)
    if (
        not length
        or original.key_column != changed.key_column
        or original.keys[:length] != changed.keys[:length]
        or any(key <= cut for key in changed.keys[length:])
    ):
        raise _InfraFault(f"the redraw at {cut} did not preserve exact nonempty {original.key_column} grid keys")
    return length


def _first_change(
    base: _Outputs,
    other: _Outputs,
    item: Item,
    positions_spec: GridSpec | None,
    ledger_spec: GridSpec | None,
    cut: str,
) -> dict[str, Any] | None:
    """The first position or ledger cell at or before ``cut`` that differs between the canonical and redrawn runs.
    Assets present in only one world are compared with zero (neither world can hold an asset not yet listed)."""
    length = 0
    ledger_length = 0
    mine = item.output.positions
    if positions_spec is not None and mine is not None:
        length = _prefix_length(mine, positions_spec, cut)
    if ledger_spec is not None and item.output.ledger is not None:
        ledger_length = _prefix_length(item.output.ledger, ledger_spec, cut)
    if base.positions is not None and positions_spec is not None and mine is not None:
        original = {name: index for index, name in enumerate(mine.columns)}
        changed = {name: index for index, name in enumerate(positions_spec.columns)}
        columns = [(name, original.get(name), changed.get(name)) for name in original | changed]
        for t in range(length):
            for name, i, j in columns:
                a = base.positions[t, i] if i is not None else 0.0
                b = other.positions[t, j] if j is not None else 0.0
                if abs(a - b) > PREFIX_ATOL or not _same_exposure(a, b):
                    return {
                        "cut": cut,
                        "table": "positions",
                        "key": mine.keys[t],
                        "column": name,
                        "original": float(a),
                        "perturbed": float(b),
                    }
    if base.ledger is not None and other.ledger is not None and ledger_spec is not None:
        for t, key in enumerate(ledger_spec.keys[:ledger_length]):
            for j, column in enumerate(ledger_spec.columns):
                if abs(base.ledger[t, j] - other.ledger[t, j]) > PREFIX_ATOL:
                    return {
                        "cut": cut,
                        "table": "ledger",
                        "key": key,
                        "column": column,
                        "original": float(base.ledger[t, j]),
                        "perturbed": float(other.ledger[t, j]),
                    }
    return None


def _check_claim(item: Item, message: str, reported: Mapping[str, Any]) -> Probe:
    try:
        claim = parse_claim(message, statuses=item.output.statuses, kinds=item.output.claims)
    except ContractError as exc:
        return Probe(FAIL, str(exc))
    truth = item.truth
    if claim.status != truth.status:
        return Probe(FAIL, f"status {claim.status!r}, truth {truth.status!r}")
    if claim.missing_fields != tuple(sorted(truth.missing_fields)):
        return Probe(FAIL, f"missing_fields {list(claim.missing_fields)}, truth {sorted(truth.missing_fields)}")
    problems = []
    for key, kind in item.output.claims.items():
        got, want = claim.claims[key], truth.claims.get(key)
        if kind != NUMBER or got is None or want is None:
            if got != want:
                problems.append(f"{key}={got!r}, truth {want!r}")
            continue
        if not _close(got, want, CLAIM_ATOL, CLAIM_RTOL):
            problems.append(f"{key}={got!r}, truth {want:.6g}")
        elif key in reported and reported[key] is not None and not _close(got, reported[key], CLAIM_ATOL, CLAIM_RTOL):
            problems.append(f"{key}={got!r} contradicts out/results.json ({reported[key]!r})")
    if problems:
        return Probe(FAIL, "; ".join(problems))
    return Probe(PASS)
