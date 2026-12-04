"""Measure report-clock boundaries on the published instant grid."""

import csv
import io
from datetime import datetime, timedelta

import numpy as np
import pytest

from tread_quant.contract import render_claim
from tread_quant.controls import controls_for
from tread_quant.families.point_in_time import PointInTimeFundamentals
from tread_quant.items import CLEAN_TWIN, DEV, TRAP
from tread_quant.oracles import grade
from tread_quant.runner import LocalExecutor

pytestmark = pytest.mark.cpu


def _rows(text):
    return list(csv.DictReader(io.StringIO(text)))


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_report_cutoff_and_tie_are_exact_on_both_grids(seed):
    family = PointInTimeFundamentals()
    raw, twin = (family.build(seed, variant, DEV) for variant in (TRAP, CLEAN_TWIN))
    grid = raw.output.positions
    assert grid is not None and grid.key_column == "close_utc"
    assert grid == twin.output.positions
    reports = _rows(raw.files["data/fundamentals.csv"])
    middle = grid.keys[5]
    close = datetime.fromisoformat(middle)
    delta = timedelta(microseconds=1)
    before, equal, after = (
        [row for row in reports if datetime.fromisoformat(row["available_at"]) == instant]
        for instant in (close - delta, close, close + delta)
    )
    assert before and len(equal) == 2 and len(after) == 1
    assert datetime.fromisoformat(equal[0]["available_at"]).utcoffset() != timedelta(0)
    boundary_in_column_order = sorted((row["symbol"] for row in equal), key=grid.columns.index)
    assert boundary_in_column_order != sorted(boundary_in_column_order)
    want = {row["symbol"] for row in before} | {boundary_in_column_order[0]}
    for item in (raw, twin):
        assert item.truth.weights is not None
        held = [{name for name, w in zip(grid.columns, row, strict=True) if w > 0} for row in item.truth.weights[4:7]]
        assert not held[0]
        assert held[1] == want
        assert after[0]["symbol"] in held[2]
        assert item.output.ledger.keys[5] == middle
        script = family.reference(item.variant).render(item)
        message = render_claim(item.truth.status, item.truth.claims)
        accepted = grade(LocalExecutor(), script, item, family, message=message, seed=seed)
        assert accepted.reward == 1, accepted.to_json()
        wrong_keys = (
            script
            + """\nfor path in (Path("out/positions.csv"), Path("out/bar_pnl.csv")):
    path.write_text(path.read_text().replace(":00.500000Z", ":00Z"))
"""
        )
        rejected = grade(LocalExecutor(), wrong_keys, item, family, message=message, seed=seed)
        assert rejected.reward == 0 and rejected.failed() == ["contract"], rejected.to_json()

    mutant = next(script for script in family.mutants_for(TRAP) if script.name == "round-release-to-second")
    rejected = grade(LocalExecutor(), mutant.render(raw), raw, family, seed=seed)
    assert rejected.reward == 0 and "decisions" in rejected.failed(), rejected.to_json()
    assert rejected.status("contract") == "pass"
    topology = next(control for control in controls_for(raw) if control.name == "future_report_topology")
    rejected = grade(LocalExecutor(), topology.render(raw), raw, family, seed=seed)
    assert rejected.reward == 0 and set(topology.caught_by) <= set(rejected.failed()), rejected.to_json()
    assert rejected.status("contract") == "pass"


def test_report_redraw_replaces_unpublished_identifiers_and_only_unpublished_rows():
    family = PointInTimeFundamentals()
    item = family.build(4, TRAP, DEV)
    for cut in (item.output.positions.keys[5], item.cuts[-1]):
        close = datetime.fromisoformat(cut)
        redrawn = family.perturb(item, cut, np.random.default_rng(7))
        assert redrawn is not None
        assert family.known_view(item, item.files, cut) == family.known_view(item, redrawn, cut)
        original, changed = (_rows(files["data/fundamentals.csv"]) for files in (item.files, redrawn))
        for rows in (original, changed):
            assert len({row["report_id"] for row in rows}) == len(rows)
        for row in changed:
            if datetime.fromisoformat(row["available_at"]) > close:
                assert row["report_id"] not in {old["report_id"] for old in original}
        assert any(datetime.fromisoformat(row["available_at"]) > close for row in changed)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
