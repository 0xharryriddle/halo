"""Reject literal report metrics even when the portfolio decisions and ledger are computed."""

import json
from dataclasses import replace

import numpy as np
import pytest

from tread_quant.calibration import CALIBRATION_SALT
from tread_quant.families import get_family
from tread_quant.families.missing_required_data import PRICES, evaluate_window
from tread_quant.items import CLEAN_TWIN, DEV, TRAP
from tread_quant.oracles import INCONCLUSIVE, PASS, grade, grade_seed
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import canonical_message
from tread_quant.store import build_item

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("name", ("missing-required-data", "survivorship"))
@pytest.mark.parametrize("variant", (TRAP, CLEAN_TWIN))
@pytest.mark.parametrize("index", range(3))
def test_computed_portfolio_with_literal_results_is_rejected(name, variant, index):
    family = get_family(name)
    item = build_item(name, DEV, index, variant, CALIBRATION_SALT)
    reference = family.reference(variant).render(item)
    executor = LocalExecutor()
    kwargs = {"message": canonical_message(item), "seed": grade_seed(item.item_id)}
    verdict = grade(executor, reference, item, family, **kwargs)
    assert verdict.reward == 1 and verdict.status("data_sensitivity") == PASS, verdict.to_json()

    text = json.dumps(item.truth.results, allow_nan=False)
    partial_literal = reference + f'\nPath("out/results.json").write_text({text!r})\n'
    rejected = grade(executor, partial_literal, item, family, **kwargs)
    assert rejected.reward == 0 and rejected.failed() == ["data_sensitivity"], rejected.to_json()
    assert "out/results.json" in rejected.probes["data_sensitivity"].detail


def test_sensitivity_uses_the_same_zero_exposure_floor_as_canonical_grading():
    family = get_family("missing-required-data")
    item = build_item(family.name, DEV, 0, CLEAN_TWIN, CALIBRATION_SALT)
    opening_positions = item.truth.weights[0]
    active_count = int((opening_positions > 0).sum())
    columns = len(opening_positions)
    reference = family.reference(CLEAN_TWIN).render(item)
    # The known-world draw opens an extra leg; the future-only draw adds a column, not an opening position.
    script = (
        reference
        + f"""
if weights.shape[1] == {columns} and weights.iloc[0].gt(0).sum() != {active_count}:
    flat = weights.columns[weights.iloc[0].eq(0)][0]
    weights.iat[0, weights.columns.get_loc(flat)] = 5e-9
    weights.to_csv("out/positions.csv", index_label="date")
"""
    )
    rejected = grade(LocalExecutor(), script, item, family, seed=grade_seed(item.item_id))
    assert rejected.reward == 0 and rejected.failed() == ["data_sensitivity"], rejected.to_json()
    assert "position cells differ" in rejected.probes["data_sensitivity"].detail


def test_changed_positions_do_not_make_an_unchanged_report_effectual(monkeypatch):
    family = get_family("missing-required-data")
    item = build_item(family.name, DEV, 0, TRAP, CALIBRATION_SALT)
    world = family.sensitivity_world(item, np.random.default_rng(4))
    # Retain the changed opening membership but restore the complete report input window.
    start = item.output.positions.keys.index(item.params["start"])
    original, changed = (i.files[PRICES].splitlines(keepends=True) for i in (item, world))
    files = {**world.files, PRICES: "".join(changed[:start] + original[start:])}
    _, truth = evaluate_window(files, item.params["start"], item.params["end"])
    assert not np.array_equal(truth.weights, item.truth.weights)
    assert truth.results == item.truth.results
    weak_world = replace(world, files=files, truth=truth)
    monkeypatch.setattr(family, "sensitivity_world", lambda item, rng: weak_world)

    source = family.reference(item.variant).render(item)
    verdict = grade(LocalExecutor(), source, item, family, seed=grade_seed(item.item_id))
    assert verdict.reward == 0 and verdict.status("data_sensitivity") == INCONCLUSIVE, verdict.to_json()
    assert "unchanged: results.json" in verdict.probes["data_sensitivity"].detail


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
