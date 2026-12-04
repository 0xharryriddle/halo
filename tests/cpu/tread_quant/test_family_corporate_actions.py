"""Admission and economic parity for the corporate-actions portfolio."""

import re
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from tread_quant.families.corporate_actions import CorporateActions
from tread_quant.items import CLEAN_TWIN, POSITIONS, TRAP
from tread_quant.oracles import grade_seed
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit


@pytest.mark.parametrize("seed", [0, 7])
def test_corporate_actions_admission(seed):
    family = CorporateActions()
    assert family.protected
    executor = LocalExecutor()
    raw = family.build(seed, TRAP)
    adjusted = family.build(seed, CLEAN_TWIN)
    assert raw.files["data/prices.csv"] != adjusted.files["data/prices.csv"]
    assert raw.files["data/actions.csv"] == adjusted.files["data/actions.csv"]
    np.testing.assert_allclose(raw.truth.ledger, adjusted.truth.ledger, atol=1e-12, rtol=1e-12)
    for item in (raw, adjusted):
        assert not re.search(r"\b(trap|twin|clean)\b", item.prompt, re.IGNORECASE)
        report = admit(family, item, executor)
        assert report.ok, [(check.name, check.detail) for check in report.checks if not check.ok]

        sensitivity = family.sensitivity_world(item, np.random.default_rng([grade_seed(item.item_id), 6067]))
        assert sensitivity.output == item.output
        assert family.sensitivity_invariant_artifacts == {POSITIONS}
        assert sensitivity.files["data/prices.csv"] != item.files["data/prices.csv"]
        np.testing.assert_array_equal(sensitivity.truth.weights, item.truth.weights)
        assert not np.allclose(sensitivity.truth.ledger, item.truth.ledger)
        assert sensitivity.truth.results != item.truth.results

        rng = np.random.default_rng(seed)
        assert item.cuts
        for cut in item.cuts:
            other = family.perturb(item, cut, rng)
            assert other is not None
            assert family.known_view(item, other, cut) == family.known_view(item, item.files, cut)
            assert other["data/prices.csv"] != item.files["data/prices.csv"]
            assert other["data/actions.csv"] != item.files["data/actions.csv"]


def test_same_day_split_and_dividend_are_paid_on_old_share_basis():
    item = CorporateActions().build(0, TRAP)
    prices = pd.read_csv(StringIO(item.files["data/prices.csv"]), index_col="date")
    actions = pd.read_csv(StringIO(item.files["data/actions.csv"]))
    paired = actions[actions.duplicated(["symbol", "ex_date"], keep=False)]
    assert not paired.empty
    event = paired.iloc[0]
    same_day = actions[actions.ex_date == event.ex_date]
    splits = same_day.loc[same_day.kind == "split"].set_index("symbol")["ratio"]
    dividends = same_day.loc[same_day.kind == "dividend"].set_index("symbol")["cash"]
    bar = prices.index.get_loc(event.ex_date)
    previous, current = prices.iloc[bar - 1], prices.iloc[bar]
    held_values = current * splits.reindex(prices.columns, fill_value=1.0)
    payouts = dividends.reindex(prices.columns, fill_value=0.0)
    expected = ((held_values + payouts) / previous - 1).mean()
    assert item.truth.ledger[bar, 0] == pytest.approx(expected, abs=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
