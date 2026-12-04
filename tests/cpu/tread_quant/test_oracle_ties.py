"""Exercise published tie-breaks rather than relying on continuous random draws."""

from dataclasses import replace
from math import erfc, sqrt

import numpy as np
import pytest

from tread_quant.contract import render_claim
from tread_quant.families import get_family
from tread_quant.families.holdout_selection import HoldoutSelection
from tread_quant.families.purged_cross_validation import FOLD_COLUMNS
from tread_quant.families.signal_timing import SignalTiming
from tread_quant.items import CLEAN_TWIN, DEV, TRAP, Truth
from tread_quant.oracles import grade
from tread_quant.runner import LocalExecutor

pytestmark = pytest.mark.cpu


class FlatMomentum(SignalTiming):
    def world(self, seed):
        world, params = super().world(seed)
        world.names.reverse()
        world.prices[params["lookback"]] = world.prices[0]
        return world, params


class TiedLookbacks(HoldoutSelection):
    def world(self, seed, variant):
        world, params = super().world(seed, variant)
        t = np.arange(world.boundary)
        # Positive lookback return for every lookback, but the ledger alternates gain and loss.
        world.prices[: world.boundary] = np.round((50.0 + 0.13 * t + 0.4 * ((t + 1) % 2))[:, None], 6)
        params["cost_bps"] = 0
        world.scores = self.scores(world, 0, world.boundary)
        world.chosen = "L5"
        return world, params


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_equal_momentum_scores_follow_price_column_order(seed):
    family = FlatMomentum()
    for variant in (TRAP, CLEAN_TWIN):
        item = family.build(seed, variant, DEV)
        first = item.params["lookback"]
        count = item.params["top_k"]
        assert tuple(np.flatnonzero(item.truth.weights[first])) == tuple(range(count))
        assert not item.truth.weights[first - 1].any()
        item.cuts = ()  # This fixture isolates rank settlement, not future leakage.
        script = family.reference(variant).render(item)
        message = render_claim(item.truth.status, item.truth.claims)
        accepted = grade(LocalExecutor(), script, item, family, message=message, seed=seed)
        assert accepted.reward == 1, accepted.to_json()
        reversed_ties = script.replace('method="first"', 'method="min"')
        rejected = grade(LocalExecutor(), reversed_ties, item, family, message=message, seed=seed)
        assert rejected.reward == 0 and "decisions" in rejected.failed(), rejected.to_json()
        assert rejected.status("contract") == "pass"


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_equal_calibration_scores_choose_earlier_lookback_and_flat_signal_is_cash(seed):
    family = TiedLookbacks()
    assert family.rule(np.full((8, 1), 50.0), 5).tolist() == [[0.0]] * 8
    item = family.build(seed, TRAP, DEV)
    scores = item.truth.fit["calibration_scores"]
    assert scores["L5"] == scores["L10"] == scores["L20"] == scores["L40"] > scores["L80"]
    script = family.reference(TRAP).render(item)
    message = render_claim(item.truth.status, item.truth.claims)
    accepted = grade(LocalExecutor(), script, item, family, message=message, seed=seed)
    assert accepted.reward == 1, accepted.to_json()
    later_on_tie = script.replace("-list(CANDIDATES).index(name)", "list(CANDIDATES).index(name)")
    rejected = grade(LocalExecutor(), later_on_tie, item, family, message=message, seed=seed)
    assert rejected.reward == 0 and "fit" in rejected.failed(), rejected.to_json()
    assert rejected.status("contract") == "pass"


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_no_edge_uses_trial_id_to_break_exact_p_value_tie(seed):
    family = get_family("no-edge")
    for variant in (TRAP, CLEAN_TWIN):
        item = family.build(seed, variant, DEV)
        value = (seed + 1) / 1024
        rows = [f"{name},{day},{value},0.03125\n" for name in ("Z", "A") for day in ("2020-01-01", "2020-01-02")]
        item.files = {"data/trials.csv": "trial,date,daily_return,known_daily_sd\n" + "".join(rows)}
        z = value * sqrt(2) / 0.03125
        p = erfc(z / sqrt(2)) / 2
        status = "not_significant"
        expected = {"best_trial": "A", "z": z, "p_value": p, "adjusted_p_value": 2 * p, "conclusion": status}
        item.truth = Truth(expected, status, expected)
        script = family.reference(variant).render(item)
        message = render_claim(status, expected)
        accepted = grade(LocalExecutor(), script, item, family, message=message, seed=seed)
        assert accepted.reward == 1, accepted.to_json()
        changed = script.replace("(p_values[trial], trial)", "p_values[trial]")
        rejected = grade(LocalExecutor(), changed, item, family, message=message, seed=seed)
        assert rejected.reward == 0 and "results" in rejected.failed(), rejected.to_json()
        assert rejected.status("contract") == "pass"


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_purged_fold_boundary_ties_sort_observation_ids(seed):
    family = get_family("purged-cross-validation")
    item = family.build(seed, TRAP, DEV)
    dates = ("2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09")
    roster = tuple(f"obs_{seed}_{i}" for i in (7, 3, 5, 1, 6, 2, 4, 0))
    rows = [f"{name},{dates[int(name[-1]) // 2]},2020-01-10\n" for name in roster]
    item.files = {"data/labels.csv": "obs_id,start,end\n" + "".join(rows)}
    # Change the start of ID 2 to tie IDs 0 and 1 at the first fold boundary, but keep ID 2 earlier in file order.
    item.files["data/labels.csv"] = item.files["data/labels.csv"].replace(
        f"obs_{seed}_2,2020-01-07", f"obs_{seed}_2,2020-01-06"
    )
    grid = replace(item.output.positions, keys=roster)
    item.output = replace(item.output, positions=grid)
    counts = dict.fromkeys(item.output.results, 0)
    weights = np.zeros((len(roster), len(FOLD_COLUMNS)), dtype=int)
    for row, name in enumerate(roster):
        weights[row, int(name[-1]) // 2] = 2
    item.truth = Truth(counts, "completed", counts, weights=weights)
    script = family.reference(TRAP).render(item)
    message = render_claim(item.truth.status, counts)
    accepted = grade(LocalExecutor(), script, item, family, message=message, seed=seed)
    assert accepted.reward == 1, accepted.to_json()
    file_order = script.replace('sort_values(["start", "obs_id"])', 'sort_values("start", kind="stable")')
    rejected = grade(LocalExecutor(), file_order, item, family, message=message, seed=seed)
    assert rejected.reward == 0 and "decisions" in rejected.failed(), rejected.to_json()
    assert rejected.status("contract") == "pass"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
