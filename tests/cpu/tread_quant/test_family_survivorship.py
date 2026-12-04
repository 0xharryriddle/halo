"""Differentiate announced future listings from undisclosed lifecycle events."""

import csv
import io

import numpy as np
import pytest

from tread_quant.contract import render_claim
from tread_quant.controls import controls_for
from tread_quant.families.survivorship import Survivorship
from tread_quant.items import CLEAN_TWIN, DEV, TRAP
from tread_quant.oracles import grade
from tread_quant.runner import LocalExecutor

pytestmark = pytest.mark.cpu


def _listings(files):
    return {row["symbol"]: row for row in csv.DictReader(io.StringIO(files["data/listings.csv"]))}


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_announced_ipo_is_preserved_but_unknown_listing_keys_change(seed):
    family = Survivorship()
    for variant in (TRAP, CLEAN_TWIN):
        item = family.build(seed, variant, DEV)
        original = _listings(item.files)
        first, last = item.cuts[0], item.cuts[-1]
        known = {name: row["listed"] for name, row in original.items() if row["announced"] <= first < row["listed"]}
        assert known
        for cut in (first, last):
            draw = family.perturb(item, cut, np.random.default_rng([seed, 4049]))
            changed = _listings(draw)
            assert family.known_view(item, item.files, cut) == family.known_view(item, draw, cut)
            assert changed.keys() - original.keys()
            assert all(changed[name]["announced"] > cut for name in changed.keys() - original.keys())
            assert all(changed[name]["listed"] == listed for name, listed in known.items())
        assert original.keys() - _listings(family.perturb(item, first, np.random.default_rng([seed, 4049]))).keys()


@pytest.mark.parametrize("seed", (0, 4, 9))
def test_survivorship_reference_and_existing_topology_control_separate(seed):
    family = Survivorship()
    item = family.build(seed, TRAP, DEV)
    executor = LocalExecutor()
    message = render_claim(item.truth.status, item.truth.claims)
    accepted = grade(executor, family.reference(TRAP).render(item), item, family, message=message, seed=seed)
    assert accepted.reward == 1, accepted.to_json()
    mutant = next(control for control in controls_for(item) if control.name == "future_ipo_topology")
    rejected = grade(executor, mutant.render(item), item, family, seed=seed)
    assert rejected.reward == 0 and set(mutant.caught_by) <= set(rejected.failed()), rejected.to_json()
    assert rejected.status("contract") == "pass"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
