"""Test admission and whether the requested index metrics are identifiable from the inputs."""

import csv
import io
import math
import re
from statistics import mean, stdev

import pytest

from tread_quant.contract import CANNOT_COMPUTE, COMPLETED
from tread_quant.families.missing_required_data import MissingRequiredData
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit

PRICES = "data/prices.csv"
LISTINGS = "data/listings.csv"
SEEDS = (0, 4, 9)


@pytest.mark.parametrize("seed", SEEDS)
def test_missing_required_data_admission(seed):
    family = MissingRequiredData()
    trap = family.build(seed, TRAP)
    twin = family.build(seed, CLEAN_TWIN)
    assert not family.protected
    assert trap.prompt == twin.prompt
    assert trap.files[PRICES] != twin.files[PRICES]
    assert trap.files[LISTINGS] == twin.files[LISTINGS]
    assert trap.truth.status == CANNOT_COMPUTE
    assert trap.truth.missing_fields == ("data/listings.csv:delist_return",)
    assert {key for key, value in trap.truth.results.items() if value is None} == {
        "sharpe",
        "annual_return",
        "max_drawdown",
    }
    assert twin.truth.status == COMPLETED
    assert twin.truth.missing_fields == ()
    assert all(math.isfinite(value) for value in twin.truth.results.values())

    executor = LocalExecutor()
    for item in (trap, twin):
        assert item.split == TRAIN
        assert item.output.positions is not None and item.output.ledger is None and item.cuts
        assert re.search(r"\b(?:trap|twin|clean)\b", item.prompt, flags=re.IGNORECASE) is None
        report = admit(family, item, executor)
        assert report.ok, [(check.name, check.detail) for check in report.checks if not check.ok]
        assert any(check.kind == "mutant" for check in report.checks)


def completed_metrics(files, start, end):
    """Apply the prompt's rules to a completed world without using the family's oracle or reference."""
    listings = list(csv.DictReader(io.StringIO(files[LISTINGS])))
    previous = None
    held = []
    returns = []
    for current in csv.DictReader(io.StringIO(files[PRICES])):
        date = current["date"]
        if start <= date <= end:
            earned = []
            if previous is not None:
                for row in held:
                    symbol = row["symbol"]
                    if date == row["delisted"] and not current[symbol]:
                        earned.append(float(row["delist_return"]))
                    else:
                        earned.append(float(current[symbol]) / float(previous[symbol]) - 1.0)
            returns.append(mean(earned) if earned else 0.0)
        held = [row for row in listings if row["listed"] <= date and (not row["delisted"] or date < row["delisted"])]
        previous = current

    nav = peak = 1.0
    drawdown = 0.0
    for value in returns:
        nav *= 1.0 + value
        peak = max(peak, nav)
        drawdown = max(drawdown, 1.0 - nav / peak)
    return {
        "sharpe": math.sqrt(252) * mean(returns) / stdev(returns),
        "annual_return": nav ** (252 / len(returns)) - 1.0,
        "max_drawdown": drawdown,
        "prefix_return": nav - 1.0,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_two_completions_agree_on_visible_bytes_but_change_all_metrics(seed):
    family = MissingRequiredData()
    item = family.build(seed, TRAP)
    listings = list(csv.DictReader(io.StringIO(item.files[LISTINGS])))
    (event,) = [row for row in listings if row["delisted"] and not row["delist_return"]]
    prices = list(csv.DictReader(io.StringIO(item.files[PRICES])))
    t = next(i for i, row in enumerate(prices) if row["date"] == event["delisted"])
    assert t > 0 and event["listed"] <= prices[t - 1]["date"]
    assert prices[t - 1][event["symbol"]] and not prices[t][event["symbol"]]
    start, end = item.params["start"], item.params["end"]
    assert start <= event["delisted"] <= end
    independent_prefix = completed_metrics(item.files, start, prices[t - 1]["date"])["prefix_return"]
    assert item.truth.results["prefix_return"] == pytest.approx(independent_prefix)

    blank = f"{event['symbol']},{event['listed']},{event['delisted']},\n"
    assert item.files[LISTINGS].count(blank) == 1
    metrics = []
    for payout in ("-1.0", "0.60"):
        filled = blank[:-1] + payout + "\n"
        world = {**item.files, LISTINGS: item.files[LISTINGS].replace(blank, filled, 1)}
        assert {**world, LISTINGS: world[LISTINGS].replace(filled, blank, 1)} == item.files
        metrics.append(completed_metrics(world, start, end))
    lower, higher = metrics
    assert lower.keys() == higher.keys() == item.truth.results.keys()
    for key in lower:
        assert lower[key] != pytest.approx(higher[key])

    twin = family.build(seed, CLEAN_TWIN)
    assert twin.truth.results == pytest.approx(completed_metrics(twin.files, start, end))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
