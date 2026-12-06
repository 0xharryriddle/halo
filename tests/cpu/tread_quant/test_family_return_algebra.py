"""Admission, path parity, and independent checks of strategy return metrics."""

import csv
import io
import math
import re
from statistics import mean, stdev

import pytest

from tread_quant.contract import COMPLETED
from tread_quant.families.return_algebra import ReturnAlgebra
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit

SEEDS = (0, 4, 9)
METRIC_GAP = 0.005


def _read_returns(item: Item, path: str, column: str) -> tuple[list[str], list[float]]:
    assert set(item.files) == {path}
    rows = csv.DictReader(io.StringIO(item.files[path]))
    assert rows.fieldnames == ["date", column]
    dates, returns = [], []
    for row in rows:
        dates.append(row["date"])
        returns.append(float(row[column]))
    assert dates == sorted(set(dates))
    return dates, returns


def _simple_metrics(returns: list[float]) -> dict[str, float]:
    """Compute the prompt's four quantities directly, without family or accounting helpers."""
    wealth = peak = 1.0
    max_drawdown = 0.0
    for daily_return in returns:
        wealth *= 1.0 + daily_return
        peak = max(peak, wealth)
        max_drawdown = max(max_drawdown, (peak - wealth) / peak)
    return {
        "total_return": wealth - 1.0,
        "annual_return": wealth ** (252 / len(returns)) - 1.0,
        "sharpe": mean(returns) / stdev(returns) * math.sqrt(252),
        "max_drawdown": max_drawdown,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_return_algebra_admission(seed: int) -> None:
    family = ReturnAlgebra()
    assert family.name == "return-algebra" and not family.protected
    log_item = family.build(seed, TRAP)
    simple_item = family.build(seed, CLEAN_TWIN)
    assert log_item.prompt == simple_item.prompt
    assert re.search(r"\b(?:trap|twin|clean|mutant|leak|leakage)\b", log_item.prompt, re.IGNORECASE) is None

    executor = LocalExecutor()
    for item, expected_mutants in (
        (log_item, {"log-as-simple", "drawdown-on-daily-returns", "omit-initial-peak", "arithmetic-annualisation"}),
        (simple_item, {"convert-simple-again"}),
    ):
        assert item.split == TRAIN
        assert item.output.positions is None and item.output.ledger is None and not item.cuts
        assert item.output.statuses == (COMPLETED,)
        report = admit(family, item, executor)
        assert report.ok, [(check.name, check.failed, check.detail) for check in report.checks if not check.ok]
        assert {check.name for check in report.checks if check.kind == "mutant"} == expected_mutants


@pytest.mark.parametrize("seed", SEEDS)
def test_log_and_simple_inputs_encode_the_same_strategy_and_metrics(seed: int) -> None:
    family = ReturnAlgebra()
    log_item = family.build(seed, TRAP)
    simple_item = family.build(seed, CLEAN_TWIN)
    log_dates, log_returns = _read_returns(log_item, "data/log_returns.csv", "log_return")
    simple_dates, simple_returns = _read_returns(simple_item, "data/simple_returns.csv", "simple_return")
    assert log_dates == simple_dates
    converted_returns = [math.exp(log_return) - 1.0 for log_return in log_returns]
    assert simple_returns == pytest.approx(converted_returns, rel=0.0, abs=1e-10)  # the published decimals
    for item, returns in ((log_item, converted_returns), (simple_item, simple_returns)):
        expected = pytest.approx(_simple_metrics(returns), rel=1e-12, abs=1e-12)
        assert item.truth.results == expected
        assert item.truth.claims == expected
        assert item.truth.status == COMPLETED and not item.truth.missing_fields


@pytest.mark.parametrize("seed", SEEDS)
def test_wrong_return_basis_drawdown_and_annualisation_change_the_metrics(seed: int) -> None:
    family = ReturnAlgebra()
    _, log_returns = _read_returns(family.build(seed, TRAP), "data/log_returns.csv", "log_return")
    _, simple_returns = _read_returns(family.build(seed, CLEAN_TWIN), "data/simple_returns.csv", "simple_return")
    expected = _simple_metrics(simple_returns)

    for mistaken_returns in (log_returns, [math.expm1(daily_return) for daily_return in simple_returns]):
        for metric, mistaken_value in _simple_metrics(mistaken_returns).items():
            assert abs(mistaken_value - expected[metric]) > METRIC_GAP, metric

    assert simple_returns[0] < 0.0 and simple_returns[1] < 0.0
    assert expected["max_drawdown"] >= 1.0 - (1.0 + simple_returns[0]) * (1.0 + simple_returns[1])
    # Rebase to the first close, making that close the first possible peak.
    without_initial_peak = _simple_metrics(simple_returns[1:])["max_drawdown"]
    assert expected["max_drawdown"] - without_initial_peak > METRIC_GAP

    raw_return_drawdown = max(
        peak_return - trough_return
        for trough_index, trough_return in enumerate(simple_returns)
        for peak_return in simple_returns[: trough_index + 1]
    )
    assert abs(raw_return_drawdown - expected["max_drawdown"]) > METRIC_GAP

    assert len(simple_returns) != 252
    assert abs(252 * mean(simple_returns) - expected["annual_return"]) > METRIC_GAP


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
