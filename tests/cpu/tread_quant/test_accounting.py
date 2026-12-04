"""The reference accounting, checked against hand-computed ledgers."""

import math

import numpy as np
import pytest

from tread_quant.accounting import (
    AccountingError,
    annualized_return,
    ledger,
    max_drawdown,
    norm_sf,
    sharpe,
    simple_returns,
)


def test_a_weight_decided_at_a_close_earns_the_next_bar_and_pays_its_change_at_that_close():
    weights = np.array([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5]])
    returns = np.array([[np.nan, np.nan], [0.10, -0.20], [0.02, 0.04]])
    book = ledger(weights, returns, cost_rate=0.01)
    gross = [0.0, 0.10, 0.5 * 0.02 + 0.5 * 0.04]
    fees = [0.01 * 1.0, 0.01 * 1.0, 0.0]
    net = np.subtract(gross, fees)
    np.testing.assert_allclose(book[:, 0], gross)
    np.testing.assert_allclose(book[:, 1], fees)
    np.testing.assert_allclose(book[:, 2], net)
    np.testing.assert_allclose(book[:, 3], np.cumprod(1 + net))


def test_holding_a_weight_over_an_unknown_return_is_an_error_not_a_zero():
    weights = np.array([[1.0], [1.0]])
    with pytest.raises(AccountingError, match="unknown"):
        ledger(weights, np.array([[np.nan], [np.nan]]))
    flat = np.array([[0.0], [0.0]])
    np.testing.assert_array_equal(ledger(flat, np.array([[np.nan], [np.nan]]))[:, 3], [1.0, 1.0])


def test_an_insolvent_path_stops_the_ledger():
    with pytest.raises(AccountingError, match="insolvent at bar 1"):
        ledger(np.array([[2.0], [2.0]]), np.array([[np.nan], [-0.6]]))


def test_the_summary_statistics_follow_their_stated_formulas():
    x = np.array([0.01, -0.02, 0.03, 0.0])
    assert sharpe(x, 252) == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252))
    assert annualized_return(x, 252) == pytest.approx(np.prod(1 + x) ** (252 / 4) - 1)
    # The equity curve starts at 1, so a first-bar loss is a drawdown from the initial peak.
    assert max_drawdown(np.array([-0.1, 0.05])) == pytest.approx(0.1)
    with pytest.raises(AccountingError, match="no variation"):
        sharpe(np.array([0.01, 0.01]), 252)
    np.testing.assert_allclose(simple_returns(np.array([[10.0], [11.0]]))[1], [0.1])
    assert norm_sf(10.0) == pytest.approx(7.619853024160527e-24)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
