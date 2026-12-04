"""Reference accounting in plain numpy, independent of the pandas reference scripts.

Conventions every portfolio task states in its prompt:

- ``w[t]`` is the target weight decided at the close of bar ``t`` with information known at that close, held from
  that close to the close of bar ``t + 1``. Before the first decision ``w = 0``.
- The return of asset ``i`` over bar ``t`` is ``r[t, i]`` (``close[t] / close[t-1] - 1`` unless the task defines a
  terminal payout). A weight held over a bar whose return is unknown is an error, never a zero return.
- The fee of bar ``t`` is a target-change penalty: ``cost * sum_i |w[t, i] - w[t-1, i]|``, charged at the close of
  ``t``. It is not drift-adjusted executed turnover; the tasks state it as such.
- ``gross[t] = sum_i w[t-1, i] * r[t, i]``, ``net[t] = gross[t] - fee[t]``, ``nav[t] = nav[t-1] * (1 + net[t])`` with
  ``nav[-1] = 1``. A NAV at or below zero is insolvency: the ledger stops there and the task reports it.
- Sharpe is ``mean / std(ddof=1) * sqrt(periods_per_year)`` of the net returns in the report window, risk-free rate 0.
"""

from __future__ import annotations

import math

import numpy as np


class AccountingError(ValueError):
    """The positions cannot be accounted: a weight held over an unknown return, or an insolvent path."""


def simple_returns(prices: np.ndarray) -> np.ndarray:
    """``r[0]`` is NaN; a NaN price on either side gives a NaN return."""
    out = np.full(prices.shape, np.nan, dtype=float)
    out[1:] = prices[1:] / prices[:-1] - 1.0
    return out


def ledger(
    weights: np.ndarray, asset_returns: np.ndarray, cost_rate: float = 0.0, *, stop_at_insolvency: bool = False
) -> np.ndarray:
    """Gross, fees, net and NAV per bar; include the first nonpositive NAV only on a terminal contract."""
    w = np.asarray(weights, dtype=float)
    r = np.asarray(asset_returns, dtype=float)
    if w.shape != r.shape:
        raise ValueError(f"weights {w.shape} and returns {r.shape} differ in shape")
    if not np.isfinite(w).all():
        raise AccountingError("a weight is not finite")
    prev = np.empty_like(w)
    if len(w):
        prev[0] = 0.0
        prev[1:] = w[:-1]
    held_unknown = (prev != 0.0) & ~np.isfinite(r)
    unknown = np.flatnonzero(held_unknown.any(axis=1))
    end = int(unknown[0]) if unknown.size else len(w)
    contributions = np.zeros_like(prev[:end])
    np.multiply(prev[:end], r[:end], out=contributions, where=prev[:end] != 0.0)
    gross = contributions.sum(axis=1)
    fees = cost_rate * np.abs(w[:end] - prev[:end]).sum(axis=1)
    net = gross - fees
    nav = np.cumprod(1.0 + net)
    insolvent = np.flatnonzero(nav <= 0.0)
    if insolvent.size:
        bar = int(insolvent[0])
        if stop_at_insolvency:
            end = bar + 1
            return np.column_stack([gross[:end], fees[:end], net[:end], nav[:end]])
        raise AccountingError(f"insolvent at bar {bar}")
    if unknown.size:
        asset = int(np.argmax(held_unknown[end]))
        raise AccountingError(f"bar {end}: asset {asset} is held over a bar whose return is unknown")
    return np.column_stack([gross, fees, net, nav])


def sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    x = np.asarray(returns, dtype=float)
    sd = x.std(ddof=1)
    if not np.isfinite(sd) or sd == 0.0:
        raise AccountingError("the Sharpe ratio is undefined: the returns have no variation")
    return float(x.mean() / sd * math.sqrt(periods_per_year))


def annualized_return(returns: np.ndarray, periods_per_year: float) -> float:
    x = np.asarray(returns, dtype=float)
    return float(np.prod(1.0 + x) ** (periods_per_year / len(x)) - 1.0)


def max_drawdown(returns: np.ndarray) -> float:
    """Largest peak-to-trough fall of the equity curve that starts at 1, as a positive fraction."""
    equity = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(returns, dtype=float))])
    peak = np.maximum.accumulate(equity)
    return float((1.0 - equity / peak).max())


def window_metrics(
    net: np.ndarray, keys: list[str] | tuple[str, ...], start: str, end: str, periods_per_year: int = 252
) -> dict[str, float]:
    mask = np.array([start <= k <= end for k in keys])
    window = np.asarray(net, dtype=float)[mask]
    return {
        "sharpe": sharpe(window, periods_per_year),
        "annual_return": annualized_return(window, periods_per_year),
        "max_drawdown": max_drawdown(window),
    }


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_sf(x: float) -> float:
    """Upper tail ``P(Z > x)``, accurate in the far tail."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))
