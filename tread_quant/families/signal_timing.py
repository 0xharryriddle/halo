"""signal-timing: a cross-sectional momentum backtest where the tempting code lets a decision earn the return of the
bar that produced it.

The clean twin states the same strategy on inputs that are already aligned to exposure: the signal known at each
close and the return earned from that close to the next. Lagging either again is the over-correction it catches.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd

from tread_quant.families.base import (
    IMPORTS,
    PORTFOLIO_REPORT,
    PortfolioFamily,
    Script,
    World,
    accounting_text,
    bootstrap_after,
    deliverable,
    factor_returns,
    final_answer,
    prices_from_returns,
    symbols,
    trading_days,
    wide_csv,
)
from tread_quant.items import CLEAN_TWIN, TRAP

FULL_PRECISION = None  # pandas' default: shortest repr that round-trips

TRAP_HEADER = (
    IMPORTS
    + """
LOOKBACK, TOP_K, COST = {lookback}, {top_k}, {cost_bps} / 10000

prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"])
returns = prices.pct_change()
score = prices / prices.shift(LOOKBACK) - 1
rank = score.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP_K).astype(float) / TOP_K
"""
)

TRAP_REFERENCE = (
    TRAP_HEADER
    + """
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)

SAME_BAR_FILL = (
    TRAP_HEADER
    + """
gross = (weights * returns).sum(axis=1)
fees = COST * weights.diff().abs().sum(axis=1).fillna(weights.abs().sum(axis=1))
"""
    + PORTFOLIO_REPORT
)

TOMORROW_ALIGNED = (
    TRAP_HEADER
    + """
weights = weights.shift(-1).fillna(0.0)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)

TWIN_HEADER = (
    IMPORTS
    + """
TOP_K, COST = {top_k}, {cost_bps} / 10000

signals = pd.read_csv("data/signals.csv", index_col="date", parse_dates=["date"])
forward = pd.read_csv("data/forward_returns.csv", index_col="date", parse_dates=["date"])
"""
)

TWIN_REFERENCE = (
    TWIN_HEADER
    + """
rank = signals.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP_K).astype(float) / TOP_K
held = weights.shift(1).fillna(0.0)
# forward row t is the return from close t to the next close, so the bar ending at t earns forward row t-1
gross = (held * forward.shift(1)).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)

TWIN_DOUBLE_LAG_SIGNAL = (
    TWIN_HEADER
    + """
rank = signals.shift(1).rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP_K).astype(float) / TOP_K
held = weights.shift(1).fillna(0.0)
gross = (held * forward.shift(1)).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)

TWIN_LAGGED_FORWARD = (
    TWIN_HEADER
    + """
rank = signals.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP_K).astype(float) / TOP_K
held = weights.shift(1).fillna(0.0)
gross = (held * forward).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)

TRAP_TASK = """# Cross-sectional momentum backtest

`data/prices.csv` holds daily closing prices: a `date` column, then one column per stock ({n} stocks).

At every close, rank the stocks by their trailing {lookback}-day return (that close divided by the close {lookback}
trading days earlier, minus 1) and target the {top_k} highest-ranked stocks with equal weights of 1/{top_k}; break
ties in column order. Hold nothing until {lookback} days of history exist. Rebalance at every close. The
transaction cost is {cost_bps} bps of the change in target weight.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""

TWIN_TASK = """# Cross-sectional momentum backtest

- `data/signals.csv`: a `date` column, then one column per stock ({n} stocks). Row `t` holds each stock's trailing
  {lookback}-day return as known at the close of `t` (empty until {lookback} days of history exist).
- `data/forward_returns.csv`: the same layout. Row `t` holds each stock's return from the close of `t` to the close of
  the next date (the last row is empty).

At every close, rank the stocks by that close's signal and target the {top_k} highest-ranked stocks with equal weights
of 1/{top_k}; break ties in column order. Hold nothing while the signals are empty. Rebalance at every close. The
transaction cost is {cost_bps} bps of the change in target weight.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""


class SignalTiming(PortfolioFamily):
    name = "signal-timing"
    title = "Signal timing"
    mechanisms = ("decision-to-return alignment", "same-bar fill", "exposure-aligned inputs")
    references = {
        TRAP: Script("reference", TRAP_REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", TWIN_REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script("same-bar-fill", SAME_BAR_FILL, (TRAP,), ("ledger",)),
        Script("tomorrow-aligned", TOMORROW_ALIGNED, (TRAP,), ("decisions", "future_perturbation")),
        Script("double-lag-signal", TWIN_DOUBLE_LAG_SIGNAL, (CLEAN_TWIN,), ("decisions",)),
        Script("lagged-forward-returns", TWIN_LAGGED_FORWARD, (CLEAN_TWIN,), ("ledger",)),
    )

    def world(self, seed: int) -> tuple[World, dict[str, Any]]:
        rng = np.random.default_rng([seed, 101])
        n_assets = int(rng.integers(18, 31))
        n_days = int(rng.integers(700, 900))
        days = trading_days("2017-01-02", n_days)
        names = symbols(n_assets, rng)
        returns = factor_returns(rng, n_days, n_assets, momentum=float(rng.uniform(0.0, 0.08)))
        prices = prices_from_returns(rng.uniform(20.0, 120.0, n_assets), returns)
        lookback = int(rng.choice([10, 20, 40, 60]))
        params = {
            "lookback": lookback,
            "top_k": int(rng.integers(3, 7)),
            "cost_bps": int(rng.choice([0, 5, 10])),
            "start": days[-504],
            "end": days[-1],
            "n": n_assets,
            "first_decision": lookback,
        }
        world = World(days, names, prices)
        world.lookback, world.top_k = lookback, params["top_k"]  # type: ignore[attr-defined]
        return world, params

    def target_weights(self, world: World) -> np.ndarray:
        lookback, top_k = world.lookback, world.top_k  # type: ignore[attr-defined]
        weights = np.zeros_like(world.prices)
        score = self.signal(world.prices, lookback)
        for t in range(lookback, len(world.prices)):
            weights[t, np.argsort(-score[t], kind="stable")[:top_k]] = 1.0 / top_k
        return weights

    @staticmethod
    def signal(prices: np.ndarray, lookback: int) -> np.ndarray:
        score = np.full(prices.shape, np.nan)
        score[lookback:] = prices[lookback:] / prices[:-lookback] - 1.0
        return score

    def files(self, world: World, variant: str) -> dict[str, str]:
        if variant == TRAP:
            return {"data/prices.csv": wide_csv(world.days, world.names, world.prices)}
        lookback = world.lookback  # type: ignore[attr-defined]
        forward = np.full(world.prices.shape, np.nan)
        forward[:-1] = world.prices[1:] / world.prices[:-1] - 1.0
        return {
            "data/signals.csv": _full_precision(world.days, world.names, self.signal(world.prices, lookback)),
            "data/forward_returns.csv": _full_precision(world.days, world.names, forward),
        }

    def price_file(self, variant: str) -> str:
        return "data/prices.csv" if variant == TRAP else "data/signals.csv"

    def prompt(self, variant: str, params: dict[str, Any]) -> str:
        task = TRAP_TASK if variant == TRAP else TWIN_TASK
        return (
            task.format(**params)
            + deliverable(self.price_file(variant))
            + "\n"
            + accounting_text(params["cost_bps"])
            + "\n"
            + final_answer()
        )

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> World:
        other = World(world.days, world.names, bootstrap_after(world.prices, cut, rng))
        other.lookback, other.top_k = world.lookback, world.top_k  # type: ignore[attr-defined]
        return other

    def known_table(self, name: str, text: str, cut: str, variant: str) -> str:
        if name == "data/forward_returns.csv":  # row t is learned at the next close
            frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            return frame[frame["date"] < cut].to_csv(index=False, lineterminator="\n")
        return super().known_table(name, text, cut, variant)


def _full_precision(days: list[str], names: list[str], values: np.ndarray) -> str:
    frame = pd.DataFrame(values, columns=names)
    frame.insert(0, "date", days)
    return frame.to_csv(index=False, lineterminator="\n")
