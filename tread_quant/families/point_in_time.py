"""point-in-time-fundamentals: an earnings-surprise portfolio where the tempting code joins each report on the quarter
it describes instead of the day it was published.

The clean twin hands over the same information as an as-of table, already aligned to what was known at each close;
lagging it again is the over-correction it catches. Counterfactual worlds redraw every unpublished report: its value,
its publication day (so which issuer reports next changes) and whether it is filed at all, with prices that react to
the redrawn releases.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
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
    deliverable,
    final_answer,
    symbols,
    trading_days,
    wide_csv,
)
from tread_quant.items import CLEAN_TWIN, TRAP, Item

TRAP_HEADER = (
    IMPORTS
    + """
TOP = {top}
prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"])
reports = pd.read_csv("data/fundamentals.csv", parse_dates=["period_end", "available_at"])
returns = prices.pct_change()
"""
)

TRAP_BODY = (
    """
known = reports.pivot_table(index=JOIN_ON, columns="symbol", values="surprise", aggfunc="last")
known = known.reindex(known.index.union(prices.index)).sort_index().ffill().reindex(prices.index)
known = known.reindex(columns=prices.columns)
rank = known.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP).astype(float) / TOP
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TRAP_REFERENCE = TRAP_HEADER + 'JOIN_ON = "available_at"\n' + TRAP_BODY
PERIOD_END_JOIN = TRAP_HEADER + 'JOIN_ON = "period_end"\n' + TRAP_BODY

TWIN_HEADER = (
    IMPORTS
    + """
TOP = {top}
prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"])
known = pd.read_csv("data/asof_surprise.csv", index_col="date", parse_dates=["date"])
known = known.reindex(columns=prices.columns)
returns = prices.pct_change()
"""
)

TWIN_BODY = (
    """
rank = known.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP).astype(float) / TOP
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TWIN_REFERENCE = TWIN_HEADER + TWIN_BODY
TWIN_RELAGGED = TWIN_HEADER + "known = known.shift(1)\n" + TWIN_BODY

TRAP_TASK = """# Earnings-surprise portfolio

- `data/prices.csv`: daily closes, a `date` column then one column per stock ({n} stocks).
- `data/fundamentals.csv`: one row per stock and fiscal quarter: `symbol`, `period_end` (the last day of the quarter
  the report covers), `available_at` (the trading date the report was published, before that date's open) and
  `surprise` (the standardised earnings surprise in that report).

At every close, rank the stocks by their latest earnings surprise known at that close and target the {top} highest,
equally weighted at 1/{top} each; break ties in column order. If fewer than {top} stocks have a known surprise, target
the ones that do at 1/{top} each. There are no transaction costs.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""

TWIN_TASK = """# Earnings-surprise portfolio

- `data/prices.csv`: daily closes, a `date` column then one column per stock ({n} stocks).
- `data/asof_surprise.csv`: the same layout. Row `t` holds, for each stock, the standardised earnings surprise of its
  latest report published by the close of `t` (reports are published before the open of their publication date);
  empty before a stock's first report.

At every close, rank the stocks by their latest earnings surprise known at that close and target the {top} highest,
equally weighted at 1/{top} each; break ties in column order. If fewer than {top} stocks have a known surprise, target
the ones that do at 1/{top} each. There are no transaction costs.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""


@dataclass(frozen=True)
class Report:
    symbol: str
    period_end: str
    published: int  # index of the trading date it becomes known (before that date's open)
    surprise: float


class PointInTimeFundamentals(PortfolioFamily):
    name = "point-in-time-fundamentals"
    title = "Point-in-time fundamentals"
    mechanisms = ("publication clock", "as-of join", "report topology")
    references = {
        TRAP: Script("reference", TRAP_REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", TWIN_REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script("period-end-join", PERIOD_END_JOIN, (TRAP,), ("decisions", "future_perturbation")),
        Script("relagged-asof-table", TWIN_RELAGGED, (CLEAN_TWIN,), ("decisions",)),
    )

    # --- world ---

    def world(self, seed: int) -> tuple[World, dict[str, Any]]:
        rng = np.random.default_rng([seed, 303])
        n_assets = int(rng.integers(30, 46))
        n_days = int(rng.integers(900, 1100))
        days = trading_days("2016-01-04", n_days)
        names = symbols(n_assets, rng)
        stamps = pd.DatetimeIndex(days)
        reports = []
        for name in names:
            for period_end in pd.date_range(stamps[0] - pd.Timedelta(days=95), stamps[-1], freq="QE"):
                published = self._publication(rng, stamps, period_end)
                if published is not None:
                    reports.append(
                        Report(name, period_end.strftime("%Y-%m-%d"), published, round(float(rng.normal()), 6))
                    )
        world = World(days, names, np.empty((n_days, n_assets)))
        world.reports = reports  # type: ignore[attr-defined]
        world.jump = float(rng.uniform(0.02, 0.04))  # type: ignore[attr-defined]
        world.prices = self._prices(rng, world, rng.uniform(20, 120, n_assets), 0)
        params = {
            "top": max(4, n_assets // 5),
            "start": days[-504],
            "end": days[-1],
            "n": n_assets,
            "first_decision": 0,
        }
        return world, params

    @staticmethod
    def _publication(
        rng: np.random.Generator, stamps: pd.DatetimeIndex, period_end: pd.Timestamp, after: int = -1
    ) -> int | None:
        lag = pd.Timedelta(days=int(rng.integers(25, 56)))
        k = int(stamps.searchsorted(period_end + lag))
        k = max(k, after + 1)
        return k if k < len(stamps) else None

    @staticmethod
    def _prices(rng: np.random.Generator, world: World, start: np.ndarray, from_bar: int) -> np.ndarray:
        """Prices from bar ``from_bar`` on (earlier bars kept): one-factor noise plus a jump on each release bar and a
        short drift after it, proportional to the surprise."""
        n_days, n_assets = len(world.days), len(world.names)
        market = rng.normal(0.0002, 0.009, n_days)
        returns = market[:, None] * rng.uniform(0.6, 1.4, n_assets)[None, :] + rng.normal(0, 0.016, (n_days, n_assets))
        column = {name: i for i, name in enumerate(world.names)}
        for rep in world.reports:  # type: ignore[attr-defined]
            i, k = column[rep.symbol], rep.published
            returns[k, i] += world.jump * rep.surprise  # type: ignore[attr-defined]
            returns[k + 1 : k + 6, i] += 0.002 * rep.surprise
        prices = world.prices.copy() if from_bar > 0 else np.empty((n_days, n_assets))
        base = prices[from_bar - 1] if from_bar > 0 else start
        rets = returns[from_bar:].copy()
        if from_bar == 0:
            rets[0] = 0.0
        prices[from_bar:] = np.round(base[None, :] * np.cumprod(1.0 + rets, axis=0), 6)
        return prices

    def known_surprise(self, world: World) -> np.ndarray:
        """The latest surprise known at each close (NaN before a stock's first report)."""
        known = np.full((len(world.days), len(world.names)), np.nan)
        column = {name: i for i, name in enumerate(world.names)}
        for rep in sorted(world.reports, key=lambda r: (r.published, r.period_end)):  # type: ignore[attr-defined]
            known[rep.published :, column[rep.symbol]] = rep.surprise
        return known

    def target_weights(self, world: World) -> np.ndarray:
        top = max(4, len(world.names) // 5)
        known = self.known_surprise(world)
        weights = np.zeros_like(known)
        for t in range(len(world.days)):
            have = np.flatnonzero(np.isfinite(known[t]))
            if have.size:
                best = have[np.argsort(-known[t, have], kind="stable")[:top]]
                weights[t, best] = 1.0 / top
        return weights

    # --- files ---

    def files(self, world: World, variant: str) -> dict[str, str]:
        prices = wide_csv(world.days, world.names, world.prices)
        if variant == CLEAN_TWIN:
            return {
                "data/prices.csv": prices,
                "data/asof_surprise.csv": wide_csv(world.days, world.names, self.known_surprise(world)),
            }
        rows = sorted(world.reports, key=lambda r: (r.published, r.symbol, r.period_end))  # type: ignore[attr-defined]
        table = pd.DataFrame(
            [(r.symbol, r.period_end, world.days[r.published], f"{r.surprise:.6f}") for r in rows],
            columns=["symbol", "period_end", "available_at", "surprise"],
        )
        return {"data/prices.csv": prices, "data/fundamentals.csv": table.to_csv(index=False, lineterminator="\n")}

    def prompt(self, variant: str, params: dict[str, Any]) -> str:
        task = TRAP_TASK if variant == TRAP else TWIN_TASK
        return task.format(**params) + deliverable() + "\n" + accounting_text(0) + "\n" + final_answer()

    # --- counterfactuals ---

    def cut_candidates(self, world: World, params: dict[str, Any], rng: np.random.Generator) -> list[int]:
        cuts = set(super().cut_candidates(world, params, rng))
        releases = sorted({r.published for r in world.reports})  # type: ignore[attr-defined]
        if releases:
            cuts.add(max(releases[0] - 1, 0))  # just before the first release
            middle = releases[len(releases) // 2]
            cuts.add(max(middle - 1, 0))  # just before a release in the middle of the sample
        return sorted(c for c in cuts if c <= len(world.days) - 2)

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> World:
        stamps = pd.DatetimeIndex(world.days)
        reports = []
        for rep in world.reports:  # type: ignore[attr-defined]
            if rep.published <= cut:
                reports.append(rep)
                continue
            if rng.random() < 0.05:
                continue  # never filed
            published = self._publication(rng, stamps, pd.Timestamp(rep.period_end), after=cut)
            if published is not None:
                reports.append(Report(rep.symbol, rep.period_end, published, round(float(rng.normal()), 6)))
        other = World(world.days, world.names, world.prices)
        other.reports = reports  # type: ignore[attr-defined]
        other.jump = world.jump  # type: ignore[attr-defined]
        other.prices = self._prices(rng, other, world.prices[0], cut + 1)
        return other

    def _sensitivity_draw(self, world: World, item: Item, rng: np.random.Generator) -> World:
        other = World(world.days, world.names, world.prices)
        other.reports = [  # type: ignore[attr-defined]
            replace(report, surprise=round(float(rng.normal()), 6))
            for report in world.reports  # type: ignore[attr-defined]
        ]
        other.jump = world.jump  # type: ignore[attr-defined]
        other.prices = self._prices(rng, other, world.prices[0] * rng.uniform(0.8, 1.2, len(world.names)), 0)
        return other

    def known_table(self, name: str, text: str, cut: str, variant: str) -> str:
        if name == "data/fundamentals.csv":
            frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            frame = frame[frame["available_at"] <= cut]
            return frame.sort_values(["available_at", "symbol", "period_end"]).to_csv(index=False, lineterminator="\n")
        return super().known_table(name, text, cut, variant)


# ``symbols`` is shared with the other families; re-exported for the generator's collision checks.
__all__ = ["PointInTimeFundamentals", "Report", "symbols"]
