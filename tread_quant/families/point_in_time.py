"""Rank the latest earnings reports known at exact closes, or use their already aligned snapshot."""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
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

REPORTS = "data/fundamentals.csv"
REPORT_COLUMNS = ("report_id", "symbol", "period_end", "available_at", "surprise")
BOUNDARY_BAR = 5
PIT_REPORT = PORTFOLIO_REPORT.replace('index_label="date", date_format="%Y-%m-%d"', 'index_label="close_utc"')

TRAP_HEADER = (
    IMPORTS
    + """
TOP = {top}
prices = pd.read_csv("data/prices.csv", index_col="close_utc", float_precision="round_trip")
closes = pd.to_datetime(prices.index, format="ISO8601", utc=True).astype("datetime64[ns, UTC]")
reports = pd.read_csv("data/fundamentals.csv", float_precision="round_trip")
for column in ("period_end", "available_at"):
    reports[column] = pd.to_datetime(reports[column], format="ISO8601", utc=True).astype("datetime64[ns, UTC]")
reports = reports.sort_values("available_at", kind="stable")
returns = prices.pct_change()
"""
)

TRAP_TARGETS = """
known = reports.pivot_table(index=JOIN_ON, columns="symbol", values="surprise", aggfunc="last")
known = known.reindex(known.index.union(closes)).sort_index().ffill().reindex(closes)
known = known.set_axis(prices.index).reindex(columns=prices.columns)
rank = known.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP).astype(float) / TOP
"""

GROSS = """
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""

TRAP_REFERENCE = TRAP_HEADER + 'JOIN_ON = "available_at"\n' + TRAP_TARGETS + GROSS + PIT_REPORT
PERIOD_END_JOIN = TRAP_HEADER + 'JOIN_ON = "period_end"\n' + TRAP_TARGETS + GROSS + PIT_REPORT
ROUNDED_RELEASE = TRAP_REFERENCE.replace(
    'JOIN_ON = "available_at"',
    'reports["available_at"] = reports["available_at"].dt.floor("s")\nJOIN_ON = "available_at"',
)

TWIN_HEADER = (
    IMPORTS
    + """
TOP = {top}
prices = pd.read_csv("data/prices.csv", index_col="close_utc", float_precision="round_trip")
known = pd.read_csv("data/asof_surprise.csv", index_col="close_utc", float_precision="round_trip")
known = known.reindex(columns=prices.columns)
returns = prices.pct_change()
"""
)

TWIN_TARGETS = """
rank = known.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP).astype(float) / TOP
"""

TWIN_REFERENCE = TWIN_HEADER + TWIN_TARGETS + GROSS + PIT_REPORT
TWIN_RELAGGED = TWIN_HEADER + "known = known.shift(1)\n" + TWIN_TARGETS + GROSS + PIT_REPORT

TRAP_TASK = """# Earnings-surprise portfolio

- `data/prices.csv`: daily closes, a `close_utc` column (the exact UTC timestamp of each close), then one
  column per stock ({n} stocks). Copy `close_utc` without rounding or reformatting.
- `data/fundamentals.csv`: `report_id` (unique), `symbol`, `period_end` (the fiscal quarter the report covers),
  `available_at` (the exact publication instant, with an explicit UTC offset), and `surprise` (standardised
  earnings surprise). The rows may be unordered; multiple versions may cover an earlier quarter. No two reports
  of the same stock share a publication instant. A report is known at a close exactly when
  `available_at <= close_utc` as absolute instants; the latest is the one with the greatest admissible `available_at`.

At every close, rank the stocks by their latest earnings surprise known at that close and target the {top} highest,
equally weighted at 1/{top} each; break ties in column order. If fewer than {top} stocks have a known surprise, target
the ones that do at 1/{top} each. There are no transaction costs.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""

TWIN_TASK = """# Earnings-surprise portfolio

- `data/prices.csv`: daily closes, a `close_utc` column (the exact UTC timestamp of each close), then one
  column per stock ({n} stocks). Copy `close_utc` without rounding or reformatting.
- `data/asof_surprise.csv`: the same layout. Row `t` holds each stock's latest surprise published at or before
  that exact close, or an empty cell before its first report.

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
    published: int  # index of the first trading close at or after available_at
    surprise: float
    available_at: str
    report_id: str

    @property
    def instant(self) -> datetime:
        return datetime.fromisoformat(self.available_at)


def _report(
    rng: np.random.Generator,
    days: list[str],
    symbol: str,
    period_end: str,
    published: int,
    surprise: float,
    release: datetime | None = None,
    offset_hours: int | None = None,
) -> Report:
    instant = release if release is not None else datetime.fromisoformat(days[published]) - timedelta(hours=2)
    hour = int(rng.choice((-5, 0, 9))) if offset_hours is None else offset_hours
    local = instant.astimezone(timezone(timedelta(hours=hour))).isoformat()
    return Report(symbol, period_end, published, surprise, local, f"r{rng.bytes(8).hex()}")


class PointInTimeFundamentals(PortfolioFamily):
    name = "point-in-time-fundamentals"
    title = "Point-in-time fundamentals"
    mechanisms = ("publication clock", "as-of join", "report topology")
    key_column = "close_utc"
    references = {
        TRAP: Script("reference", TRAP_REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", TWIN_REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script("period-end-join", PERIOD_END_JOIN, (TRAP,), ("decisions", "future_perturbation")),
        Script("round-release-to-second", ROUNDED_RELEASE, (TRAP,), ("decisions",)),
        Script("relagged-asof-table", TWIN_RELAGGED, (CLEAN_TWIN,), ("decisions",)),
    )

    # --- world ---

    def world(self, seed: int) -> tuple[World, dict[str, Any]]:
        rng = np.random.default_rng([seed, 303])
        n_assets = int(rng.integers(30, 46))
        n_days = int(rng.integers(900, 1100))
        sessions = trading_days("2016-01-04", n_days)
        days = [f"{day}T20:00:00.500000Z" for day in sessions]
        names = rng.permutation(symbols(n_assets, rng)).tolist()
        stamps = pd.DatetimeIndex(sessions)
        top = max(4, n_assets // 5)
        names[top - 1 : top + 1] = sorted(names[top - 1 : top + 1], reverse=True)
        close = datetime.fromisoformat(days[BOUNDARY_BAR])
        microsecond = timedelta(microseconds=1)
        reports = [
            _report(rng, days, name, "2015-09-30", BOUNDARY_BAR, 4.0, close - microsecond) for name in names[: top - 1]
        ]
        reports.extend(
            _report(rng, days, name, "2015-09-30", BOUNDARY_BAR, 2.0, close, 9) for name in names[top - 1 : top + 1]
        )
        reports.append(_report(rng, days, names[top + 1], "2015-09-30", BOUNDARY_BAR + 1, 9.0, close + microsecond))
        for name in names:
            for period_end in pd.date_range(stamps[0] - pd.Timedelta(days=95), stamps[-1], freq="QE"):
                published = self._publication(rng, stamps, period_end)
                if published is not None:
                    surprise = round(float(rng.normal()), 6)
                    reports.append(_report(rng, days, name, period_end.strftime("%Y-%m-%d"), published, surprise))
        world = World(days, names, np.empty((n_days, n_assets)))
        world.reports = reports  # type: ignore[attr-defined]
        world.jump = float(rng.uniform(0.02, 0.04))  # type: ignore[attr-defined]
        world.prices = self._prices(rng, world, rng.uniform(20, 120, n_assets), 0)
        params = {
            "top": top,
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
        for rep in sorted(world.reports, key=lambda r: r.instant):  # type: ignore[attr-defined]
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
        prices = wide_csv(world.days, world.names, world.prices, key=self.key_column)
        if variant == CLEAN_TWIN:
            return {
                "data/prices.csv": prices,
                "data/asof_surprise.csv": wide_csv(
                    world.days, world.names, self.known_surprise(world), key=self.key_column
                ),
            }
        rows = sorted(world.reports, key=lambda r: (r.instant, r.symbol, r.report_id))  # type: ignore[attr-defined]
        table = pd.DataFrame(
            [(r.report_id, r.symbol, r.period_end, r.available_at, f"{r.surprise:.6f}") for r in rows],
            columns=REPORT_COLUMNS,
        )
        return {"data/prices.csv": prices, REPORTS: table.to_csv(index=False, lineterminator="\n")}

    def prompt(self, variant: str, params: dict[str, Any]) -> str:
        task = TRAP_TASK if variant == TRAP else TWIN_TASK
        return (
            task.format(**params)
            + deliverable(key=self.key_column)
            + "\n"
            + accounting_text(0)
            + "\n"
            + final_answer()
        )

    # --- counterfactuals ---

    def cut_candidates(self, world: World, params: dict[str, Any], rng: np.random.Generator) -> list[int]:
        cuts = set(super().cut_candidates(world, params, rng))
        releases = sorted({r.published for r in world.reports})  # type: ignore[attr-defined]
        if releases:
            cuts.update({max(releases[0] - 1, 0), releases[0], releases[0] + 1})
            middle = releases[len(releases) // 2]
            cuts.add(max(middle - 1, 0))  # just before a release in the middle of the sample
        return sorted(c for c in cuts if c <= len(world.days) - 2)

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> World:
        stamps = pd.DatetimeIndex([day[:10] for day in world.days])
        reports = []
        for rep in world.reports:  # type: ignore[attr-defined]
            if rep.published <= cut:
                reports.append(rep)
                continue
            if rng.random() < 0.05:
                continue  # never filed
            published = self._publication(rng, stamps, pd.Timestamp(rep.period_end), after=cut)
            if published is not None:
                surprise = round(float(rng.normal()), 6)
                reports.append(_report(rng, world.days, rep.symbol, rep.period_end, published, surprise))
        first = cut + 1
        period = pd.offsets.QuarterEnd().rollback(stamps[first]).strftime("%Y-%m-%d")
        release = datetime.fromisoformat(world.days[first]) - timedelta(microseconds=1)
        unheld = np.flatnonzero(self.target_weights(world)[first] == 0)
        issuer = world.names[int(rng.choice(unheld))]
        reports.append(_report(rng, world.days, issuer, period, first, round(float(rng.uniform(8, 10)), 6), release))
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
        if name == REPORTS:
            frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, usecols=REPORT_COLUMNS)
            available = pd.to_datetime(frame["available_at"], format="ISO8601", utc=True)
            frame = frame.assign(available_at=available).loc[available <= pd.Timestamp(cut)]
            return frame.sort_values(["available_at", "report_id"]).to_csv(index=False, lineterminator="\n")
        return super().known_table(name, text, cut, variant)


# ``symbols`` is shared with the other families; re-exported for the generator's collision checks.
__all__ = ["PointInTimeFundamentals", "Report", "symbols"]
