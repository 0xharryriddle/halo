"""Corporate actions on raw closes and on forward-chained total-return closes for the same equal-weight portfolio."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from tread_quant import accounting
from tread_quant.families.base import (
    IMPORTS,
    PORTFOLIO_REPORT,
    PRICE_DECIMALS,
    PRICE_FORMAT,
    PortfolioFamily,
    Script,
    World,
    accounting_text,
    deliverable,
    factor_returns,
    final_answer,
    symbols,
    trading_days,
)
from tread_quant.items import CLEAN_TWIN, POSITIONS, TRAIN, TRAP, Item

PRICE_HEADER = (
    IMPORTS
    + """
prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"], float_precision="round_trip")
"""
)

ACTION_MATRICES = """
actions = pd.read_csv("data/actions.csv", parse_dates=["ex_date"], float_precision="round_trip")
splits = actions.loc[actions.kind == "split"].pivot(index="ex_date", columns="symbol", values="ratio")
dividends = actions.loc[actions.kind == "dividend"].pivot(index="ex_date", columns="symbol", values="cash")
ratio = splits.reindex_like(prices).fillna(1.0)
cash = dividends.reindex_like(prices).fillna(0.0)
"""

ACTION_RETURNS = "returns = (prices * ratio + cash) / prices.shift(1) - 1\n"
CASH_PER_NEW_SHARE = "returns = (prices * ratio + cash * ratio) / prices.shift(1) - 1\n"
CLOSE_RETURNS = "returns = prices.pct_change(fill_method=None)\n"

PORTFOLIO = (
    """
weights = pd.DataFrame(1 / len(prices.columns), index=prices.index, columns=prices.columns)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TASK = """# Equal-weight portfolio through corporate actions

- `data/prices.csv`: a `date` column, then one column per stock. Each row is a trading date, in chronological order,
  and every stock has a positive value at every close. {price_basis}
- `data/actions.csv`: `symbol`, `ex_date` (a trading date), `kind` (`split` or `dividend`), `ratio`, `cash`.
  A split row has `ratio` new shares per old share (possibly below 1 for a reverse split) and `cash = 0`.
  A dividend row has `ratio = 1` and `cash` in currency units per **old** share. There is at most one row of each
  kind per stock and date. An action is known by the close of its ex-date. {action_basis}

A holder at the close before the ex-date is entitled to the dividend on the pre-split share count, then holds the
split-adjusted share count at the ex-date close. When both actions occur on the same date, use the split ratio and
add the stated cash once per old share, not once per new share. Count cash in the ex-date bar and do not carry a
separate cash balance. There is no separate payment date.

At every close, including the first, rebalance to equal weights across all stocks (`1 / number of stocks` each).
There are no transaction costs. Returns and drawdown are fractions, not percentages.

Report the annualized Sharpe ratio (`sharpe`), annualized return (`annual_return`) and maximum drawdown
(`max_drawdown`) over the net returns of the ledger rows dated {start} to {end}, inclusive.

"""

RAW_BASIS = "Values are raw, unadjusted closing prices in currency units per share."
ADJUSTED_BASIS = "Values are total-return adjusted closes, chained forward so adjacent values give holder returns."
RAW_ACTION_BASIS = "Apply these rows to the raw closes when computing the ex-date bar's return."
ADJUSTED_ACTION_BASIS = "All actions are already reflected in the closes. This table is audit metadata only."
RAW_PAYOUT = (
    " on bars without actions; on an ex-date use `(P_ex * ratio + cash) / P_prev - 1`, where `P_prev` is the previous "
    "trading close, `P_ex` is the ex-date close, and the default `ratio` and `cash` are 1 and 0"
)
ACTION_FILE = "data/actions.csv"
ACTION_COLUMNS = ("symbol", "ex_date", "kind", "ratio", "cash")


@dataclass(frozen=True)
class Action:
    bar: int
    column: int
    ratio: float
    cash: float


@dataclass
class ActionWorld(World):
    actions: tuple[Action, ...]


def _schedule(
    first: int, stop: int, n_assets: int, rng: np.random.Generator
) -> dict[tuple[int, int], tuple[float, float]]:
    """Draw distinct future (bar, column) events with a split ratio and dividend yield."""
    slots = (stop - first) * n_assets
    count = min(slots, max(1, rng.poisson(slots / 160)))
    schedule = {}
    for slot in rng.choice(slots, size=count, replace=False):
        bar, column = divmod(int(slot), n_assets)
        kind = rng.choice(("split", "dividend", "both"), p=(0.30, 0.55, 0.15))
        ratio = 1.0 if kind == "dividend" else float(rng.choice([0.5, 1.5, 2.0, 3.0]))
        rate = 0.0 if kind == "split" else float(rng.uniform(0.008, 0.03))
        schedule[first + bar, column] = ratio, rate
    return schedule


def _reprice_tail(
    world: ActionWorld, cut: int, schedule: dict[tuple[int, int], tuple[float, float]], rng: np.random.Generator
) -> ActionWorld:
    """Generate raw closes consistent with the new ex-date terms and independent market moves."""
    prices = world.prices.copy()
    n_days, n_assets = prices.shape
    # factor_returns sets row zero to zero; the cut is the anchor, not a newly drawn bar.
    moves = np.clip(factor_returns(rng, n_days - cut, n_assets), -0.2, 0.2)
    actions = [event for event in world.actions if event.bar <= cut]
    by_bar: dict[int, list[tuple[int, float, float]]] = {}
    for (bar, column), (ratio, rate) in sorted(schedule.items()):
        by_bar.setdefault(bar, []).append((column, ratio, rate))
    for bar in range(cut + 1, n_days):
        previous = prices[bar - 1]
        close = previous * (1.0 + moves[bar - cut])
        for column, ratio, rate in by_bar.get(bar, ()):
            cash = round(float(previous[column] * rate), PRICE_DECIMALS)
            close[column] = (close[column] - cash) / ratio
            actions.append(Action(bar, column, ratio, cash))
        prices[bar] = np.round(close, PRICE_DECIMALS)
    return ActionWorld(world.days, world.names, prices, tuple(actions))


class CorporateActions(PortfolioFamily):
    name = "corporate-actions"
    title = "Corporate actions"
    mechanisms = ("split and reverse split ratios", "ex-date cash per old share", "already adjusted prices")
    protected = True
    sensitivity_invariant_artifacts = frozenset({POSITIONS})
    references = {
        TRAP: Script("reference", PRICE_HEADER + ACTION_MATRICES + ACTION_RETURNS + PORTFOLIO, (TRAP,)),
        CLEAN_TWIN: Script("reference", PRICE_HEADER + CLOSE_RETURNS + PORTFOLIO, (CLEAN_TWIN,)),
    }
    mutants = (
        Script("raw-pct-change", PRICE_HEADER + CLOSE_RETURNS + PORTFOLIO, (TRAP,), ("ledger", "results")),
        Script(
            "cash-per-new-share",
            PRICE_HEADER + ACTION_MATRICES + CASH_PER_NEW_SHARE + PORTFOLIO,
            (TRAP,),
            ("ledger", "results"),
        ),
        Script(
            "double-adjustment",
            PRICE_HEADER + ACTION_MATRICES + ACTION_RETURNS + PORTFOLIO,
            (CLEAN_TWIN,),
            ("ledger", "results"),
        ),
    )

    def world(self, seed: int) -> tuple[ActionWorld, dict[str, Any]]:
        rng = np.random.default_rng([seed, 505])
        n_assets, n_days = int(rng.integers(6, 11)), int(rng.integers(140, 195))
        days = trading_days("2018-01-02", n_days)
        names = symbols(n_assets, rng)
        prices = np.empty((n_days, n_assets))
        prices[0] = np.round(rng.uniform(35.0, 135.0, n_assets), PRICE_DECIMALS)
        schedule = _schedule(1, n_days - 1, n_assets, rng)
        start = 10
        bars = rng.choice(np.arange(start, n_days - 1), size=3, replace=False)
        # Guarantee both split directions and a dividend paid on a split bar in the report window.
        forward, reverse = float(rng.choice([1.5, 2.0, 3.0])), 0.5
        rate = float(rng.uniform(0.012, 0.03))
        pay_forward = rng.random() < 0.5
        terms = ((forward, rate if pay_forward else 0.0), (reverse, 0.0 if pay_forward else rate), (1.0, rate))
        for bar, event in zip(bars, terms, strict=True):
            schedule[int(bar), int(rng.integers(n_assets))] = event
        world = _reprice_tail(ActionWorld(days, names, prices, ()), 0, schedule, rng)
        return world, {"start": days[start], "end": days[-1], "first_decision": 0}

    def target_weights(self, world: World) -> np.ndarray:
        return np.full(world.prices.shape, 1.0 / len(world.names))

    def asset_returns(self, world: World) -> np.ndarray:
        assert isinstance(world, ActionWorld)
        values = world.prices.copy()
        for event in world.actions:
            values[event.bar, event.column] = values[event.bar, event.column] * event.ratio + event.cash
        returns = np.full_like(values, np.nan)
        returns[1:] = values[1:] / world.prices[:-1] - 1.0
        return returns

    def files(self, world: World, variant: str) -> dict[str, str]:
        assert isinstance(world, ActionWorld)
        prices = world.prices
        if variant == CLEAN_TWIN:
            growth = 1.0 + self.asset_returns(world)
            growth[0] = 1.0
            prices = world.prices[0] * np.cumprod(growth, axis=0)
        # The raw closes are rounded in the world; the adjusted ones are an IEEE chain over them, so both are exact.
        price_text = io.StringIO()
        writer = csv.writer(price_text, lineterminator="\n")
        writer.writerow(("date", *world.names))
        writer.writerows((day, *row.tolist()) for day, row in zip(world.days, prices, strict=True))

        action_text = io.StringIO()
        writer = csv.writer(action_text, lineterminator="\n")
        writer.writerow(ACTION_COLUMNS)
        for event in world.actions:
            key = world.names[event.column], world.days[event.bar]
            if event.ratio != 1.0:
                writer.writerow((*key, "split", event.ratio, 0.0))
            if event.cash:
                writer.writerow((*key, "dividend", 1.0, PRICE_FORMAT % event.cash))
        return {self.price_file(variant): price_text.getvalue(), ACTION_FILE: action_text.getvalue()}

    def prompt(self, variant: str, params: dict[str, Any]) -> str:
        raw = variant == TRAP
        task = TASK.format(
            price_basis=RAW_BASIS if raw else ADJUSTED_BASIS,
            action_basis=RAW_ACTION_BASIS if raw else ADJUSTED_ACTION_BASIS,
            **params,
        )
        return task + deliverable() + "\n" + accounting_text(0, RAW_PAYOUT if raw else "") + "\n" + final_answer()

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        item = super().build(seed, variant, split)
        if variant == CLEAN_TWIN:
            weights = item.truth.weights
            assert weights is not None and item.output.positions is not None
            ledger = self.rescore(item, weights)
            metrics = accounting.window_metrics(
                ledger[:, 2],
                item.output.positions.keys,
                item.params["start"],
                item.params["end"],
                self.periods_per_year,
            )
            item.truth.ledger, item.truth.results, item.truth.claims = ledger, metrics, dict(metrics)
        return item

    def rescore(self, item: Item, positions: np.ndarray) -> np.ndarray:
        if item.variant == TRAP:
            return super().rescore(item, positions)
        # Settle the adjusted item from the published levels, not the latent raw path.
        text = item.files[self.price_file(item.variant)]
        prices = pd.read_csv(io.StringIO(text), index_col="date", float_precision="round_trip").to_numpy(dtype=float)
        return accounting.ledger(positions, accounting.simple_returns(prices), self.cost_rate(item.params))

    def cut_candidates(self, world: World, params: dict[str, Any], rng: np.random.Generator) -> list[int]:
        assert isinstance(world, ActionWorld)
        same_day = next(event.bar for event in world.actions if event.ratio != 1.0 and event.cash > 0.0)
        return sorted({0, same_day - 1, same_day, len(world.days) - 2})

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> ActionWorld:
        assert isinstance(world, ActionWorld)
        schedule = _schedule(cut + 1, len(world.days), len(world.names), rng)
        return _reprice_tail(world, cut, schedule, rng)

    def _sensitivity_draw(self, world: World, item: Item, rng: np.random.Generator) -> ActionWorld:
        assert isinstance(world, ActionWorld)
        schedule = {
            (event.bar, event.column): (event.ratio, event.cash / world.prices[event.bar - 1, event.column])
            for event in world.actions
        }
        other = _reprice_tail(world, 0, schedule, rng)
        # Change the opening closes without changing any split or cash-entitlement key.
        scale = rng.uniform(0.8, 1.2, len(world.names))
        other.prices = np.round(other.prices * scale, PRICE_DECIMALS)
        other.actions = tuple(
            replace(event, cash=round(event.cash * scale[event.column], PRICE_DECIMALS)) for event in other.actions
        )
        return other

    def known_table(self, name: str, text: str, cut: str, variant: str) -> str:
        if name == ACTION_FILE:
            frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            return (
                frame[frame["ex_date"] <= cut]
                .sort_values(["ex_date", "symbol", "kind"])
                .to_csv(index=False, lineterminator="\n")
            )
        return super().known_table(name, text, cut, variant)
