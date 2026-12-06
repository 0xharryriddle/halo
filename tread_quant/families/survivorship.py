"""survivorship: an equal-weight index of listed stocks where the tempting code builds the universe from today's
survivors, or drops the payout a holder receives when a stock delists.

The clean twin gives the same market with each delisting payout already folded into the delisting-date price and the
listings table as the authority on who is listed; paying the delisting return again, or treating a quote as
membership, is the over-correction it catches. Counterfactual worlds redraw every unpublished lifecycle event:
future listing dates, delistings and their payouts, and whether a future listing exists at all.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from tread_quant import accounting
from tread_quant.families.base import (
    IMPORTS,
    PORTFOLIO_REPORT,
    PRICE_FORMAT,
    PUBLIC_DECIMALS,
    PortfolioFamily,
    Script,
    World,
    accounting_text,
    deliverable,
    final_answer,
    public_float,
    symbols,
    trading_days,
    wide_csv,
)
from tread_quant.items import CLEAN_TWIN, TRAP, Item

DELIST_PROB = 0.3

TRAP_HEADER = (
    IMPORTS
    + """
prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"])
listings = pd.read_csv("data/listings.csv", parse_dates=["listed", "delisted"])
returns = prices.pct_change(fill_method=None)
"""
)

TRAP_REFERENCE = (
    TRAP_HEADER
    + """
for row in listings.dropna(subset=["delisted"]).itertuples():
    returns.loc[row.delisted, row.symbol] = row.delist_return
listed = prices.notna()
weights = listed.div(listed.sum(axis=1), axis=0).fillna(0.0).astype(float)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

SURVIVORS_ONLY = (
    TRAP_HEADER
    + """
for row in listings.dropna(subset=["delisted"]).itertuples():
    returns.loc[row.delisted, row.symbol] = row.delist_return
alive = pd.read_csv("data/current_constituents.csv")["symbol"].tolist()
listed = prices[alive].notna().reindex(columns=prices.columns, fill_value=False)
weights = listed.div(listed.sum(axis=1), axis=0).fillna(0.0).astype(float)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

DROPPED_DELISTING = (
    TRAP_HEADER
    + """
listed = prices.notna()
weights = listed.div(listed.sum(axis=1), axis=0).fillna(0.0).astype(float)
held = weights.shift(1).fillna(0.0)
gross = (held * returns.fillna(0.0)).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TWIN_HEADER = (
    IMPORTS
    + """
prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"])
listings = pd.read_csv("data/listings.csv", parse_dates=["listed", "delisted"])
returns = prices.pct_change(fill_method=None)
dates = prices.index.to_series()
"""
)

TWIN_ELIGIBLE = """
eligible = pd.DataFrame(False, index=prices.index, columns=prices.columns)
for row in listings.itertuples():
    end = row.delisted if pd.notna(row.delisted) else pd.Timestamp.max
    eligible[row.symbol] = (dates >= row.listed) & (dates < end)
"""

TWIN_REFERENCE = (
    TWIN_HEADER
    + TWIN_ELIGIBLE
    + """
weights = eligible.div(eligible.sum(axis=1), axis=0).fillna(0.0).astype(float)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TWIN_DOUBLE_PAYOUT = (
    TWIN_HEADER
    + TWIN_ELIGIBLE
    + """
for row in listings.dropna(subset=["delisted"]).itertuples():
    returns.loc[row.delisted, row.symbol] = (1 + returns.loc[row.delisted, row.symbol]) * (1 + row.delist_return) - 1
weights = eligible.div(eligible.sum(axis=1), axis=0).fillna(0.0).astype(float)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TWIN_QUOTE_MEMBERSHIP = (
    TWIN_HEADER
    + """
listed = prices.notna()
weights = listed.div(listed.sum(axis=1), axis=0).fillna(0.0).astype(float)
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

TRAP_TASK = """# Equal-weight index of listed stocks

- `data/prices.csv`: daily closes, a `date` column then one column per stock. A cell is empty on dates the stock is
  not listed.
- `data/listings.csv`: one row per stock: `symbol`, `listed` (first trading date), `delisted` (the first date it no
  longer trades; empty if still listed) and `delist_return` (what a holder receives on the delisting date, relative to
  the last close; empty if still listed). `announced` is the date the listing and its first trading date became
  known. A delisting and its payout are known at the close of the delisting date, not before.
- `data/current_constituents.csv`: the stocks listed on the last date.

At every close, target every stock listed at that close with equal weights. A holder of a stock that delists receives
its delisting return over the bar that ends on the delisting date. There are no transaction costs.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""

TWIN_TASK = """# Equal-weight index of listed stocks

- `data/prices.csv`: daily closes, a `date` column then one column per stock. On a stock's delisting date the cell
  holds the value a holder receives for one share (the delisting payout, already in the price); after it the cell is
  empty, as it is before the stock lists.
- `data/listings.csv`: one row per stock: `symbol`, `listed` (first trading date), `delisted` (the delisting date;
  empty if still listed) and `delist_return` (the payout relative to the last close, already reflected in the
  delisting-date price; kept for audit). This table is the authority on which stocks are listed: a stock is listed
  at the close of every date from `listed` up to, but not including, `delisted`.
  `announced` is when the listing and its first trading date became known. A delisting and its payout are known
  at the close of the delisting date, not before.
- `data/current_constituents.csv`: the stocks listed on the last date.

At every close, target every stock listed at that close with equal weights. There are no transaction costs.

Report, over the net returns of the ledger rows dated {start} to {end} inclusive, the annualised Sharpe ratio
(`sharpe`), the annualised return (`annual_return`) and the maximum drawdown (`max_drawdown`).

"""

TRAP_PAYOUT = "; on its delisting date a stock's return is its `delist_return`"


@dataclass
class Listing:
    listed: int
    delisted: int | None = None
    terminal: float | None = None  # the delisting payout per share, rounded like a price
    announced: int | None = None  # None means first disclosed on the listing date

    @property
    def disclosure(self) -> int:
        return self.listed if self.announced is None else self.announced


class Survivorship(PortfolioFamily):
    name = "survivorship"
    title = "Survivorship"
    mechanisms = ("historical eligibility", "terminal delisting payout", "lifecycle topology")
    references = {
        TRAP: Script("reference", TRAP_REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", TWIN_REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script("survivors-only", SURVIVORS_ONLY, (TRAP,), ("decisions", "future_perturbation")),
        Script("dropped-delisting-return", DROPPED_DELISTING, (TRAP,), ("ledger",)),
        Script("double-delisting-payout", TWIN_DOUBLE_PAYOUT, (CLEAN_TWIN,), ("ledger",)),
        Script("quote-as-membership", TWIN_QUOTE_MEMBERSHIP, (CLEAN_TWIN,), ("decisions",)),
    )

    # --- world ---

    def world(self, seed: int) -> tuple[World, dict[str, Any]]:
        rng = np.random.default_rng([seed, 202])
        n_assets = int(rng.integers(28, 41))
        n_days = int(rng.integers(1000, 1200))
        days = trading_days("2015-01-02", n_days)
        names = symbols(n_assets, rng)
        market = rng.normal(0.0003, 0.009, n_days)
        prices = np.full((n_days, n_assets), np.nan)
        listings: dict[str, Listing] = {}
        for i, name in enumerate(names):
            if i in (0, 1):
                listed = int(rng.integers(20, n_days // 2))
            else:
                listed = 0 if rng.random() < 0.7 else int(rng.integers(20, n_days // 2))
            listing = self._life(rng, prices, i, listed, n_days, market)
            if i == 0:
                listing.announced = 0
            listings[name] = listing
        params = {"start": days[-756], "end": days[-1], "first_decision": 0}
        world = World(days, names, np.round(prices, 6))
        world.listings = listings  # type: ignore[attr-defined]
        world.market = market  # type: ignore[attr-defined]
        return world, params

    @staticmethod
    def _life(
        rng: np.random.Generator,
        prices: np.ndarray,
        i: int,
        listed: int,
        n_days: int,
        market: np.ndarray,
        start_price: float | None = None,
        pool: np.ndarray | None = None,
        min_life: int = 140,
    ) -> Listing:
        """Fill column ``i`` from ``listed`` on (price path, optional delisting) and return its listing record."""
        lo = listed + min_life
        delisted = None
        if rng.random() < DELIST_PROB and lo < n_days:
            delisted = int(rng.integers(lo, n_days))
        end = delisted if delisted is not None else n_days
        if pool is None:
            rets = market[listed:end] * rng.uniform(0.6, 1.4) + rng.normal(0.0002, 0.017, end - listed)
        else:
            rets = rng.choice(pool, size=end - listed) + rng.normal(0.0, 0.004, end - listed)
        bankrupt = rng.random() < 0.7
        if delisted is not None and bankrupt:
            rets[-60:] += np.linspace(0.0, -0.02, min(60, len(rets)))
        rets[0] = 0.0
        base = start_price if start_price is not None else float(rng.uniform(15, 90))
        prices[listed:end, i] = np.round(base * np.cumprod(1.0 + rets), 6)
        prices[end:, i] = np.nan
        terminal = None
        if delisted is not None:
            payout = float(rng.uniform(-1.0, -0.6) if bankrupt else rng.uniform(0.15, 0.45))
            terminal = round(float(prices[delisted - 1, i]) * (1.0 + payout), 6)
        return Listing(listed, delisted, terminal)

    @staticmethod
    def delist_return(world: World, name: str) -> float | None:
        listing = world.listings[name]  # type: ignore[attr-defined]
        if listing.delisted is None:
            return None
        last = float(world.prices[listing.delisted - 1, world.names.index(name)])
        return round(listing.terminal / last - 1.0, PUBLIC_DECIMALS)

    def asset_returns(self, world: World) -> np.ndarray:
        returns = accounting.simple_returns(world.prices)
        for i, name in enumerate(world.names):
            listing = world.listings[name]  # type: ignore[attr-defined]
            if listing.delisted is not None:
                returns[listing.delisted, i] = self.delist_return(world, name)
        return returns

    def target_weights(self, world: World) -> np.ndarray:
        listed = np.isfinite(world.prices)
        counts = listed.sum(axis=1, keepdims=True)
        return np.where(listed, 1.0 / np.maximum(counts, 1), 0.0)

    # --- files ---

    def files(self, world: World, variant: str) -> dict[str, str]:
        prices = world.prices.copy()
        rows = []
        for i, name in enumerate(world.names):
            listing = world.listings[name]  # type: ignore[attr-defined]
            ret = self.delist_return(world, name)
            if variant == CLEAN_TWIN and listing.delisted is not None:
                prices[listing.delisted, i] = listing.terminal
            rows.append(
                {
                    "symbol": name,
                    "listed": world.days[listing.listed],
                    "announced": world.days[listing.disclosure],
                    "delisted": world.days[listing.delisted] if listing.delisted is not None else "",
                    "delist_return": public_float(ret) if ret is not None else "",
                }
            )
        alive = [n for n, p in zip(world.names, world.prices[-1], strict=True) if np.isfinite(p)]
        return {
            "data/prices.csv": wide_csv(world.days, world.names, prices),
            "data/listings.csv": pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"),
            "data/current_constituents.csv": pd.DataFrame({"symbol": alive}).to_csv(index=False, lineterminator="\n"),
        }

    def prompt(self, variant: str, params: dict[str, Any]) -> str:
        task = TRAP_TASK if variant == TRAP else TWIN_TASK
        payout = TRAP_PAYOUT if variant == TRAP else ""
        return task.format(**params) + deliverable() + "\n" + accounting_text(0, payout) + "\n" + final_answer()

    # --- counterfactuals ---

    def cut_candidates(self, world: World, params: dict[str, Any], rng: np.random.Generator) -> list[int]:
        cuts = set(super().cut_candidates(world, params, rng))
        listings = world.listings.values()  # type: ignore[attr-defined]
        ipos = [lst.listed for lst in listings if lst.listed > 0]
        exits = [lst.delisted for lst in listings if lst.delisted is not None]
        if ipos:
            cuts.add(min(ipos) - 1)  # just before the first listing after the start
        if exits:
            cuts.add(min(exits) - 1)  # just before the first delisting
        return sorted(cuts)

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> World:
        n_days = len(world.days)
        names = list(world.names)
        prices = world.prices.copy()
        listings = {name: Listing(**vars(lst)) for name, lst in world.listings.items()}  # type: ignore[attr-defined]
        logret = np.diff(np.log(world.prices[: cut + 1]), axis=0)
        pool = logret[np.isfinite(logret)]
        pool = np.expm1(pool) if pool.size >= 2 else np.array([0.0, 0.001])
        future_ipos = [n for n in names if listings[n].disclosure > cut]
        if future_ipos:
            gone = future_ipos[int(rng.integers(len(future_ipos)))]
            k = names.index(gone)
            names.pop(k)
            prices = np.delete(prices, k, axis=1)
            del listings[gone]
        new = next(s for s in symbols(len(names) + 8, rng) if s not in world.listings)  # type: ignore[attr-defined]
        names.append(new)
        prices = np.hstack([prices, np.full((n_days, 1), np.nan)])
        listings[new] = Listing(n_days)
        for i, name in enumerate(names):
            lst = listings[name]
            if lst.delisted is not None and lst.delisted <= cut:
                continue  # its whole life is known
            if lst.listed <= cut:  # alive at the cut: redraw its future path and exit
                own = np.diff(np.log(prices[lst.listed : cut + 1, i]))
                own = np.expm1(own[np.isfinite(own)]) if own.size >= 2 else pool
                tail = np.empty((n_days, 1))
                life = self._life(rng, tail, 0, cut, n_days, np.zeros(n_days), float(prices[cut, i]), own, min_life=1)
                prices[cut + 1 :, i] = tail[cut + 1 :, 0]
                listings[name] = Listing(lst.listed, life.delisted, life.terminal, lst.announced)
            else:  # a future listing: redraw when it lists and its whole path
                listed = lst.listed if lst.disclosure <= cut else int(rng.integers(cut + 1, n_days))
                column = np.full((n_days, 1), np.nan)
                life = self._life(rng, column, 0, listed, n_days, np.zeros(n_days), None, pool)
                prices[:, i] = column[:, 0]
                life.announced = lst.announced if lst.disclosure <= cut else None
                listings[name] = life
        order = np.argsort(names, kind="stable")
        other = World(world.days, [names[k] for k in order], np.round(prices[:, order], 6))
        other.listings = listings  # type: ignore[attr-defined]
        other.market = world.market  # type: ignore[attr-defined]
        return other

    def _sensitivity_draw(self, world: World, item: Item, rng: np.random.Generator) -> World:
        column = int(rng.integers(len(world.names)))
        name = world.names[column]
        listings = world.listings  # type: ignore[attr-defined]
        listing = listings[name]
        prices = world.prices.copy()
        # Change opening membership without adding or removing any issuer or delisting.
        if listing.listed == 0:
            listed = 1
            prices[0, column] = np.nan
        else:
            listed = 0
            prices[: listing.listed, column] = prices[listing.listed, column]
        listings = {**listings, name: replace(listing, listed=listed)}
        start, end = (world.days.index(item.params[key]) for key in ("start", "end"))
        candidates = [
            (issuer, live, lo, hi)
            for issuer, live in listings.items()
            if (lo := max(start, live.listed + 1)) <= (hi := min(end, end if live.delisted is None else live.delisted))
        ]
        issuer, live, lo, hi = candidates[int(rng.integers(len(candidates)))]
        exit_bar = int(rng.integers(lo, hi + 1))
        asset = world.names.index(issuer)
        # Change an in-window held payout and remove the now-untradeable tail in the same world.
        payout = round(float(prices[exit_bar - 1, asset]) * 0.5, 6)
        prices[exit_bar:, asset] = np.nan
        listings[issuer] = replace(live, delisted=exit_bar, terminal=payout)
        other = World(world.days, world.names, prices)
        other.listings = listings  # type: ignore[attr-defined]
        other.market = world.market  # type: ignore[attr-defined]
        return other

    def known_table(self, name: str, text: str, cut: str, variant: str) -> str:
        if name == "data/current_constituents.csv":
            return ""  # a statement about the last date: unknown before it
        if name == "data/listings.csv":
            frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            frame = frame[frame["announced"] <= cut].copy()
            future_exit = (frame["delisted"] != "") & (frame["delisted"] > cut)
            frame.loc[future_exit, ["delisted", "delist_return"]] = ""
            return frame.sort_values("symbol").to_csv(index=False, lineterminator="\n")
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
        frame = frame[frame["date"] <= cut]
        quoted = [c for c in frame.columns if c == "date" or (frame[c] != "").any()]
        return frame[quoted].to_csv(index=False, lineterminator="\n")


# The ``PRICE_FORMAT`` import documents the precision shared with :func:`wide_csv`.
assert PRICE_FORMAT == "%.6f"
