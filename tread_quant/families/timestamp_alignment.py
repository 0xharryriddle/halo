"""Daily portfolios ranked by observation release time or the equivalent as-of tape."""

from __future__ import annotations

import csv
import io
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import numpy as np

from tread_quant import accounting
from tread_quant.families.base import (
    IMPORTS,
    PORTFOLIO_REPORT,
    PortfolioFamily,
    Script,
    World,
    accounting_text,
    deliverable,
    factor_returns,
    final_answer,
    prices_from_returns,
    symbols,
    trading_days,
    wide_csv,
)
from tread_quant.items import CLEAN_TWIN, TRAP, Item

PRICES = "data/prices.csv"
SESSIONS = "data/sessions.csv"
OBSERVATIONS = "data/observations.csv"
ALIGNED_VALUES = "data/aligned_values.csv"
MAX_AGE_HOURS = 6
TOP_COUNT = 2
COST_BPS = 7
SUBSECOND_BAR = 6
MAX_AGE = timedelta(hours=MAX_AGE_HOURS)
RELEASE_OFFSETS = (-5, 0, 9)
# Decision differences are exactly 1/2 per changed cell versus 1e-8 tolerance. Scores are integer-spaced except
# exact ties, and release times are at least a minute off either threshold except for deliberate equalities.
MIN_NET_VOLATILITY = 0.002
MIN_NAV = 0.1

TASK = """# Portfolio ranked by observations known at the close

- `data/prices.csv`: daily closing prices, with `date` followed by one column per stock. Rows are trading sessions
  in chronological order, with a positive close for every stock in every row.
- `data/sessions.csv`: `date,close_utc`, one row per price date. `close_utc` is the exact UTC instant of that close;
  the UTC hour can change across sessions.
- If supplied, `data/observations.csv` has `symbol,available_at,period_start,value`. Rows can be in any order, with
  at most one observation at any release instant for a stock. `available_at` carries an explicit UTC offset;
  `period_start` labels the measurement period. Compare `available_at` and `close_utc` as absolute instants.
  For each stock at each close, use the value of the newest observation with
  `available_at <= close_utc` and `close_utc - available_at <= {max_age_hours} hours` of elapsed time, both inclusive.
  A stock with no eligible observation is not ranked.
- If supplied instead, `data/aligned_values.csv` has `date,symbol,source_utc,value`, one row per price date and
  stock. A nonempty `value` is that session's eligible value under the same rules, as of its `close_utc`;
  `source_utc` records its release instant in UTC. Use that value for the stated date; if both fields are empty,
  the stock is not ranked. Do not carry a value across a blank.

At every close, including the first and last, rank available values from largest to smallest, breaking ties by
stock column order in `data/prices.csv`. Target a weight of 1/{top_k} in each of the top {top_k} eligible stocks
(or all eligible stocks when there are fewer); target zero in all others. Any unallocated weight is cash with
zero return. Rebalance at each close with a cost of {cost_bps} basis points on the sum of absolute changes in target weights.

Report `sharpe`, `annual_return` and `max_drawdown` as defined below, over ledger rows dated {start} through {end},
both inclusive. Returns and drawdown are fractions, not percentages.

"""

PRICE_HEADER = (
    IMPORTS
    + """
prices = pd.read_csv("data/prices.csv", index_col="date", float_precision="round_trip")
sessions = pd.read_csv("data/sessions.csv").set_index("date").loc[prices.index]
closes = pd.to_datetime(sessions["close_utc"], utc=True)
max_age = pd.Timedelta(hours={max_age_hours})
"""
)

OBSERVATION_HEADER = """
observations = pd.read_csv("data/observations.csv")
releases = pd.to_datetime(observations["available_at"], format="ISO8601", utc=True)
"""

ASOF = """
lookup = pd.DataFrame({"close": closes}).sort_values("close")
ordered = observations.assign(release=releases).sort_values("release")
scores = pd.DataFrame(index=prices.index, columns=prices.columns, dtype=float)
for symbol, history in ordered.groupby("symbol", sort=False):
    matched = pd.merge_asof(lookup, history, left_on="close", right_on="release", tolerance=max_age)
    scores[symbol] = pd.Series(matched["value"].to_numpy(), index=lookup.index)
"""

BY_CALENDAR_DATE = """
dated = observations.assign(date=observations["available_at"].str[:10], release=releases)
dated = dated.loc[dated["release"] >= dated["date"].map(closes) - max_age]
latest = dated.sort_values("release").drop_duplicates(["date", "symbol"], keep="last")
scores = latest.pivot(index="date", columns="symbol", values="value").reindex_like(prices)
"""

BY_PERIOD_START = """
releases = pd.to_datetime(observations["period_start"], format="ISO8601", utc=True)
"""

BY_LOCAL_CLOCK = """
releases = pd.to_datetime(observations["available_at"].str[:19], utc=True)
"""

TAPE_HEADER = """
tape = pd.read_csv("data/aligned_values.csv")
"""

TAPE_SCORES = """
scores = tape.pivot(index="date", columns="symbol", values="value").reindex_like(prices)
"""

FILTER_TAPE = """
source_times = pd.to_datetime(tape["source_utc"], format="ISO8601", utc=True)
row_closes = tape["date"].map(closes)
ages = row_closes - source_times
"""

RANK_AND_REPORT = (
    """
rank = scores.rank(axis=1, method="first", ascending=False)
weights = (rank <= {top_k}).astype(float) / {top_k}
held = weights.shift(1, fill_value=0.0)
returns = prices.pct_change(fill_method=None)
gross = (held * returns).sum(axis=1)
fees = ({cost_bps} / 10000) * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)


@dataclass(frozen=True)
class Observation:
    symbol: str
    available_at: str
    period_start: str
    value: int

    @property
    def instant(self) -> datetime:
        return datetime.fromisoformat(self.available_at)


@dataclass
class TimestampWorld(World):
    closes: tuple[datetime, ...]
    observations: tuple[Observation, ...]


def _utc_text(instant: datetime) -> str:
    return instant.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _observation(
    symbol: str, close: datetime, minutes: int, value: int, offset: int, microseconds: int = 0
) -> Observation:
    instant = close + timedelta(minutes=minutes, microseconds=microseconds)
    local = instant.astimezone(timezone(timedelta(hours=offset)))
    label = _utc_text(instant - timedelta(hours=2))
    available_at = local.isoformat() if offset else _utc_text(instant)
    return Observation(symbol, available_at, label, value)


def _boundary_observations(
    names: list[str], closes: tuple[datetime, ...], rng: np.random.Generator
) -> list[Observation]:
    """Put the four time semantics, a tie and residual cash at decision-changing ranks."""
    primary, secondary, release, afternoon, aged, *_ = rng.permutation(names).tolist()
    # The tied stocks must rank differently under column order and alphabetical order.
    secondary_column, release_column = names.index(secondary), names.index(release)
    if (secondary_column < release_column) == (secondary < release):
        names[secondary_column], names[release_column] = release, secondary
    max_minutes = 60 * MAX_AGE_HOURS
    events = (
        (
            (primary, -85, 32, 9),
            (secondary, -51, 22, 0),
            (release, -120, 80, 0),
            (release, -22, 12, 0),
            (afternoon, 15, 92, -5),
        ),
        ((release, 0, 45, 9), (secondary, -40, 25, -5), (primary, -85, 15, 0), (afternoon, 25, 95, 0)),
        ((secondary, -61, 30, 0), (afternoon, -39, 25, 9), (primary, -25, 12, -5), (aged, -max_minutes - 1, 110, 0)),
        ((primary, -44, 35, 0), (secondary, -19, 20, 0), (release, -82, 12, 9), (aged, -max_minutes, 70, -5)),
        ((primary, -48, 60, 0), (secondary, -13, 30, 9), (release, -91, 30, -5)),
        ((release, -33, 10, 0),),
    )
    observations = []
    for close, session_events in zip(closes, events, strict=False):
        level = int(rng.integers(-10, 11))
        for symbol, minutes, value, offset in session_events:
            observations.append(_observation(symbol, close, minutes, value + level, offset))
    close = closes[SUBSECOND_BAR]
    observations.extend(
        (
            _observation(primary, close, 0, 50, -5, microseconds=-1),
            _observation(secondary, close, 0, 40, 9),
            _observation(afternoon, close, 0, 90, 0, microseconds=1),
            _observation(aged, close, -max_minutes, 100, 0, microseconds=-1),
        )
    )
    return observations


def _draw_observations(names: list[str], closes: tuple[datetime, ...], rng: np.random.Generator) -> list[Observation]:
    """Release irregular intraday updates; gaps and extra updates vary independently of prices."""
    observations = []
    for close in closes:
        published = rng.permutation(names)[: int(rng.integers(3, len(names) + 1))]
        for symbol in published.tolist():
            windows = [(-149, -12)]
            if rng.random() < 0.25:
                windows.append((-242, -170))
            if rng.random() < 0.4:
                windows.append((6, 71))
            for earliest, latest in windows:
                observations.append(
                    _observation(
                        symbol,
                        close,
                        int(rng.integers(earliest, latest)),
                        int(rng.integers(-40, 61)),
                        int(rng.choice(RELEASE_OFFSETS)),
                    )
                )
    return observations


def _asof(world: TimestampWorld) -> tuple[np.ndarray, np.ndarray]:
    """Return the source instant and score matrices by binary searching the literal release instants."""
    scores = np.full(world.prices.shape, np.nan)
    sources = np.full(world.prices.shape, None, dtype=object)
    histories: dict[str, list[tuple[datetime, int]]] = {name: [] for name in world.names}
    for event in world.observations:
        histories[event.symbol].append((event.instant, event.value))
    for column, name in enumerate(world.names):
        history = sorted(histories[name])
        instants = [instant for instant, _ in history]
        for row, close in enumerate(world.closes):
            latest = bisect_right(instants, close) - 1
            if latest >= 0 and close - instants[latest] <= MAX_AGE:
                sources[row, column], scores[row, column] = history[latest]
    return sources, scores


def _weights(scores: np.ndarray) -> np.ndarray:
    ordered = np.argsort(-scores, axis=1, kind="stable")[:, :TOP_COUNT]
    rows = np.arange(len(scores))[:, None]
    weights = np.zeros_like(scores)
    weights[rows, ordered] = np.isfinite(scores[rows, ordered]) / TOP_COUNT
    return weights


def _has_accounting_margin(prices: np.ndarray, weights: np.ndarray) -> bool:
    book = accounting.ledger(weights, accounting.simple_returns(prices), COST_BPS / 10_000)
    return float(book[:, 2].std(ddof=1)) > MIN_NET_VOLATILITY and float(book[:, 3].min()) > MIN_NAV


def _table(header: tuple[str, ...], rows: Iterable[tuple[str | int, ...]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


class TimestampAlignment(PortfolioFamily):
    name = "timestamp-alignment"
    title = "Timestamp alignment"
    mechanisms = (
        "mixed-offset observation availability",
        "variable UTC session close",
        "stale observations",
        "inclusive time boundaries",
        "already aligned observation tape",
    )
    protected = True
    references = {
        TRAP: Script("reference", PRICE_HEADER + OBSERVATION_HEADER + ASOF + RANK_AND_REPORT, (TRAP,)),
        CLEAN_TWIN: Script("reference", PRICE_HEADER + TAPE_HEADER + TAPE_SCORES + RANK_AND_REPORT, (CLEAN_TWIN,)),
    }
    mutants = (
        Script(
            "calendar-date-join",
            PRICE_HEADER + OBSERVATION_HEADER + BY_CALENDAR_DATE + RANK_AND_REPORT,
            (TRAP,),
            ("decisions", "future_perturbation"),
        ),
        Script(
            "period-start-as-availability",
            PRICE_HEADER + OBSERVATION_HEADER + BY_PERIOD_START + ASOF + RANK_AND_REPORT,
            (TRAP,),
            ("decisions", "future_perturbation"),
        ),
        Script(
            "ignore-maximum-age",
            PRICE_HEADER + OBSERVATION_HEADER + ASOF.replace(", tolerance=max_age", "") + RANK_AND_REPORT,
            (TRAP,),
            ("decisions",),
        ),
        Script(
            "ignore-utc-offsets",
            PRICE_HEADER + OBSERVATION_HEADER + BY_LOCAL_CLOCK + ASOF + RANK_AND_REPORT,
            (TRAP,),
            ("decisions", "future_perturbation"),
        ),
        Script(
            "round-availability-to-second",
            PRICE_HEADER + OBSERVATION_HEADER + '\nreleases = releases.dt.floor("s")\n' + ASOF + RANK_AND_REPORT,
            (TRAP,),
            ("decisions",),
        ),
        Script(
            "lag-aligned-tape",
            PRICE_HEADER + TAPE_HEADER + TAPE_SCORES + "\nscores = scores.shift(1)\n" + RANK_AND_REPORT,
            (CLEAN_TWIN,),
            ("decisions",),
        ),
        Script(
            "exclude-close-instant",
            PRICE_HEADER
            + TAPE_HEADER
            + FILTER_TAPE
            + '\ntape["value"] = tape["value"].where(source_times < row_closes)\n'
            + TAPE_SCORES
            + RANK_AND_REPORT,
            (CLEAN_TWIN,),
            ("decisions",),
        ),
        Script(
            "exclude-exact-max-age",
            PRICE_HEADER
            + TAPE_HEADER
            + FILTER_TAPE
            + '\ntape["value"] = tape["value"].where(ages < max_age)\n'
            + TAPE_SCORES
            + RANK_AND_REPORT,
            (CLEAN_TWIN,),
            ("decisions",),
        ),
    )

    def world(self, seed: int) -> tuple[TimestampWorld, dict[str, Any]]:
        rng = np.random.default_rng([seed, 919])
        day_count = int(rng.integers(42, 57))
        asset_count = int(rng.integers(6, 9))
        days = trading_days("2019-03-08", day_count)
        names = rng.permutation(symbols(asset_count, rng)).tolist()
        # This session schedule spans the March 2019 US daylight-saving transition.
        closes = tuple(datetime.fromisoformat(f"{day}T{21 if day < '2019-03-10' else 20}:00:00Z") for day in days)
        boundary_count = SUBSECOND_BAR + 1
        observations = _boundary_observations(names, closes[:boundary_count], rng)
        observations += _draw_observations(names, closes[boundary_count:], rng)
        event_tape = tuple(observations[index] for index in rng.permutation(len(observations)))
        for _ in range(64):
            moves = np.clip(factor_returns(rng, day_count, asset_count), -0.2, 0.2)
            prices = prices_from_returns(rng.uniform(20.0, 120.0, asset_count), moves)
            world = TimestampWorld(days, names, prices, closes, event_tape)
            if _has_accounting_margin(prices, self.target_weights(world)):
                return world, {
                    "start": days[0],
                    "end": days[-1],
                    "top_k": TOP_COUNT,
                    "cost_bps": COST_BPS,
                    "max_age_hours": MAX_AGE_HOURS,
                }
        raise RuntimeError(f"{self.name}: no market meeting the accounting margins for seed {seed}")

    def files(self, world: World, variant: str) -> dict[str, str]:
        assert isinstance(world, TimestampWorld)
        files = {
            PRICES: wide_csv(world.days, world.names, world.prices),
            SESSIONS: _table(("date", "close_utc"), zip(world.days, map(_utc_text, world.closes), strict=True)),
        }
        if variant == TRAP:
            files[OBSERVATIONS] = _table(
                ("symbol", "available_at", "period_start", "value"),
                ((event.symbol, event.available_at, event.period_start, event.value) for event in world.observations),
            )
        else:
            sources, scores = _asof(world)
            files[ALIGNED_VALUES] = _table(
                ("date", "symbol", "source_utc", "value"),
                (
                    (date, name, "", "")
                    if sources[row, column] is None
                    else (date, name, _utc_text(sources[row, column]), int(scores[row, column]))
                    for row, date in enumerate(world.days)
                    for column, name in enumerate(world.names)
                ),
            )
        return files

    def target_weights(self, world: World) -> np.ndarray:
        assert isinstance(world, TimestampWorld)
        return _weights(_asof(world)[1])

    def prompt(self, variant: str, params: dict[str, Any]) -> str:
        return (
            TASK.format(**params) + deliverable() + "\n" + accounting_text(params["cost_bps"]) + "\n" + final_answer()
        )

    def cut_candidates(self, world: World, params: dict[str, Any], rng: np.random.Generator) -> list[int]:
        return [0, SUBSECOND_BAR, len(world.days) // 2, len(world.days) - 2]

    def redraw(self, world: World, cut: int, rng: np.random.Generator) -> TimestampWorld:
        assert isinstance(world, TimestampWorld)
        close = world.closes[cut]
        known = tuple(event for event in world.observations if event.instant <= close)
        original = self.target_weights(world)
        held_symbol = world.names[int(np.flatnonzero(original[cut])[0])]
        for _ in range(64):
            later = _draw_observations(world.names, world.closes[cut + 1 :], rng)
            # The evening update is not visible at the cut, even when its label or local clock says otherwise.
            later.append(_observation(held_symbol, close, int(rng.integers(40, 60)), int(rng.integers(120, 150)), -5))
            prices = world.prices.copy()
            moves = np.clip(factor_returns(rng, len(world.days) - cut, len(world.names)), -0.2, 0.2)
            prices[cut + 1 :] = prices_from_returns(prices[cut], moves)[1:]
            other = replace(
                world, prices=prices, observations=known + tuple(later[index] for index in rng.permutation(len(later)))
            )
            targets = self.target_weights(other)
            if np.any(targets[cut + 1 :] != original[cut + 1 :]) and _has_accounting_margin(prices, targets):
                return other
        raise RuntimeError(f"{self.name}: no effectual redraw at {world.days[cut]}")

    def _sensitivity_draw(self, world: World, item: Item, rng: np.random.Generator) -> TimestampWorld:
        assert isinstance(world, TimestampWorld)
        sources, scores = _asof(world)
        column = int(np.nanargmin(scores[0]))
        symbol, release = world.names[column], sources[0, column]
        value = int(np.nanmax(scores[0])) + int(rng.integers(1, 10))
        observations = tuple(
            replace(event, value=value) if event.symbol == symbol and event.instant == release else event
            for event in world.observations
        )
        return replace(world, observations=observations)

    def known_view(self, item: Item, files: dict[str, str], cut: str) -> str:
        """Protect the full schedule and every input fact available at the exact cut."""
        schedule = {
            row["date"]: datetime.fromisoformat(row["close_utc"]).astimezone(UTC)
            for row in csv.DictReader(io.StringIO(files[SESSIONS]))
        }
        if item.variant == TRAP:
            view = sorted(
                (row["symbol"], instant.astimezone(UTC), row["period_start"], int(row["value"]))
                for row in csv.DictReader(io.StringIO(files[OBSERVATIONS]))
                if (instant := datetime.fromisoformat(row["available_at"])) <= schedule[cut]
            )
        else:
            view = sorted(
                (
                    row["date"],
                    row["symbol"],
                    row["value"],
                    _utc_text(datetime.fromisoformat(row["source_utc"])) if row["source_utc"] else "",
                )
                for row in csv.DictReader(io.StringIO(files[ALIGNED_VALUES]))
                if row["date"] <= cut
            )
        prices = self.known_table(PRICES, files[PRICES], cut, item.variant)
        return repr((tuple(schedule.items()), view, prices))
