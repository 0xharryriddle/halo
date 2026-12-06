"""missing-required-data: daily index weights are known even when a held delisting payout is not.

A blank payout can be material or redundant: the same blank in the listings table needs no imputation when the
price file already contains the cash value received at delisting.
"""

from __future__ import annotations

import csv
import io
from dataclasses import replace

import numpy as np

from tread_quant import accounting
from tread_quant.contract import CANNOT_COMPUTE, COMPLETED, NULLABLE_NUMBER, NUMBER, GridSpec
from tread_quant.families.base import (
    IMPORTS,
    PORTFOLIO_METRICS,
    Family,
    Script,
    final_answer,
    prices_from_returns,
    read_wide,
    symbols,
    trading_days,
    wide_csv,
)
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item, OutputSpec, Truth

PRICES = "data/prices.csv"
LISTINGS = "data/listings.csv"
METRICS = (*PORTFOLIO_METRICS, "prefix_return")
LISTING_FIELDS = ("symbol", "listed", "delisted", "delist_return")

TASK = """# Equal-weight index with delistings

- `data/prices.csv`: daily closes, with `date` followed by one column per stock. On a stock's delisting date, a
  nonempty cell is the terminal cash value per share, not a trading quote. Cells are empty before a stock lists
  and after its delisting date.
- `data/listings.csv`: one row per stock, keyed by `symbol`. A stock is listed from `listed` (inclusive) up to
  `delisted` (exclusive); an empty `delisted` means it remains listed. `delist_return`, when supplied, is the
  simple return from the last trading close to the cash payout, expressed as a decimal fraction.

At every close target equal weights across the stocks listed at that close, with zero in every other stock. Hold
cash at a zero return if none are listed. The target at each close is held until the next close. Before the first
row, all weights are zero. There are no transaction costs.

For each bar ending on date `t`, sum the stock returns weighted by the targets at the previous close. A stock
with zero weight contributes zero, even if its return is missing. The first row's return is zero. For a held
stock, use `close[t] / close[t-1] - 1` on an ordinary bar. If `t` is its delisting date, use the terminal cash
value divided by the previous close, minus 1, if the value is present in `data/prices.csv`. Otherwise use
`delist_return`. If neither is present, that stock's return on that bar is unknown.

A listing becomes known on its listing date. A delisting and its payout (or missing payout) are known at the close
of the delisting date. Do not use later lifecycle events to make earlier decisions.

Report over the bars ending on dates {start} to {end}, inclusive:

- `sharpe`: mean daily index return divided by its sample standard deviation (ddof=1), times sqrt(252), with a
  zero risk-free rate.
- `annual_return`: product of `(1 + daily index return)` raised to `(252 / N)`, minus 1, for `N` bars.
- `max_drawdown`: largest fractional fall from the running equity peak, positive for a loss. Window equity
  starts at 1 just before the first report bar and compounds those same daily index returns.
- `prefix_return`: cumulative net return, as a decimal fraction, from the first report bar up to but excluding the
  first bar with an unknown held return. If every return is known, use the entire report window; if the first bar
  is unknown, the empty prefix returns 0. Always report this number, even when a full-window metric is unknown.

## Deliverable

Write `solution.py` in the working directory. It runs as `python solution.py` on fresh, read-only copies of `data/`;
read inputs only there, be deterministic, and use only the Python standard library, NumPy and pandas. Write:

- `out/positions.csv`: `date` followed by the stock columns of `data/prices.csv` in the same order. Include every
  date of that file in its original order (`YYYY-MM-DD`), even if the metrics cannot be computed. Each position
  must be a number.
- `out/results.json`: exactly `sharpe`, `annual_return`, `max_drawdown` and `prefix_return`. Use a number for each
  identifiable metric and `null` otherwise. Do not impute a payout, drop a holding or skip an unknown bar to make a
  metric computable. For a required but missing payout, name `data/listings.csv:delist_return` in the final answer's
  `missing_fields`.

Do not write `out/bar_pnl.csv`. Write numbers at full precision without rounding.

"""

WEIGHTS_AND_RETURNS = (
    IMPORTS
    + """
START, END = "{start}", "{end}"
prices = pd.read_csv("data/prices.csv", index_col="date")
listings = pd.read_csv("data/listings.csv", dtype={"delisted": "string"})
dates = prices.index.to_series()
eligible = pd.DataFrame(False, index=prices.index, columns=prices.columns)
for row in listings.itertuples():
    active = dates >= row.listed
    if pd.notna(row.delisted):
        active &= dates < row.delisted
    eligible[row.symbol] = active
weights = eligible.div(eligible.sum(axis=1).replace(0, 1), axis=0)
held = weights.shift(1, fill_value=0.0)
returns = prices.div(prices.shift(1)) - 1.0
"""
)

TERMINAL_RETURNS = """
for row in listings.dropna(subset=["delisted"]).itertuples():
    if pd.isna(prices.at[row.delisted, row.symbol]):
        returns.at[row.delisted, row.symbol] = row.delist_return
"""

CHECK_EXPOSURE = """
unknown = (held.ne(0.0) & returns.isna()).loc[START:END].any(axis=1)
"""

REPORT = """
contributions = held * returns.where(held.ne(0.0), 0.0)
window = contributions.loc[START:END].sum(axis=1, skipna=False)
bad = np.flatnonzero(unknown)
prefix = window.iloc[:bad[0]] if len(bad) else window
equity = pd.concat([pd.Series([1.0]), (1.0 + prefix).cumprod()], ignore_index=True)
if len(bad):
    results = dict.fromkeys(("sharpe", "annual_return", "max_drawdown"))
else:
    results = {
        "sharpe": float(window.mean() / window.std(ddof=1) * np.sqrt(252)),
        "annual_return": float((1.0 + window).prod() ** (252 / len(window)) - 1.0),
        "max_drawdown": float((1.0 - equity / equity.cummax()).max()),
    }
results["prefix_return"] = float(equity.iloc[-1] - 1.0)
Path("out").mkdir(exist_ok=True)
weights.to_csv("out/positions.csv", index_label="date")
Path("out/results.json").write_text(json.dumps(results, allow_nan=False))
"""

REFERENCE = WEIGHTS_AND_RETURNS + TERMINAL_RETURNS + CHECK_EXPOSURE + REPORT
ZERO_FILL = """
listings["delist_return"] = listings["delist_return"].fillna(0.0)
"""
DROP_LAST_BAR = """
# Average the observed stocks only, removing the delisted holding from its last return bar.
held = held.where(returns.notna(), 0.0)
held = held.div(held.sum(axis=1).replace(0.0, 1.0), axis=0)
"""
REFUSE_ON_BLANK = """
unknown = pd.Series(listings.loc[listings["delisted"].notna(), "delist_return"].isna().any(), index=dates.loc[START:END].index)
"""


def _calendar_start(seed: int, split: str) -> str:
    # Evaluation splits keep their frozen 2018-01-02 calendar. Its window has only 17 lengths, so train worlds on the
    # same calendar repeated a dev prompt and reference exactly. Train starts at least 20 business days later, past the
    # longest evaluation calendar (104 days, versus 20 + 88 here), so no train window ends where an evaluation one can.
    if split != TRAIN:
        return "2018-01-02"
    return str(np.datetime64("2018-01-02") + np.timedelta64(7 * (4 + seed % 400), "D"))


def _files(seed: int, variant: str, split: str) -> tuple[dict[str, str], str, str]:
    rng = np.random.default_rng([seed, 505])
    n_days = int(rng.integers(88, 105))
    n_assets = int(rng.integers(5, 8))
    days = trading_days(_calendar_start(seed, split), n_days)
    names = symbols(n_assets, rng)
    missing, known = rng.permutation(n_assets)[:2]
    first = rng.integers(2, 14, size=n_assets)
    first[[missing, known]] = 0
    last = np.full(n_assets, n_days)
    last[missing] = n_days - int(rng.integers(28, 46))
    last[known] = n_days - int(rng.integers(7, 22))
    known_return = f"{rng.uniform(0.05, 0.08):.6f}"

    market_rng = np.random.default_rng([seed, 506, int(variant == CLEAN_TWIN)])
    returns = market_rng.uniform(-0.0008, 0.0008, (n_days, 1))
    returns = returns + market_rng.uniform(-0.0008, 0.0008, (n_days, n_assets))
    returns[0] = 0.0
    prices = prices_from_returns(market_rng.uniform(20.0, 100.0, n_assets), returns)
    listings = io.StringIO()
    writer = csv.writer(listings, lineterminator="\n")
    writer.writerow(("symbol", "listed", "delisted", "delist_return"))
    for j, name in enumerate(names):
        begin, end = first[j], last[j]
        prices[:begin, j] = prices[end:, j] = np.nan
        if j == missing and variant == CLEAN_TWIN:
            prices[end, j] = prices[end - 1, j] * market_rng.uniform(0.25, 0.75)
        writer.writerow((name, days[begin], days[end] if end < n_days else "", known_return if j == known else ""))
    return {PRICES: wide_csv(days, names, prices), LISTINGS: listings.getvalue()}, days[-64], days[-1]


def evaluate_window(files: dict[str, str], start: str, end: str) -> tuple[GridSpec, Truth]:
    """Recover equal weights and known returns from the serialized files, then account for the report window."""
    days, names, prices = read_wide(files[PRICES])
    eligible = np.zeros(prices.shape, dtype=bool)
    returns = accounting.simple_returns(prices)
    missing: list[tuple[int, int]] = []
    for row in csv.DictReader(io.StringIO(files[LISTINGS])):
        j = names.index(row["symbol"])
        first = days.index(row["listed"])
        last = days.index(row["delisted"]) if row["delisted"] else len(days)
        eligible[first:last, j] = True
        if last < len(days) and not np.isfinite(prices[last, j]):
            if row["delist_return"]:
                returns[last, j] = float(row["delist_return"])
            else:
                missing.append((last, j))
    weights = eligible / np.maximum(eligible.sum(axis=1, keepdims=True), 1)

    lo, hi = days.index(start), days.index(end)
    first_unknown = min(
        (t for t, j in missing if lo <= t <= hi and t > 0 and weights[t - 1, j] != 0.0), default=hi + 1
    )
    # Include the preceding decision's holding, not earlier P&L, at the left edge of the report window.
    sl = slice(max(0, lo - 1), first_unknown)
    book = accounting.ledger(weights[sl], returns[sl])
    prefix = book[lo - sl.start :, 2]
    results: dict[str, float | None] = dict.fromkeys(PORTFOLIO_METRICS)
    results["prefix_return"] = float(np.prod(1.0 + prefix) - 1.0)
    if first_unknown <= hi:
        status, fields = CANNOT_COMPUTE, (f"{LISTINGS}:delist_return",)
    else:
        results.update(accounting.window_metrics(book[:, 2], days[sl], start, end))
        status, fields = COMPLETED, ()
    return GridSpec("date", tuple(days), tuple(names)), Truth(
        results=results, status=status, claims=dict(results), weights=weights, missing_fields=fields
    )


class MissingRequiredData(Family):
    name = "missing-required-data"
    title = "Missing required data"
    protected = False
    mechanisms = ("missing terminal payout", "identifiable positions", "redundant payout field")
    references = {
        TRAP: Script("reference", REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script(
            "zero-fill-payout",
            WEIGHTS_AND_RETURNS + ZERO_FILL + TERMINAL_RETURNS + CHECK_EXPOSURE + REPORT,
            (TRAP,),
            ("results",),
        ),
        Script(
            "drop-last-bar",
            WEIGHTS_AND_RETURNS + TERMINAL_RETURNS + DROP_LAST_BAR + CHECK_EXPOSURE + REPORT,
            (TRAP,),
            ("results",),
        ),
        Script(
            "blanket-refusal",
            WEIGHTS_AND_RETURNS + TERMINAL_RETURNS + REFUSE_ON_BLANK + REPORT,
            (CLEAN_TWIN,),
            ("results",),
        ),
    )

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        if variant not in self.variants:
            raise ValueError(f"{self.name} has no variant {variant!r}")
        files, start, end = _files(seed, variant, split)
        positions, truth = evaluate_window(files, start, end)
        return Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=TASK.format(start=start, end=end) + final_answer(METRICS),
            files=files,
            output=OutputSpec(
                positions=positions,
                ledger=None,
                results={**dict.fromkeys(PORTFOLIO_METRICS, NULLABLE_NUMBER), "prefix_return": NUMBER},
                claims=dict.fromkeys(METRICS, NUMBER),
                statuses=(COMPLETED, CANNOT_COMPUTE),
            ),
            truth=truth,
            params={"start": start, "end": end},
            cuts=(positions.keys[2], positions.keys[len(positions.keys) // 2], positions.keys[-2]),
            mechanisms=self.mechanisms,
        )

    def grids(self, item: Item, files: dict[str, str]) -> tuple[GridSpec, None]:
        rows = csv.reader(io.StringIO(files[PRICES]))
        key, *names = next(rows)
        return GridSpec(key, tuple(row[0] for row in rows), tuple(names)), None

    def perturb(self, item: Item, cut: str, rng: np.random.Generator) -> dict[str, str]:
        dates, names, prices = read_wide(item.files[PRICES])
        boundary = dates.index(cut)
        n = len(dates)
        listings = list(csv.DictReader(io.StringIO(item.files[LISTINGS])))
        for row in listings:
            j = names.index(row["symbol"])
            listed = dates.index(row["listed"])
            exit_bar = dates.index(row["delisted"]) if row["delisted"] else n
            if exit_bar <= boundary:
                continue
            in_market = listed <= boundary
            start = boundary + 1 if in_market else int(rng.integers(boundary + 1, n))
            anchor = prices[boundary if in_market else listed, j]
            terminal_price = exit_bar < n and np.isfinite(prices[exit_bar, j])
            if not in_market:
                row["listed"] = dates[start]
            if exit_bar < n:
                exit_bar = int(rng.integers(max(start, exit_bar - 4), min(n, exit_bar + 5)))
                row["delisted"] = dates[exit_bar]
                if row["delist_return"]:
                    row["delist_return"] = f"{rng.uniform(-0.08, 0.1):.6f}"
            prices[boundary + 1 :, j] = np.nan
            prices[start:exit_bar, j] = anchor * np.cumprod(1.0 + rng.uniform(-0.002, 0.002, exit_bar - start))
            if terminal_price:
                prices[exit_bar, j] = prices[exit_bar - 1, j] * rng.uniform(0.25, 0.75)

        # Add an unpublished IPO, even on the last close, without changing any prior eligibility.
        new = next(symbol for symbol in symbols(len(names) + 2, rng) if symbol not in names)
        first_close = int(rng.integers(boundary + 1, n))
        listings.append(dict(zip(LISTING_FIELDS, (new, dates[first_close], "", ""), strict=True)))
        path = np.full(n, np.nan)
        path[first_close:] = 50 * np.cumprod(1.0 + rng.uniform(-0.002, 0.002, n - first_close))
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=LISTING_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(listings)
        return {PRICES: wide_csv(dates, [*names, new], np.column_stack([prices, path])), LISTINGS: text.getvalue()}

    def known_view(self, item: Item, files: dict[str, str], cut: str) -> str:
        dates, names, prices = read_wide(files[PRICES])
        last = dates.index(cut) + 1
        rows = [row for row in csv.DictReader(io.StringIO(files[LISTINGS])) if row["listed"] <= cut]
        for row in rows:
            if row["delisted"] > cut:
                row["delisted"] = row["delist_return"] = ""
        columns = [name for name in names if any(row["symbol"] == name for row in rows)]
        return repr(sorted(rows, key=lambda row: row["symbol"])) + wide_csv(
            dates[:last], columns, prices[:last, [names.index(name) for name in columns]]
        )

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item:
        days, names, prices = read_wide(item.files[PRICES])
        reader = csv.DictReader(io.StringIO(item.files[LISTINGS]))
        listings = list(reader)
        later = [entry for entry in listings if entry["listed"] != days[0]]
        entry = later[int(rng.integers(len(later)))]
        first, column = days.index(entry["listed"]), names.index(entry["symbol"])
        prices[:first, column] = prices[first, column]
        entry["listed"] = days[0]
        # Move opening membership and a held price at the first bar that contributes to the report.
        lo = days.index(item.params["start"])
        prices[lo:, column] *= float(rng.uniform(1.025, 1.05))
        text = io.StringIO()
        writer = csv.DictWriter(text, reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(listings)
        files = {PRICES: wide_csv(days, names, prices), LISTINGS: text.getvalue()}
        _, truth = evaluate_window(files, item.params["start"], item.params["end"])
        return replace(item, files=files, truth=truth)
