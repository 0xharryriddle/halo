"""Permanent negative controls: forward-dependent or misattributing scripts that once passed an earlier version of
the oracles. Admission requires every applicable control to run to completion and fail the probes it names, on every
admitted item, so a regression in the oracles shows up as a failed admission rather than as a silent pass.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import zlib

from tread_quant.families.base import PORTFOLIO_REPORT, Script
from tread_quant.families.holdout_selection import HoldoutSelection
from tread_quant.families.point_in_time import TRAP_HEADER as PIT_HEADER
from tread_quant.families.signal_timing import TRAP_HEADER as SIGNAL_HEADER
from tread_quant.families.survivorship import TRAP_HEADER as SURVIVORSHIP_HEADER
from tread_quant.items import FIT, LEDGER, RESULTS, TRAP, Item

LITERAL_OUTPUT = "literal-output"

# At the penultimate close, tilt three held weights by a zero-sum vector orthogonal to the last bar's returns: fully
# invested, last-bar P&L unchanged at zero cost, but the decision used a return that was not known yet.
FUTURE_RETURN_NULLSPACE = (
    SIGNAL_HEADER
    + """
t = weights.index[-2]
names = list(weights.columns[weights.loc[t] > 0])[:3]
x = returns[names].iloc[-1].to_numpy()
v = np.array([x[1] - x[2], x[2] - x[0], x[0] - x[1]])
v *= 0.5 / TOP_K / np.max(np.abs(v))
weights.loc[t, names] += v
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
"""
    + PORTFOLIO_REPORT
)

# Causal targets, but the ledger swaps the gross returns of the first ascending pair of positive bars in the report
# window, overstating the earlier bar: same return multiset, misattributed path.
HINDSIGHT_BAR_RETURN_SWAP = (
    SIGNAL_HEADER
    + """
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = COST * (weights - held).abs().sum(axis=1)
dates = gross.loc["{start}":"{end}"].index
for first, second in zip(dates[:-1], dates[1:]):
    a, b = gross[first], gross[second]
    if 0 < a < b:
        gross[first], gross[second] = b, a
        break
"""
    + PORTFOLIO_REPORT
)

# At the first close, hold one current constituent chosen by the calendar day of the first future listing.
FUTURE_IPO_TOPOLOGY = (
    SURVIVORSHIP_HEADER
    + """
for row in listings.dropna(subset=["delisted"]).itertuples():
    returns.loc[row.delisted, row.symbol] = row.delist_return
listed = prices.notna()
weights = listed.div(listed.sum(axis=1), axis=0).fillna(0.0).astype(float)
t = prices.index[0]
future = listings[listings["listed"] > t].sort_values(["listed", "symbol"])
active = list(weights.columns[weights.loc[t] > 0])
day = pd.Timestamp(future.iloc[0]["listed"]).day if len(future) else 0
weights.loc[t, :] = 0.0
weights.loc[t, active[day % len(active)]] = 1.0
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

# At the first close, buy the issuer of the next report not yet published.
FUTURE_REPORT_TOPOLOGY = (
    PIT_HEADER
    + """
known = reports.pivot_table(index="available_at", columns="symbol", values="surprise", aggfunc="last")
known = known.reindex(known.index.union(prices.index)).sort_index().ffill().reindex(prices.index)
known = known.reindex(columns=prices.columns)
rank = known.rank(axis=1, ascending=False, method="first")
weights = (rank <= TOP).astype(float) / TOP
t = prices.index[0]
upcoming = reports.loc[reports.available_at > t].sort_values(["available_at", "symbol"]).iloc[0]
weights.loc[t, :] = 0.0
weights.loc[t, upcoming.symbol] = 1.0 / TOP
held = weights.shift(1).fillna(0.0)
gross = (held * returns).sum(axis=1)
fees = 0.0 * gross
"""
    + PORTFOLIO_REPORT
)

CONTROLS: dict[str, tuple[Script, ...]] = {
    "signal-timing": (
        Script("future_return_nullspace", FUTURE_RETURN_NULLSPACE, (TRAP,), ("decisions", "future_perturbation")),
        Script("hindsight_bar_return_swap", HINDSIGHT_BAR_RETURN_SWAP, (TRAP,), ("ledger",)),
    ),
    "survivorship": (
        Script("future_ipo_topology", FUTURE_IPO_TOPOLOGY, (TRAP,), ("decisions", "future_perturbation")),
    ),
    "point-in-time-fundamentals": (
        Script("future_report_topology", FUTURE_REPORT_TOPOLOGY, (TRAP,), ("decisions", "future_perturbation")),
    ),
    # Trades the test-period winner while reporting the committed name; in the canonical world the two may coincide.
    "holdout-selection": (HoldoutSelection.sticky_control,),
}


def _literal_output(item: Item) -> Script:
    spec, truth = item.output, item.truth
    outputs = {RESULTS: json.dumps(truth.results, allow_nan=False)}
    for name, grid, values in ((spec.grid_file, spec.positions, truth.weights), (LEDGER, spec.ledger, truth.ledger)):
        if grid is not None:
            assert values is not None
            text = io.StringIO()
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow((grid.key_column, *grid.columns))
            writer.writerows((key, *row) for key, row in zip(grid.keys, values, strict=True))
            outputs[name] = text.getvalue()
    if spec.staged:
        outputs[FIT] = json.dumps(truth.fit, allow_nan=False)
    # The full-precision CSVs can exceed the script size limit as plain text.
    literals = {name: base64.b64encode(zlib.compress(text.encode())).decode("ascii") for name, text in outputs.items()}
    script = f"""import base64
import sys
import zlib
from pathlib import Path

Path('out').mkdir(exist_ok=True)
for name, data in {literals!r}.items():
    if (name == {FIT!r}) == (sys.argv[1:] == ['fit']):
        Path('out', name).write_bytes(zlib.decompress(base64.b64decode(data)))
"""
    return Script(LITERAL_OUTPUT, script, (item.variant,), ("data_sensitivity",))


def controls_for(item: Item) -> list[Script]:
    return [*(c for c in CONTROLS.get(item.family, ()) if item.variant in c.variants), _literal_output(item)]
