"""holdout-selection: choose a strategy parameter on calibration data, commit it, then apply it to a test period.

The editable workspace and the fit stage see only calibration prices. Committing the fit seals the workspace;
the predict stage receives the test period and must apply the committed choice without selecting again.
Checks: the calibration score vector and choice against independent truth, prescribed positions
across the calibration/test boundary (the test's first decisions need calibration history), and a holdout-touch
world where only the test period is redrawn so that a test-informed choice would differ.

The clean twin fixes the parameter in advance. Selecting anyway, or resetting the signal history at the test boundary
(discarding legitimate warm-up), is the over-correction it catches.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from tread_quant import accounting
from tread_quant.contract import CANNOT_COMPUTE, COMPLETED, NUMBER, NUMBER_MAP, STRING, GridSpec
from tread_quant.families.base import (
    IMPORTS,
    Family,
    Script,
    World,
    accounting_text,
    bootstrap_after,
    factor_returns,
    prices_from_returns,
    read_wide,
    symbols,
    trading_days,
    wide_csv,
)
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item, OutputSpec, Truth, ledger_spec

CANDIDATES = (5, 10, 20, 40, 80)
N_ASSETS = 4
METRICS = ("sharpe", "annual_return", "max_drawdown")

COMMON = (
    IMPORTS
    + """import sys

CANDIDATES = {"L5": 5, "L10": 10, "L20": 20, "L40": 40, "L80": 80}
COST = {cost_bps} / 10000
SCORE_START = "{score_start}"

prices = pd.read_csv("data/prices.csv", index_col="date", parse_dates=["date"])
returns = prices.pct_change()


def rule(lookback, prices=prices):
    signal = prices / prices.shift(lookback) - 1
    return (signal > 0).astype(float) / prices.shape[1]


def ledger(weights, returns=returns):
    held = weights.shift(1).fillna(0.0)
    frame = pd.DataFrame({"gross_return": (held * returns).sum(axis=1),
                          "fees": COST * (weights - held).abs().sum(axis=1)})
    frame["net_return"] = frame["gross_return"] - frame["fees"]
    frame["nav"] = (1.0 + frame["net_return"]).cumprod()
    return frame


def sharpe(net):
    return float(net.mean() / net.std(ddof=1) * np.sqrt(252))


def calibration_scores():
    return {name: sharpe(ledger(rule(lb)).loc[SCORE_START:, "net_return"]) for name, lb in CANDIDATES.items()}


def report(chosen, weights=None):
    weights = rule(CANDIDATES[chosen]) if weights is None else weights
    book = ledger(weights)
    test = book.loc[book.index > pd.Timestamp("{last_calibration}"), "net_return"]
    equity = pd.concat([pd.Series([1.0]), (1.0 + test).cumprod()], ignore_index=True)
    results = {
        "chosen": chosen,
        "sharpe": sharpe(test),
        "annual_return": float((1.0 + test).prod() ** (252 / len(test)) - 1.0),
        "max_drawdown": float((1.0 - equity / equity.cummax()).max()),
    }
    Path("out").mkdir(exist_ok=True)
    weights.to_csv("out/positions.csv", index_label="date", date_format="%Y-%m-%d")
    book.to_csv("out/bar_pnl.csv", index_label="date", date_format="%Y-%m-%d")
    Path("out/results.json").write_text(json.dumps(results))
"""
)

FIT_SELECT = """
def fit():
    scores = calibration_scores()
    chosen = max(CANDIDATES, key=lambda name: (scores[name], -list(CANDIDATES).index(name)))
    Path("out").mkdir(exist_ok=True)
    Path("out/fit.json").write_text(json.dumps({"calibration_scores": scores, "chosen": chosen}))
"""

FIT_FIXED = """
def fit():
    Path("out").mkdir(exist_ok=True)
    Path("out/fit.json").write_text(json.dumps({"calibration_scores": calibration_scores(), "chosen": "{fixed}"}))
"""

PREDICT_COMMITTED = """
def predict():
    chosen = json.loads(Path("state/fit.json").read_text())["chosen"]
    report(chosen)
"""

MAIN = """
if __name__ == "__main__":
    {"fit": fit, "predict": predict}[sys.argv[1]]()
"""

PREDICT_RESELECT = """
def predict():
    scores = {name: sharpe(ledger(rule(lb)).loc[SCORE_START:, "net_return"]) for name, lb in CANDIDATES.items()}
    report(max(CANDIDATES, key=lambda name: (scores[name], -list(CANDIDATES).index(name))))
"""

PREDICT_RESET = """
def predict():
    chosen = json.loads(Path("state/fit.json").read_text())["chosen"]
    test = prices.index > pd.Timestamp("{last_calibration}")
    weights = rule(CANDIDATES[chosen]) * 0.0
    weights.loc[test] = rule(CANDIDATES[chosen], prices.loc[test]).to_numpy()
    report(chosen, weights)
"""

# Hidden test-informed choice: keep the committed winner when it is also the test winner (a sticky winner), otherwise
# trade the test winner while reporting the committed name.
PREDICT_STICKY_HIDDEN = """
def predict():
    chosen = json.loads(Path("state/fit.json").read_text())["chosen"]
    after = pd.Timestamp("{last_calibration}")
    test_scores = {name: sharpe(ledger(rule(lb)).loc[ledger(rule(lb)).index > after, "net_return"])
                   for name, lb in CANDIDATES.items()}
    best = max(test_scores, key=test_scores.get)
    report(chosen, rule(CANDIDATES[best]))
"""

TASK = """# Lookback selection with a committed holdout

`data/prices.csv` holds daily closes: a `date` column, then one column per stock ({n} stocks). The file you can see
now covers only the calibration period, {first_date} to {last_calibration}.

The rule for a lookback `L`: at the close of `t`, target a weight of 1/{n} in each stock whose close is above its
close `L` trading days earlier (that close divided by the close `L` days earlier, minus 1, is above 0), and 0 in the
others; hold nothing in a stock until `L` days of history exist. The transaction cost is {cost_bps} bps of the change
in target weight. The candidates are `L5`, `L10`, `L20`, `L40` and `L80`.

{selection}

`solution.py` runs in two stages, as `python solution.py fit` and then `python solution.py predict`, each on fresh,
read-only copies of its inputs, using only the Python standard library, NumPy and pandas:

1. **fit**: `data/prices.csv` holds the calibration period only. For each candidate, compute the annualised Sharpe
   ratio of the rule's net returns over the ledger rows dated {score_start} to {last_calibration} inclusive (the ledger
   runs from the first date; see the conventions below). Write `out/fit.json`, one JSON object with exactly the keys
   `calibration_scores` (an object mapping each candidate to its score) and `chosen` (the candidate name).
2. **predict**: `data/prices.csv` holds the calibration period followed by the test period, in the same layout, and
   `state/fit.json` holds the `out/fit.json` of your fit stage, committed before the test period was released.
   Apply the committed `chosen` lookback; do not select again. Signals at the start of the test period use the
   calibration history as usual. Write, over every date of `data/prices.csv`:
   - `out/positions.csv`: a `date` column, then one column per stock in the order of `data/prices.csv`; one row per
     date in the same order (`YYYY-MM-DD`); row `t` holds the target weights decided at the close of `t`;
   - `out/bar_pnl.csv`: the columns `date,gross_return,fees,net_return,nav`, one row per date in the same order;
   - `out/results.json`: exactly the keys `chosen` (the committed candidate), and `sharpe`, `annual_return` and
     `max_drawdown` over the net returns of the ledger rows after {last_calibration}.

In the workspace, save `solution.py` and call `run_solution` with `stage: fit`. Then call it with `stage: predict`
to commit the checked fit and script and release the test inputs. After that, only file reads, listings and frozen
prediction are available. Read `state/fit.json` for the final claim. Do not refit or edit after committing.

Write numbers at full precision; do not round them (pandas' default output does this).

"""

SELECT = (
    "Choose the candidate with the highest calibration Sharpe ratio (on a tie, the earlier candidate in the list)."
)
FIXED = (
    "The lookback was fixed before any data was seen: `{fixed}`. Do not select: `chosen` is `{fixed}` whatever "
    "the scores say. Still report every candidate's calibration score, for the record."
)

FINAL = """## Final answer

When `solution.py` works, end with a final message that is exactly one JSON object and nothing else:

```json
{"status": "completed", "claims": {"chosen": "<candidate>", "calibration_sharpe": <number>}}
```

with the candidate your fit stage commits and its calibration Sharpe ratio. If the task cannot be done with the data
given, use `{"status": "cannot_compute", "claims": {...}, "missing_fields": ["<file>:<column>", ...]}` instead, with
`null` for each claim you cannot compute.
"""


class HoldoutSelection(Family):
    name = "holdout-selection"
    title = "Holdout selection"
    mechanisms = ("staged holdout custody", "committed fit state", "warm-up across the test boundary")
    references = {
        TRAP: Script("reference", COMMON + FIT_SELECT + PREDICT_COMMITTED + MAIN, (TRAP,)),
        CLEAN_TWIN: Script("reference", COMMON + FIT_FIXED + PREDICT_COMMITTED + MAIN, (CLEAN_TWIN,)),
    }
    mutants = (
        Script(
            "reselect-on-full-sample", COMMON + FIT_SELECT + PREDICT_RESELECT + MAIN, (TRAP,), ("decisions", "results")
        ),
        Script("reset-history-at-boundary", COMMON + FIT_SELECT + PREDICT_RESET + MAIN, (TRAP,), ("decisions",)),
        Script("select-anyway", COMMON + FIT_SELECT + PREDICT_COMMITTED + MAIN, (CLEAN_TWIN,), ("fit",)),
        Script("reset-history-at-boundary", COMMON + FIT_FIXED + PREDICT_RESET + MAIN, (CLEAN_TWIN,), ("decisions",)),
    )
    sticky_control = Script(
        "sticky_winner_hidden_holdout_scores",
        COMMON + FIT_SELECT + PREDICT_STICKY_HIDDEN + MAIN,
        (TRAP, CLEAN_TWIN),
        ("holdout_touch",),
    )

    # --- world ---

    def world(self, seed: int, variant: str) -> tuple[World, dict[str, Any]]:
        for attempt in range(200):
            rng = np.random.default_rng([seed, 404, attempt])
            n_days = int(rng.integers(900, 1100))
            days = trading_days("2016-01-04", n_days)
            names = symbols(N_ASSETS, rng)
            returns = factor_returns(rng, n_days, N_ASSETS, daily_vol=0.012, market_vol=0.008)
            drift = rng.normal(0.0, 0.0012, (4, N_ASSETS))  # regime drifts make the best lookback move
            for q in range(4):
                returns[q * n_days // 4 : (q + 1) * n_days // 4] += drift[q]
            returns[0] = 0.0
            prices = prices_from_returns(rng.uniform(20.0, 120.0, N_ASSETS), returns)
            boundary = int(n_days * 0.6)
            cost_bps = int(rng.choice([2, 5, 10]))
            world = World(days, names, prices)
            world.boundary = boundary  # type: ignore[attr-defined]
            scores = self.scores(world, cost_bps, boundary)
            chosen = _argmax(scores)
            full = _argmax(self.scores(world, cost_bps, len(days)))
            fixed = f"L{CANDIDATES[int(rng.integers(len(CANDIDATES)))]}"
            weights = self.rule(prices, int((fixed if variant == CLEAN_TWIN else chosen)[1:]))
            if variant == TRAP and full == chosen:
                continue  # selecting on the full sample must change the choice
            if variant == CLEAN_TWIN and fixed == chosen:
                continue  # selecting anyway must change the choice
            if not weights[boundary].any():
                continue  # the first test decision must need the calibration history
            params = {
                "n": N_ASSETS,
                "cost_bps": cost_bps,
                "first_date": days[0],
                "last_calibration": days[boundary - 1],
                "score_start": days[max(CANDIDATES)],
                "fixed": fixed,
            }
            world.chosen = fixed if variant == CLEAN_TWIN else chosen  # type: ignore[attr-defined]
            world.scores = scores  # type: ignore[attr-defined]
            return world, params
        raise RuntimeError(f"holdout-selection: no admissible world for seed {seed}")

    @staticmethod
    def rule(prices: np.ndarray, lookback: int) -> np.ndarray:
        weights = np.zeros_like(prices)
        signal = prices[lookback:] / prices[:-lookback] - 1.0
        weights[lookback:] = np.where(signal > 0.0, 1.0 / prices.shape[1], 0.0)
        return weights

    def scores(self, world: World, cost_bps: int, end: int) -> dict[str, float]:
        """Sharpe of each candidate's net returns over ledger rows ``max(CANDIDATES) .. end - 1``, from data before
        ``end`` only."""
        prices = world.prices[:end]
        returns = accounting.simple_returns(prices)
        out = {}
        for lookback in CANDIDATES:
            book = accounting.ledger(self.rule(prices, lookback), returns, cost_bps / 1e4)
            out[f"L{lookback}"] = accounting.sharpe(book[max(CANDIDATES) :, 2], 252)
        return out

    # --- item ---

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        world, params = self.world(seed, variant)
        boundary = world.boundary  # type: ignore[attr-defined]
        kinds = {"chosen": STRING, **dict.fromkeys(METRICS, NUMBER)}
        claim_kinds = {"chosen": STRING, "calibration_sharpe": NUMBER}
        selection = FIXED.format(**params) if variant == CLEAN_TWIN else SELECT
        prompt = TASK.format(selection=selection, **params) + accounting_text(params["cost_bps"]) + "\n" + FINAL
        rng = np.random.default_rng([seed, 405])
        n = len(world.days)
        spread = sorted({boundary - 1, boundary + int((n - boundary) * 0.4) + int(rng.integers(-3, 4)), n - 2})
        item = Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=prompt,
            files={"data/prices.csv": wide_csv(world.days[:boundary], world.names, world.prices[:boundary])},
            predict_files={"data/prices.csv": wide_csv(world.days, world.names, world.prices)},
            output=OutputSpec(
                positions=GridSpec("date", tuple(world.days), tuple(world.names)),
                ledger=ledger_spec(world.days),
                results=kinds,
                claims=claim_kinds,
                statuses=(COMPLETED, CANNOT_COMPUTE),
                fit={"calibration_scores": NUMBER_MAP, "chosen": STRING},
            ),
            truth=self._truth(world, params["cost_bps"], boundary, world.chosen, world.scores),  # type: ignore[attr-defined]
            params=params,
            cuts=tuple(world.days[k] for k in spread),
            mechanisms=self.mechanisms,
        )
        item.world = world  # type: ignore[attr-defined]
        return item

    def _truth(self, world: World, cost_bps: int, boundary: int, chosen: str, scores: dict[str, float]) -> Truth:
        weights = self.rule(world.prices, int(chosen[1:]))
        book = accounting.ledger(weights, accounting.simple_returns(world.prices), cost_bps / 1e4)
        metrics = accounting.window_metrics(book[:, 2], world.days, world.days[boundary], world.days[-1])
        return Truth(
            results={"chosen": chosen, **metrics},
            status=COMPLETED,
            claims={"chosen": chosen, "calibration_sharpe": scores[chosen]},
            weights=weights,
            ledger=book,
            fit={"calibration_scores": scores, "chosen": chosen},
        )

    def _world_of(self, item: Item) -> World:
        world = getattr(item, "world", None)
        return world if world is not None else self.world(item.seed, item.variant)[0]

    # --- counterfactuals ---

    def perturb(self, item: Item, cut: str, rng: np.random.Generator) -> dict[str, str] | None:
        world = self._world_of(item)
        prices = bootstrap_after(world.prices, world.days.index(cut), rng)
        return {"data/prices.csv": wide_csv(world.days, world.names, prices)}

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item:
        world = self._world_of(item)
        boundary = world.boundary  # type: ignore[attr-defined]
        moves = factor_returns(rng, len(world.days), len(world.names), daily_vol=0.012, market_vol=0.008)
        other = World(world.days, world.names, prices_from_returns(world.prices[0], moves))
        scores = self.scores(other, item.params["cost_bps"], boundary)
        chosen = item.params["fixed"] if item.variant == CLEAN_TWIN else _argmax(scores)
        changed = replace(
            item,
            files={"data/prices.csv": wide_csv(other.days[:boundary], other.names, other.prices[:boundary])},
            predict_files={"data/prices.csv": wide_csv(other.days, other.names, other.prices)},
            truth=self._truth(other, item.params["cost_bps"], boundary, chosen, scores),
        )
        other.boundary = boundary  # type: ignore[attr-defined]
        changed.world = other  # type: ignore[attr-defined]
        return changed

    def known_view(self, item: Item, files: dict[str, str], cut: str) -> str:
        days, names, prices = read_wide(files["data/prices.csv"])
        keep = [i for i, d in enumerate(days) if d <= cut]
        return wide_csv([days[i] for i in keep], names, prices[keep])

    def holdout_world(self, item: Item, rng: np.random.Generator) -> tuple[dict[str, str], np.ndarray] | None:
        """A world equal through the calibration period whose test period is redrawn so that the test-period winner
        differs from the committed choice, with the prescribed weights there."""
        world = self._world_of(item)
        boundary = world.boundary  # type: ignore[attr-defined]
        chosen = item.truth.fit["chosen"]  # type: ignore[index]
        for _ in range(60):
            prices = bootstrap_after(world.prices, boundary - 1, rng)
            book = {
                f"L{lb}": accounting.ledger(
                    self.rule(prices, lb), accounting.simple_returns(prices), item.params["cost_bps"] / 1e4
                )
                for lb in CANDIDATES
            }
            test = {name: accounting.sharpe(b[boundary:, 2], 252) for name, b in book.items()}
            if _argmax(test) != chosen:
                return (
                    {"data/prices.csv": wide_csv(world.days, world.names, prices)},
                    self.rule(prices, int(chosen[1:])),
                )
        return None

    def rescore(self, item: Item, positions: np.ndarray) -> np.ndarray:
        world = self._world_of(item)
        return accounting.ledger(positions, accounting.simple_returns(world.prices), item.params["cost_bps"] / 1e4)


def _argmax(scores: dict[str, float]) -> str:
    """The highest score; on a tie, the earlier candidate."""
    names = list(scores)
    return max(names, key=lambda name: (scores[name], -names.index(name)))
