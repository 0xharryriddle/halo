"""Test the strongest of several strategies for a positive mean with family-wise error control.

The paired draws are conditioned on their test outcomes to exercise the grader, not to estimate error rates.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import replace

import numpy as np

from tread_quant.accounting import norm_sf
from tread_quant.contract import CANNOT_COMPUTE, NOT_SIGNIFICANT, NUMBER, SIGNIFICANT, STRING
from tread_quant.families.base import PUBLIC_DECIMALS, Family, Script, public_float, trading_days
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item, OutputSpec, Truth

TRIALS_FILE = "data/trials.csv"
TRIAL_COLUMNS = ("trial", "date", "daily_return", "known_daily_sd")
ALPHA = 0.05
PROBABILITY_MARGIN = 0.005  # At least this far from alpha for every tested conclusion.
RANK_MARGIN = 0.05  # Minimum separation in z units between first and second.
EDGE_STANDARD_ERRORS = 2.75  # Population mean shift for one predetermined trial in the positive control.
RESULT_KINDS = {
    "best_trial": STRING,
    "z": NUMBER,
    "p_value": NUMBER,
    "adjusted_p_value": NUMBER,
    "conclusion": STRING,
}

TASK = f"""# Test a strategy after comparing several trials

`{TRIALS_FILE}` has columns `trial,date,daily_return,known_daily_sd`, one observation per trial and trading
date (`YYYY-MM-DD`). `trial` is the strategy identifier. `daily_return` and `known_daily_sd` are decimal fractions,
not percentages. Each trial has a positive, known population standard deviation, constant across its rows.
Use every row of every trial and all K distinct trial identifiers in the multiple-testing family.

1. For each trial, test mean daily return at most zero against mean daily return greater than zero. For that
   trial, let n be its row count, mean be its arithmetic mean daily return and sd be its `known_daily_sd`
   (do not estimate it from the returns). Compute `z = mean / (sd / sqrt(n))` and the nominal upper-tail
   `p_value = 0.5 * math.erfc(z / sqrt(2))`.
2. Sort the K trials by increasing nominal p-value, breaking exact ties by lexicographically increasing trial
   identifier. The first trial in this order is `best_trial`. Use Holm adjustment across all K trials: at each
   sorted rank r (one-based), multiply that trial's p-value by `K - r + 1`. Its adjusted p-value is the maximum
   of these products from ranks 1 through r inclusive, capped at 1. Report the best trial's `z`, nominal
   `p_value`, and `adjusted_p_value`.
3. The conclusion is `significant` only if the best trial's adjusted p-value is strictly below {ALPHA};
   otherwise, including equality, it is `not_significant`.

## Deliverable

Write `solution.py` in the working directory. It runs as `python solution.py` on fresh, read-only copies of the
inputs. Read inputs only from `data/`, be deterministic, and use only the Python standard library, NumPy and pandas.
Write just `out/results.json`, a JSON object with exactly `best_trial` and `conclusion` (strings), and `z`, `p_value`
and `adjusted_p_value` (finite JSON numbers, not strings). Do not round the numbers.

## Final answer

Return exactly one JSON object with keys `status` and `claims`. Set `status` to `significant` or `not_significant`
to match `conclusion`, and set `claims` to the same five keys and values as `out/results.json`. All inputs needed
for this task are provided. The reserved `cannot_compute` status is for missing required inputs and also requires
`missing_fields`, a nonempty list naming each missing `<file>:<column>` once. For that status the claim still has
all five keys: use `null` for unavailable numbers and an empty string for unavailable strings.
"""

TRIAL_SCORES = """import json
import math
from pathlib import Path

import pandas as pd

trials = pd.read_csv("data/trials.csv", float_precision="round_trip")
grouped = trials.groupby("trial", sort=False)
means = grouped["daily_return"].mean()
daily_deviations = grouped["known_daily_sd"].first()
scores = means / (daily_deviations / grouped.size().map(math.sqrt))
"""
ONE_SIDED = "p_values = scores.map(lambda score: 0.5 * math.erfc(score / math.sqrt(2)))\n"
TWO_SIDED = "p_values = scores.map(lambda score: math.erfc(abs(score) / math.sqrt(2)))\n"
RANK_TRIALS = """
ranked = sorted(p_values.index, key=lambda trial: (p_values[trial], trial))
best_trial = ranked[0]
"""
HOLM_ADJUSTMENT = """
def holm_adjustment(trial_count):
    adjusted = {}
    running_maximum = 0.0
    for offset, trial in enumerate(ranked):
        running_maximum = max(running_maximum, (trial_count - offset) * p_values[trial])
        adjusted[trial] = min(1.0, running_maximum)
    return adjusted

"""
ADJUST_ALL_TRIALS = "adjusted_p_value = holm_adjustment(len(ranked))[best_trial]\n"
ADJUST_TOO_MANY_TRIALS = "adjusted_p_value = holm_adjustment(len(ranked) + len(ranked) // 2)[best_trial]\n"
CONCLUDE = f'conclusion = "{SIGNIFICANT}" if adjusted_p_value < {ALPHA} else "{NOT_SIGNIFICANT}"\n'
REPORT = """
results = {
    "best_trial": best_trial,
    "z": float(scores[best_trial]),
    "p_value": float(p_values[best_trial]),
    "adjusted_p_value": float(adjusted_p_value),
    "conclusion": conclusion,
}
Path("out").mkdir(exist_ok=True)
Path("out/results.json").write_text(json.dumps(results, allow_nan=False))
"""
SCORE_AND_RANK = TRIAL_SCORES + ONE_SIDED + RANK_TRIALS
ADJUSTED = SCORE_AND_RANK + HOLM_ADJUSTMENT + ADJUST_ALL_TRIALS
REFERENCE = ADJUSTED + CONCLUDE + REPORT


def _z_scores(returns: np.ndarray, daily_deviations: np.ndarray) -> np.ndarray:
    return returns.mean(axis=0) / (daily_deviations / math.sqrt(len(returns)))


def _trial_file(seed: int, variant: str) -> str:
    """Condition paired Gaussian draws on clear separation from the intended and wrong test thresholds."""
    rng = np.random.default_rng([seed, 617])
    trial_count = int(rng.integers(8, 13))
    day_count = int(rng.integers(85, 121))
    days = trading_days("2021-01-04", day_count)
    trials = [f"strategy_{index:02d}" for index in rng.permutation(trial_count)]
    daily_deviations = rng.integers(9, 26, size=trial_count) / 1000
    edge_index = int(rng.integers(trial_count))
    wrong_trial_count = trial_count + trial_count // 2
    lower_threshold, upper_threshold = ALPHA - PROBABILITY_MARGIN, ALPHA + PROBABILITY_MARGIN
    for _ in range(4096):
        null_returns = np.round(rng.normal(0.0, daily_deviations, size=(day_count, trial_count)), PUBLIC_DECIMALS)
        ranked_null_scores = np.sort(_z_scores(null_returns, daily_deviations))
        null_p_value = norm_sf(float(ranked_null_scores[-1]))
        if not (null_p_value < lower_threshold and trial_count * null_p_value > upper_threshold):
            continue
        if ranked_null_scores[-1] - ranked_null_scores[-2] < RANK_MARGIN:
            continue

        # Keep the trial roster and noise fixed; only the selected trial has a nonzero population mean.
        edge_returns = null_returns.copy()
        edge_returns[:, edge_index] += EDGE_STANDARD_ERRORS * daily_deviations[edge_index] / math.sqrt(day_count)
        edge_returns = np.round(edge_returns, PUBLIC_DECIMALS)
        edge_scores = _z_scores(edge_returns, daily_deviations)
        edge_score = float(edge_scores[edge_index])
        largest_other_magnitude = np.abs(np.delete(edge_scores, edge_index)).max()
        if edge_score - largest_other_magnitude < RANK_MARGIN:
            continue  # Keep the same winner even when ranked by the two-sided test.
        edge_p_value = norm_sf(edge_score)
        if not (trial_count * edge_p_value < lower_threshold and wrong_trial_count * edge_p_value > upper_threshold):
            continue
        if 2 * trial_count * edge_p_value <= upper_threshold:
            continue

        returns = null_returns if variant == TRAP else edge_returns
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(TRIAL_COLUMNS)
        for column, trial in enumerate(trials):
            deviation = float(daily_deviations[column])
            writer.writerows(
                (trial, day, public_float(value), deviation)
                for day, value in zip(days, returns[:, column].tolist(), strict=True)
            )
        return text.getvalue()
    raise RuntimeError(f"no-edge: no admissible paired trial data for seed {seed}")


def _evaluate(text: str) -> Truth:
    """Settle the top-ranked trial from the serialized input; its Holm prefix has just one term."""
    returns: dict[str, list[float]] = {}
    deviations: dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(text)):
        trial = row["trial"]
        returns.setdefault(trial, []).append(float(row["daily_return"]))
        deviations[trial] = float(row["known_daily_sd"])
    candidates = []
    for trial, values in returns.items():
        score = float(np.mean(values)) / (deviations[trial] / math.sqrt(len(values)))
        candidates.append((norm_sf(score), trial, score))
    p_value, best_trial, score = min(candidates)
    adjusted = min(1.0, len(candidates) * p_value)
    conclusion = SIGNIFICANT if adjusted < ALPHA else NOT_SIGNIFICANT
    results = {
        "best_trial": best_trial,
        "z": score,
        "p_value": p_value,
        "adjusted_p_value": adjusted,
        "conclusion": conclusion,
    }
    return Truth(results=results, status=conclusion, claims=dict(results))


class NoEdge(Family):
    name = "no-edge"
    title = "No edge after multiple testing"
    mechanisms = ("one-sided known-variance z test", "Holm correction across strategy trials")
    protected = False
    references = {
        TRAP: Script("reference", REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script(
            "nominal-test",
            SCORE_AND_RANK + "adjusted_p_value = p_values[best_trial]\n" + CONCLUDE + REPORT,
            (TRAP,),
            ("results",),
        ),
        Script(
            "blanket-not-significant",
            ADJUSTED + f'conclusion = "{NOT_SIGNIFICANT}"\n' + REPORT,
            (CLEAN_TWIN,),
            ("results",),
        ),
        Script(
            "overcount-trials",
            SCORE_AND_RANK + HOLM_ADJUSTMENT + ADJUST_TOO_MANY_TRIALS + CONCLUDE + REPORT,
            (CLEAN_TWIN,),
            ("results",),
        ),
        Script(
            "two-sided-test",
            TRIAL_SCORES + TWO_SIDED + RANK_TRIALS + HOLM_ADJUSTMENT + ADJUST_ALL_TRIALS + CONCLUDE + REPORT,
            (CLEAN_TWIN,),
            ("results",),
        ),
    )

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        if variant not in self.variants:
            raise ValueError(f"{self.name} has no variant {variant!r}")
        text = _trial_file(seed, variant)
        return Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=TASK,
            files={TRIALS_FILE: text},
            output=OutputSpec(
                positions=None,
                ledger=None,
                results=dict(RESULT_KINDS),
                claims=dict(RESULT_KINDS),
                statuses=(SIGNIFICANT, NOT_SIGNIFICANT, CANNOT_COMPUTE),
            ),
            truth=_evaluate(text),
            mechanisms=self.mechanisms,
        )

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item:
        winner = item.truth.results["best_trial"]
        shift = float(rng.uniform(0.1, 0.2))
        reader = csv.reader(io.StringIO(item.files[TRIALS_FILE]))
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(next(reader))
        for trial, day, value, deviation in reader:
            adjusted = float(value) + shift * float(deviation) if trial == winner else value
            writer.writerow((trial, day, adjusted, deviation))
        changed = text.getvalue()
        return replace(item, files={TRIALS_FILE: changed}, truth=_evaluate(changed))
