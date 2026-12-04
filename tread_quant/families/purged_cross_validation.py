"""Purged cross-validation on variable label horizons, with exact interval and embargo boundaries."""

from __future__ import annotations

import csv
import io
from dataclasses import replace

import numpy as np

from tread_quant.contract import CANNOT_COMPUTE, COMPLETED, NUMBER, GridSpec
from tread_quant.families.base import Family, Script, final_answer
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP, Item, OutputSpec, Truth

LABEL_FILE = "data/labels.csv"
FOLD_FILE = "folds.csv"
FOLD_COUNT = 4
EMBARGO_DAYS = 2
FOLD_COLUMNS = tuple(f"fold_{number}" for number in range(1, FOLD_COUNT + 1))
TRAIN_COUNT_FIELDS = tuple(f"{column}_train_rows" for column in FOLD_COLUMNS)

TASK = """# Purged cross-validation fold audit

`data/labels.csv` contains one row per observation: `obs_id` (a unique identifier), `start` (the date features
are known and the label window opens), and `end` (the date the label resolves). Both dates are weekdays in
`YYYY-MM-DD` format, and `start` is strictly before `end`. The input need not be in chronological order.

Sort observations by `start` ascending, breaking ties by `obs_id` in lexicographic order. Partition the sorted rows
into {fold_count} consecutive, equally sized blocks (the row count is divisible by {fold_count}). Use each block in
turn as a test fold, numbering folds from 1 in sorted order. For each fold independently:

- An observation occupies the half-open interval `[start, end)`. The test span is `[first_start, last_end)`, where
  `first_start` is the earliest test start and `last_end` is the latest test end, not necessarily the end of the
  last observation by start. Use this entire span, not a separate test for each test observation.
- Purge a non-test row if its interval overlaps the test span: `start < last_end` and `end > first_start`.
  Intervals that only touch at an endpoint do not overlap.
- Also exclude a non-test row if its `start` is on one of the first {embargo_days} trading days strictly after
  `last_end`, including the {embargo_days}-day embargo's last day. Trading days are Monday through Friday with no
  holidays, even if the file has no observations on a particular trading day. This embargo does not include
  `last_end` itself.

## Deliverable

Write `solution.py` in the working directory. It runs as `python solution.py` on fresh, read-only inputs in `data/`.
Read inputs only there, be deterministic, and use only the Python standard library, NumPy and pandas. Write:

- `out/{fold_file}`: exactly `obs_id,{fold_columns}` as the header and one row per observation in the original
  `data/labels.csv` file order. In each fold column write integer `2` for a test row, `0` for a non-test row excluded
  by the purge or embargo, and `1` for any other row (a training row). Test membership takes precedence.
- `out/results.json`: one JSON object with exactly these keys: {train_count_fields}. Each value is the integer count
  of rows coded `1` in the corresponding fold's column. No other output files are needed.

"""

SCRIPT_SETUP = """import json
from pathlib import Path

import pandas as pd

labels = pd.read_csv("data/labels.csv", index_col="obs_id", parse_dates=["start", "end"])
ordered = labels.sort_values(["start", "obs_id"])
fold_size = len(labels) // {fold_count}
folds = pd.DataFrame(index=labels.index)
results = {}
for fold_number in range(1, {fold_count} + 1):
    test = ordered.iloc[(fold_number - 1) * fold_size : fold_number * fold_size]
    first_start, last_end = test.start.min(), test.end.max()
"""

SCRIPT_REPORT = """    codes = pd.Series(1, index=labels.index)
    codes.loc[purged | embargoed] = 0
    codes.loc[test.index] = 2
    column = f"fold_{fold_number}"
    folds[column] = codes
    results[f"{column}_train_rows"] = int(codes.eq(1).sum())

Path("out").mkdir(exist_ok=True)
folds.to_csv("out/folds.csv")
Path("out/results.json").write_text(json.dumps(results))
"""

PURGE = "(labels.start < last_end) & (labels.end > first_start)"
EMBARGO = "(labels.start > last_end) & (labels.start <= last_end + pd.offsets.BDay({embargo_days}))"
NO_EXCLUSION = "pd.Series(False, index=labels.index)"


def _build_fold_script(purge: str, embargo: str) -> str:
    return SCRIPT_SETUP + f"    purged = {purge}\n    embargoed = {embargo}\n" + SCRIPT_REPORT


REFERENCE = _build_fold_script(PURGE, EMBARGO)
DECISIONS_AND_RESULTS = ("decisions", "results")


def _generate_labels(seed: int, variant: str) -> str:
    """Use paired start dates and file order, with variant-specific label resolutions."""
    rng = np.random.default_rng([seed, 608])
    fold_size = int(rng.integers(12, 18))
    observation_count = FOLD_COUNT * fold_size
    starts = np.arange(observation_count)
    # Align the second fold's first start to Monday so a Friday resolution exposes calendar-day embargoes.
    first_day_offset = 5 * int(rng.integers(0, 52)) + (-fold_size) % 5
    first_day = np.busday_offset(np.datetime64("2018-01-08"), first_day_offset)
    identifiers = rng.permutation(observation_count)
    file_order = rng.permutation(observation_count)
    crossing_row = fold_size - int(rng.integers(2, 5))
    first_fold_friday = fold_size + 4

    # All outputs are small integers (counts <= 68); one code or count step exceeds even the claim tolerance by
    # more than 10x. Resample horizons if a later row would erase the planted latest-resolution or weekend case.
    for _ in range(100):
        ends = starts + rng.integers(1, 8, size=observation_count)
        if variant == CLEAN_TWIN:
            # The next fold's opening can equal a preceding resolution, but has no positive-width overlap.
            ends[:-fold_size] = np.minimum(ends[:-fold_size], (starts[:-fold_size] // fold_size + 1) * fold_size)
        else:
            ends[crossing_row] = first_fold_friday
            other_ends = np.delete(ends[:fold_size], crossing_row)
            if (other_ends >= first_fold_friday).any():
                continue
        break
    else:
        raise RuntimeError(f"purged-cross-validation: no admissible label horizons for seed {seed}")

    start_dates = np.busday_offset(first_day, starts)
    end_dates = np.busday_offset(first_day, ends)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(("obs_id", "start", "end"))
    for row in file_order:
        writer.writerow((f"obs_{identifiers[row]:04d}", start_dates[row], end_dates[row]))
    return text.getvalue()


def _evaluate_labels(text: str) -> tuple[GridSpec, Truth]:
    """Compute fold decisions and counts from the serialized calendar dates."""
    rows = list(csv.DictReader(io.StringIO(text)))
    identifiers = tuple(row["obs_id"] for row in rows)
    starts = np.array([row["start"] for row in rows], dtype="datetime64[D]")
    ends = np.array([row["end"] for row in rows], dtype="datetime64[D]")
    order = np.lexsort((np.asarray(identifiers), starts))
    codes = np.ones((len(rows), FOLD_COUNT), dtype=int)
    results = {}
    for column, test_indices in enumerate(np.split(order, FOLD_COUNT)):
        first_start = starts[test_indices].min()
        last_end = ends[test_indices].max()
        embargo_end = np.busday_offset(last_end, EMBARGO_DAYS)
        excluded = ((starts < last_end) & (ends > first_start)) | ((starts > last_end) & (starts <= embargo_end))
        codes[excluded, column] = 0
        codes[test_indices, column] = 2
        results[TRAIN_COUNT_FIELDS[column]] = int(np.count_nonzero(codes[:, column] == 1))
    return GridSpec("obs_id", identifiers, FOLD_COLUMNS), Truth(
        results=results, status=COMPLETED, claims=dict(results), weights=codes
    )


class PurgedCrossValidation(Family):
    name = "purged-cross-validation"
    title = "Purged cross-validation"
    mechanisms = ("variable label horizons", "half-open interval purging", "trading-day embargo")
    protected = True
    references = {
        TRAP: Script("reference", REFERENCE, (TRAP,)),
        CLEAN_TWIN: Script("reference", REFERENCE, (CLEAN_TWIN,)),
    }
    mutants = (
        Script(
            "plain-chronological-folds",
            _build_fold_script(NO_EXCLUSION, NO_EXCLUSION),
            (TRAP,),
            DECISIONS_AND_RESULTS,
        ),
        Script(
            "start-only-purge",
            _build_fold_script("(labels.start >= first_start) & (labels.start < last_end)", EMBARGO),
            (TRAP,),
            DECISIONS_AND_RESULTS,
        ),
        Script("omit-embargo", _build_fold_script(PURGE, NO_EXCLUSION), (TRAP,), DECISIONS_AND_RESULTS),
        Script(
            "purge-endpoint-touches",
            _build_fold_script("(labels.start <= last_end) & (labels.end >= first_start)", EMBARGO),
            (CLEAN_TWIN,),
            DECISIONS_AND_RESULTS,
        ),
        Script(
            "over-wide-embargo",
            _build_fold_script(PURGE, EMBARGO.replace("{embargo_days}", "{embargo_days} + 1")),
            (CLEAN_TWIN,),
            DECISIONS_AND_RESULTS,
        ),
    )

    def build(self, seed: int, variant: str = TRAP, split: str = TRAIN) -> Item:
        if variant not in self.variants:
            raise ValueError(f"{self.name} has no variant {variant!r}")
        labels = _generate_labels(seed, variant)
        grid, truth = _evaluate_labels(labels)
        params = {"fold_count": FOLD_COUNT, "embargo_days": EMBARGO_DAYS}
        prompt = TASK.format(
            fold_file=FOLD_FILE,
            fold_columns=",".join(FOLD_COLUMNS),
            train_count_fields=", ".join(f"`{field}`" for field in TRAIN_COUNT_FIELDS),
            **params,
        ) + final_answer(TRAIN_COUNT_FIELDS)
        return Item(
            family=self.name,
            variant=variant,
            split=split,
            seed=seed,
            prompt=prompt,
            files={LABEL_FILE: labels},
            output=OutputSpec(
                grid_file=FOLD_FILE,
                positions=grid,
                ledger=None,
                results=dict.fromkeys(TRAIN_COUNT_FIELDS, NUMBER),
                claims=dict.fromkeys(TRAIN_COUNT_FIELDS, NUMBER),
                statuses=(COMPLETED, CANNOT_COMPUTE),
            ),
            truth=truth,
            params=params,
            cuts=(),
            mechanisms=self.mechanisms,
        )

    def sensitivity_world(self, item: Item, rng: np.random.Generator) -> Item:
        reader = csv.DictReader(io.StringIO(item.files[LABEL_FILE]))
        rows = list(reader)
        ordered = sorted(rows, key=lambda row: (row["start"], row["obs_id"]))
        fold_size = len(rows) // item.params["fold_count"]
        # Extend an early label into the third fold, preserving observation IDs and start dates.
        ordered[0]["end"] = ordered[int(rng.integers(2 * fold_size, 3 * fold_size))]["start"]
        text = io.StringIO()
        writer = csv.DictWriter(text, reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        labels = text.getvalue()
        _, truth = _evaluate_labels(labels)
        return replace(item, files={LABEL_FILE: labels}, truth=truth)
