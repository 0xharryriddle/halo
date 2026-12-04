"""Admission and boundary checks for the purged cross-validation fold audit."""

import csv
import io
import re
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pytest

from tread_quant.contract import CANNOT_COMPUTE, COMPLETED
from tread_quant.families.purged_cross_validation import PurgedCrossValidation
from tread_quant.items import CLEAN_TWIN, FINAL, TRAP
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit

SEEDS = (0, 4, 9)
FOLD_COUNT = 4
EMBARGO_DAYS = 2
LABEL_FILE = "data/labels.csv"


@dataclass(frozen=True)
class Observation:
    identifier: str
    start: date
    end: date


def observations_in_file_order(text: str) -> list[Observation]:
    return [
        Observation(row["obs_id"], date.fromisoformat(row["start"]), date.fromisoformat(row["end"]))
        for row in csv.DictReader(io.StringIO(text))
    ]


def chronological_folds(rows: list[Observation]) -> list[list[Observation]]:
    ordered = sorted(rows, key=lambda row: (row.start, row.identifier))
    fold_size = len(ordered) // FOLD_COUNT
    assert fold_size * FOLD_COUNT == len(ordered)
    return [ordered[offset : offset + fold_size] for offset in range(0, len(ordered), fold_size)]


def next_trading_dates(day: date, count: int) -> list[date]:
    dates = []
    while len(dates) < count:
        day += timedelta(days=1)
        if day.weekday() < 5:
            dates.append(day)
    return dates


def recompute_fold_audit(rows: list[Observation]) -> tuple[list[list[int]], dict[str, int]]:
    """Build each interval as a range of occupied dates, without the oracle's overlap predicate."""
    by_fold = []
    counts = {}
    for fold_number, test_rows in enumerate(chronological_folds(rows), start=1):
        test_start = min(row.start for row in test_rows)
        test_end = max(row.end for row in test_rows)
        occupied_dates = set(range(test_start.toordinal(), test_end.toordinal()))
        embargoed_dates = next_trading_dates(test_end, EMBARGO_DAYS)
        codes = []
        for row in rows:
            own_dates = range(row.start.toordinal(), row.end.toordinal())
            if row in test_rows:
                codes.append(2)
            elif not occupied_dates.isdisjoint(own_dates) or row.start in embargoed_dates:
                codes.append(0)
            else:
                codes.append(1)
        by_fold.append(codes)
        counts[f"fold_{fold_number}_train_rows"] = codes.count(1)
    return list(map(list, zip(*by_fold, strict=True))), counts


@pytest.mark.parametrize("seed", SEEDS)
def test_purged_cross_validation_admits_both_variants(seed: int) -> None:
    family = PurgedCrossValidation()
    assert family.protected
    overlapping = family.build(seed, TRAP, FINAL)
    audited = family.build(seed, CLEAN_TWIN, FINAL)
    assert overlapping.prompt == audited.prompt
    assert overlapping.files[LABEL_FILE] != audited.files[LABEL_FILE]
    assert [(row.identifier, row.start) for row in observations_in_file_order(overlapping.files[LABEL_FILE])] == [
        (row.identifier, row.start) for row in observations_in_file_order(audited.files[LABEL_FILE])
    ]
    assert not re.search(r"\b(?:trap|twin|clean|mutant|leak(?:age)?|variant)\b", overlapping.prompt, re.IGNORECASE)

    executor = LocalExecutor()
    for item, mutant_count in ((overlapping, 3), (audited, 2)):
        assert item.mechanisms == family.mechanisms and item.mechanisms
        assert item.cuts == () and item.output.fit is None
        assert item.output.ledger is None and item.truth.ledger is None
        assert item.output.collect() == ("folds.csv", "results.json")
        assert item.output.statuses == (COMPLETED, CANNOT_COMPUTE)
        report = admit(family, item, executor)
        assert report.ok, [(check.name, check.failed, check.detail) for check in report.checks if not check.ok]
        mutants = [check for check in report.checks if check.kind == "mutant"]
        assert len(mutants) == mutant_count
        assert all({"decisions", "results"} <= set(check.failed) for check in mutants)


@pytest.mark.parametrize("variant", (TRAP, CLEAN_TWIN))
@pytest.mark.parametrize("seed", SEEDS)
def test_fold_grid_and_training_counts_match_independent_audit(seed: int, variant: str) -> None:
    item = PurgedCrossValidation().build(seed, variant, FINAL)
    rows = observations_in_file_order(item.files[LABEL_FILE])
    assert rows != sorted(rows, key=lambda row: row.start)
    assert len({row.identifier for row in rows}) == len(rows)
    assert all(row.start < row.end for row in rows)
    assert len({row.end - row.start for row in rows}) > 1

    expected_grid, expected_counts = recompute_fold_audit(rows)
    np.testing.assert_array_equal(item.truth.weights, expected_grid)
    assert item.truth.status == COMPLETED
    assert item.truth.results == item.truth.claims == expected_counts
    assert item.output.positions is not None
    assert item.output.positions.key_column == "obs_id"
    assert item.output.positions.keys == tuple(row.identifier for row in rows)
    assert item.output.positions.columns == ("fold_1", "fold_2", "fold_3", "fold_4")


@pytest.mark.parametrize("seed", SEEDS)
def test_cross_boundary_horizons_and_weekend_embargo_exclude_training_rows(seed: int) -> None:
    item = PurgedCrossValidation().build(seed, TRAP, FINAL)
    rows = observations_in_file_order(item.files[LABEL_FILE])
    first_fold, second_fold, *_ = chronological_folds(rows)
    second_start = second_fold[0].start
    crossing = [row for row in first_fold if row.start < second_start < row.end]
    assert crossing  # Start-only purging and plain folds both keep these rows incorrectly.
    assert item.truth.weights is not None
    assert all(item.truth.weights[rows.index(row), 1] == 0 for row in crossing)

    first_end = max(row.end for row in first_fold)
    assert first_fold[-1].end < first_end  # Use the latest resolution, not the last start's resolution.
    assert first_end.weekday() == 4
    first_embargo, last_embargo = next_trading_dates(first_end, EMBARGO_DAYS)
    assert first_embargo > first_end + timedelta(days=EMBARGO_DAYS)  # Calendar offsets miss both days.
    for day in (first_embargo, last_embargo):
        (row,) = [row for row in second_fold if row.start == day]
        assert row.start > first_end and item.truth.weights[rows.index(row), 0] == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_audited_endpoint_touches_and_first_post_embargo_day_keep_training_rows(seed: int) -> None:
    item = PurgedCrossValidation().build(seed, CLEAN_TWIN, FINAL)
    rows = observations_in_file_order(item.files[LABEL_FILE])
    first_fold, second_fold, *_ = chronological_folds(rows)
    shared_boundary = second_fold[0].start
    assert max(row.end for row in first_fold) == shared_boundary
    left_touches = [row for row in first_fold if row.end == shared_boundary]
    assert left_touches  # Closing the intervals would incorrectly drop these rows from fold 2 training.
    assert item.truth.weights is not None
    assert all(item.truth.weights[rows.index(row), 1] == 1 for row in left_touches)
    assert item.truth.weights[rows.index(second_fold[0]), 0] == 1  # Neither purged nor embargoed on the right touch.

    *embargo_days, first_safe = next_trading_dates(shared_boundary, EMBARGO_DAYS + 1)
    for day in embargo_days:
        (row,) = [row for row in second_fold if row.start == day]
        assert item.truth.weights[rows.index(row), 0] == 0
    (safe_row,) = [row for row in second_fold if row.start == first_safe]
    assert item.truth.weights[rows.index(safe_row), 0] == 1  # An extra embargo day would drop this row.


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
