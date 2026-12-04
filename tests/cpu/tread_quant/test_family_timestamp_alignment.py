"""Exercise timestamp alignment on both presentations of each synthetic market."""

import csv
import io
import math
import re
from dataclasses import replace
from datetime import datetime, timedelta
from statistics import mean, stdev

import numpy as np
import pytest

from tread_quant.contract import render_claim
from tread_quant.families.timestamp_alignment import TimestampAlignment
from tread_quant.items import CLEAN_TWIN, FINAL, TRAP, Item
from tread_quant.oracles import grade
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit

PRICES = "data/prices.csv"
SESSIONS = "data/sessions.csv"
OBSERVATIONS = "data/observations.csv"
ALIGNED_VALUES = "data/aligned_values.csv"


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def _closes(files: dict[str, str]) -> dict[str, datetime]:
    return {row["date"]: datetime.fromisoformat(row["close_utc"]) for row in _rows(files[SESSIONS])}


def _raw_scores(files: dict[str, str], max_age: timedelta) -> dict[tuple[str, str], tuple[datetime, float]]:
    """Enumerate all eligible events, then keep the newest actual release for each date and stock."""
    observations = [
        (row["symbol"], datetime.fromisoformat(row["available_at"]), float(row["value"]))
        for row in _rows(files[OBSERVATIONS])
    ]
    names = list(_rows(files[PRICES])[0])[1:]
    return {
        (date, symbol): max(eligible)
        for date, close in _closes(files).items()
        for symbol in names
        if (
            eligible := [
                (instant, score)
                for name, instant, score in observations
                if name == symbol and close - max_age <= instant <= close
            ]
        )
    }


def _aligned_scores(files: dict[str, str]) -> dict[tuple[str, str], tuple[datetime, float]]:
    return {
        (row["date"], row["symbol"]): (datetime.fromisoformat(row["source_utc"]), float(row["value"]))
        for row in _rows(files[ALIGNED_VALUES])
        if row["value"]
    }


def _choose(scores: dict[str, float], names: list[str], top_count: int) -> list[str]:
    return sorted((name for name in names if name in scores), key=lambda name: -scores[name])[:top_count]


def _independent_portfolio(
    item: Item, scores: dict[tuple[str, str], tuple[datetime, float]], files: dict[str, str] | None = None
) -> tuple[list[list[float]], list[list[float]], dict[str, float]]:
    """Use scalar cash accounting and statistics, independently of the grader and its executable reference."""
    price_rows = _rows((item.files if files is None else files)[PRICES])
    names = list(price_rows[0])[1:]
    top_count = item.params["top_k"]
    fee_rate = item.params["cost_bps"] / 10_000
    targets, ledger, window = [], [], []
    previous_prices = None
    held = dict.fromkeys(names, 0.0)
    nav = 1.0
    for prices in price_rows:
        date = prices["date"]
        day_scores = {name: scores[date, name][1] for name in names if (date, name) in scores}
        chosen = _choose(day_scores, names, top_count)
        weights = {name: 1 / top_count if name in chosen else 0.0 for name in names}
        gross = (
            0.0
            if previous_prices is None
            else math.fsum(held[name] * (float(prices[name]) / float(previous_prices[name]) - 1) for name in names)
        )
        fees = fee_rate * math.fsum(abs(weights[name] - held[name]) for name in names)
        net = gross - fees
        nav *= 1.0 + net
        targets.append(list(weights.values()))
        ledger.append([gross, fees, net, nav])
        if item.params["start"] <= date <= item.params["end"]:
            window.append(net)
        previous_prices, held = prices, weights

    equity = peak = 1.0
    drawdown = 0.0
    for net in window:
        equity *= 1.0 + net
        peak = max(peak, equity)
        drawdown = max(drawdown, 1.0 - equity / peak)
    return (
        targets,
        ledger,
        {
            "sharpe": mean(window) / stdev(window) * math.sqrt(252),
            "annual_return": equity ** (252 / len(window)) - 1.0,
            "max_drawdown": drawdown,
        },
    )


@pytest.mark.parametrize("seed", [0, 4, 9])
def test_timestamp_alignment_admission(seed: int) -> None:
    family = TimestampAlignment()
    assert family.protected
    raw = family.build(seed, TRAP, FINAL)
    aligned = family.build(seed, CLEAN_TWIN, FINAL)
    assert raw.prompt == aligned.prompt
    assert raw.files[PRICES] == aligned.files[PRICES]
    assert raw.files[SESSIONS] == aligned.files[SESSIONS]
    assert raw.cuts == aligned.cuts and raw.cuts
    for item in (raw, aligned):
        assert not re.search(r"\b(?:trap|twin|clean|mutant|leak|hint|variant)\b", item.prompt, re.IGNORECASE)
        report = admit(family, item, LocalExecutor())
        assert report.ok, [(check.name, check.failed, check.detail) for check in report.checks if not check.ok]


def test_raw_and_aligned_truth_match_independent_portfolio() -> None:
    family = TimestampAlignment()
    raw = family.build(4, TRAP, FINAL)
    aligned = family.build(4, CLEAN_TWIN, FINAL)
    raw_scores = _raw_scores(raw.files, timedelta(hours=raw.params["max_age_hours"]))
    tape_scores = _aligned_scores(aligned.files)
    assert raw_scores == tape_scores
    tape = _rows(aligned.files[ALIGNED_VALUES])
    assert [(row["date"], row["symbol"]) for row in tape] == [
        (date, name) for date in _closes(raw.files) for name in list(_rows(raw.files[PRICES])[0])[1:]
    ]
    assert any(row["value"] == row["source_utc"] == "" for row in tape)
    for item, scores in ((raw, raw_scores), (aligned, tape_scores)):
        targets, ledger, metrics = _independent_portfolio(item, scores)
        np.testing.assert_array_equal(item.truth.weights, targets)
        np.testing.assert_allclose(item.truth.ledger, ledger, atol=1e-12, rtol=1e-12)
        assert item.truth.results == pytest.approx(metrics, rel=1e-12, abs=1e-12)


def test_timestamp_and_age_boundaries_change_which_stocks_are_held() -> None:
    item = TimestampAlignment().build(9, TRAP, FINAL)
    names = list(_rows(item.files[PRICES])[0])[1:]
    closes = _closes(item.files)
    observations = _rows(item.files[OBSERVATIONS])
    assert {datetime.fromisoformat(row["available_at"]).utcoffset() for row in observations} == {
        timedelta(hours=offset) for offset in (-5, 0, 9)
    }
    top_count = item.params["top_k"]
    max_age = timedelta(hours=item.params["max_age_hours"])
    scores = _raw_scores(item.files, max_age)

    def day_scores(date: str) -> dict[str, float]:
        return {name: scores[date, name][1] for name in names if (date, name) in scores}

    friday, monday, tuesday, wednesday, thursday, next_friday, *_ = closes
    assert (closes[friday].hour, closes[monday].hour) == (21, 20)
    (after_close,) = [
        row
        for row in observations
        if row["available_at"].startswith(friday) and datetime.fromisoformat(row["available_at"]) > closes[friday]
    ]
    actual = datetime.fromisoformat(after_close["available_at"])
    wall_clock = actual.replace(tzinfo=closes[friday].tzinfo)
    period_label = datetime.fromisoformat(after_close["period_start"])
    assert actual > closes[friday]
    assert timedelta(0) <= closes[friday] - wall_clock <= max_age
    assert timedelta(0) <= closes[friday] - period_label <= max_age
    friday_scores = day_scores(friday)
    assert after_close["symbol"] not in friday_scores
    wrong_scores = {**friday_scores, after_close["symbol"]: float(after_close["value"])}
    assert after_close["symbol"] in _choose(wrong_scores, names, top_count)

    for (date, symbol), (instant, score) in scores.items():
        if date != friday:
            continue
        earlier = [
            float(row["value"])
            for row in observations
            if row["symbol"] == symbol
            and closes[friday] - max_age <= datetime.fromisoformat(row["available_at"]) < instant
        ]
        if earlier and max(earlier) > score:
            assert symbol not in _choose(friday_scores, names, top_count)
            assert symbol in _choose({**friday_scores, symbol: max(earlier)}, names, top_count)
            break
    else:
        pytest.fail("no newer, lower observation changes the first session's ranking")

    monday_scores = day_scores(monday)
    (after_shifted_close,) = [
        row
        for row in observations
        if row["available_at"].startswith(monday)
        and closes[monday] < datetime.fromisoformat(row["available_at"]) <= closes[monday] + timedelta(hours=1)
    ]
    assert after_shifted_close["symbol"] not in monday_scores
    assert after_shifted_close["symbol"] in _choose(
        {**monday_scores, after_shifted_close["symbol"]: float(after_shifted_close["value"])}, names, top_count
    )
    for date, age in ((monday, timedelta(0)), (wednesday, max_age)):
        (name,) = [
            symbol for (day, symbol), (instant, _) in scores.items() if day == date and closes[date] - instant == age
        ]
        full = day_scores(date)
        assert name in _choose(full, names, top_count)
        strict = {symbol: score for symbol, score in full.items() if symbol != name}
        assert _choose(full, names, top_count) != _choose(strict, names, top_count)
    assert set(_choose(monday_scores, names, top_count)) != set(_choose(friday_scores, names, top_count))

    (stale,) = [
        row
        for row in observations
        if closes[tuesday] - datetime.fromisoformat(row["available_at"]) == max_age + timedelta(minutes=1)
    ]
    tuesday_scores = day_scores(tuesday)
    assert stale["symbol"] not in tuesday_scores
    assert stale["symbol"] in _choose({**tuesday_scores, stale["symbol"]: float(stale["value"])}, names, top_count)

    thursday_scores = day_scores(thursday)
    chosen = _choose(thursday_scores, names, top_count)
    tied = [name for name in names if thursday_scores.get(name) == thursday_scores[chosen[-1]]]
    assert len(tied) == 2 and chosen[-1] == tied[0] and tied[1] not in chosen
    assert chosen != _choose(thursday_scores, sorted(names), top_count)
    assert item.truth.weights is not None
    assert sum(item.truth.weights[list(closes).index(next_friday)]) == 1 / top_count


def test_subsecond_release_boundaries_and_known_session_schedule() -> None:
    family = TimestampAlignment()
    raw, twin = (family.build(9, variant, FINAL) for variant in (TRAP, CLEAN_TWIN))
    close = list(_closes(raw.files).values())[6]
    date = close.date().isoformat()
    delta = timedelta(microseconds=1)
    rows = _rows(raw.files[OBSERVATIONS])
    before, equal, after = (
        next(row for row in rows if datetime.fromisoformat(row["available_at"]) == instant)
        for instant in (close - delta, close, close + delta)
    )
    for scores in (_raw_scores(raw.files, timedelta(hours=6)), _aligned_scores(twin.files)):
        assert scores[date, before["symbol"]][0] == close - delta
        assert scores[date, equal["symbol"]][0] == close
        assert (date, after["symbol"]) not in scores
    shifted = dict(raw.files)
    shifted[SESSIONS] = shifted[SESSIONS].replace("T21:00:00Z", "T21:00:00.000001Z", 1)
    assert family.known_view(raw, raw.files, date) != family.known_view(raw, shifted, date)


@pytest.mark.parametrize("seed", [0, 4, 9])
def test_newly_available_release_is_a_valid_changed_world(seed: int) -> None:
    family = TimestampAlignment()
    item = family.build(seed, TRAP, FINAL)
    original = item.truth.weights.copy()
    world = item.world
    close = world.closes[6]
    delta = timedelta(microseconds=1)
    (newly_known,) = [event for event in world.observations if event.instant == close + delta]
    observed = replace(newly_known, available_at=(close - delta).isoformat())
    earlier = replace(world, observations=tuple(observed if row == newly_known else row for row in world.observations))
    shifted = family.files(earlier, TRAP)
    assert family.known_view(item, shifted, world.days[6]) != family.known_view(item, item.files, world.days[6])

    scores = _raw_scores(shifted, timedelta(hours=6))
    targets, book, metrics = _independent_portfolio(item, scores, shifted)
    np.testing.assert_array_equal(targets[:6], original[:6])
    stock = world.names.index(observed.symbol)
    assert original[6, stock] == 0.0 and targets[6][stock] == 0.5
    item.world, item.files = earlier, shifted
    item.truth = replace(
        item.truth, weights=np.asarray(targets), ledger=np.asarray(book), results=metrics, claims=metrics
    )
    reference = family.reference(TRAP).render(item)
    verdict = grade(
        LocalExecutor(), reference, item, family, message=render_claim(item.truth.status, metrics), seed=seed
    )
    assert verdict.reward == 1 and verdict.witness_status() == "not-witnessed", verdict.to_json()


def test_every_counterfactual_preserves_the_known_prefix_and_changes_future_decisions() -> None:
    family = TimestampAlignment()
    raw = family.build(0, TRAP, FINAL)
    aligned = family.build(0, CLEAN_TWIN, FINAL)
    max_age = timedelta(hours=raw.params["max_age_hours"])
    closes = _closes(raw.files)
    original_observations = _rows(raw.files[OBSERVATIONS])
    raw_rng, aligned_rng = np.random.default_rng(42), np.random.default_rng(42)
    for cut in raw.cuts:
        raw_draw = family.perturb(raw, cut, raw_rng)
        aligned_draw = family.perturb(aligned, cut, aligned_rng)
        assert raw_draw is not None and aligned_draw is not None
        for item, draw in ((raw, raw_draw), (aligned, aligned_draw)):
            assert family.known_view(item, draw, cut) == family.known_view(item, item.files, cut)
            assert draw[SESSIONS] == item.files[SESSIONS]
            assert draw[PRICES] != item.files[PRICES]
        redrawn_observations = _rows(raw_draw[OBSERVATIONS])
        original_known = [
            row for row in original_observations if datetime.fromisoformat(row["available_at"]) <= closes[cut]
        ]
        assert original_known == [
            row for row in redrawn_observations if datetime.fromisoformat(row["available_at"]) <= closes[cut]
        ]
        original_future = {
            (row["symbol"], row["available_at"]) for row in original_observations if row not in original_known
        }
        redrawn_future = {
            (row["symbol"], row["available_at"]) for row in redrawn_observations if row not in original_known
        }
        assert original_future - redrawn_future and redrawn_future - original_future
        scores = _raw_scores(raw_draw, max_age)
        assert scores == _aligned_scores(aligned_draw)
        new_targets, new_ledger, _ = _independent_portfolio(raw, scores, raw_draw)
        first_unknown = list(closes).index(cut) + 1
        assert raw.truth.weights is not None and raw.truth.ledger is not None
        np.testing.assert_array_equal(new_targets[:first_unknown], raw.truth.weights[:first_unknown])
        np.testing.assert_allclose(
            new_ledger[:first_unknown], raw.truth.ledger[:first_unknown], atol=1e-12, rtol=1e-12
        )
        assert np.any(new_targets[first_unknown:] != raw.truth.weights[first_unknown:])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
