"""Verify admission and the statistical decisions from the published trial data."""

import csv
import io
import json
import math
import re
from itertools import accumulate
from statistics import NormalDist, mean

import pytest

from tread_quant.contract import CANNOT_COMPUTE, NOT_SIGNIFICANT, SIGNIFICANT
from tread_quant.families.no_edge import NoEdge
from tread_quant.items import CLEAN_TWIN, RESULTS, TRAIN, TRAP, Item
from tread_quant.runner import LocalExecutor
from tread_quant.selfcheck import admit

TRIALS_FILE = "data/trials.csv"
SEEDS = (0, 4, 9)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_edge_admits_both_variants_with_the_same_variant_neutral_prompt(seed: int) -> None:
    family = NoEdge()
    assert not family.protected
    null_item = family.build(seed, TRAP)
    edge_item = family.build(seed, CLEAN_TWIN)
    assert null_item.prompt == edge_item.prompt
    assert null_item.pair_id == edge_item.pair_id
    assert null_item.files[TRIALS_FILE] != edge_item.files[TRIALS_FILE]
    for item in (null_item, edge_item):
        assert item.split == TRAIN
        assert item.output.collect() == (RESULTS,)
        assert item.output.statuses == (SIGNIFICANT, NOT_SIGNIFICANT, CANNOT_COMPUTE)
        assert not item.cuts
        assert not re.search(r"\b(?:trap|twin|clean|mutant|leak(?:age)?)\b", item.prompt, re.IGNORECASE)
        report = admit(family, item, LocalExecutor())
        assert report.ok, [(check.name, check.detail) for check in report.checks if not check.ok]
        assert any(check.kind == "mutant" for check in report.checks)


def trial_scores(item: Item) -> dict[str, float]:
    """Read the published returns and known daily standard deviations without using family helpers."""
    observations: dict[str, list[float]] = {}
    known_deviations: dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(item.files[TRIALS_FILE])):
        trial = row["trial"]
        deviation = float(row["known_daily_sd"])
        assert known_deviations.setdefault(trial, deviation) == deviation > 0
        observations.setdefault(trial, []).append(float(row["daily_return"]))
    return {
        trial: mean(returns) * math.sqrt(len(returns)) / known_deviations[trial]
        for trial, returns in observations.items()
    }


def holm_adjustment(nominal: dict[str, float]) -> dict[str, float]:
    """Compute all step-down adjusted probabilities as a prefix maximum of scaled probabilities."""
    ranked = sorted(nominal, key=lambda trial: (nominal[trial], trial))
    scaled = [nominal[trial] * remaining for trial, remaining in zip(ranked, range(len(ranked), 0, -1), strict=True)]
    return {trial: min(1.0, value) for trial, value in zip(ranked, accumulate(scaled, max), strict=True)}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("variant", "expected_status"), [(TRAP, NOT_SIGNIFICANT), (CLEAN_TWIN, SIGNIFICANT)])
def test_published_returns_support_holm_truth_and_opposite_wrong_conclusions(
    seed: int, variant: str, expected_status: str
) -> None:
    item = NoEdge().build(seed, variant)
    scores = trial_scores(item)
    standard_normal = NormalDist()
    nominal = {trial: standard_normal.cdf(-score) for trial, score in scores.items()}
    best_trial = min(nominal, key=lambda trial: (nominal[trial], trial))
    adjusted = holm_adjustment(nominal)[best_trial]
    alpha, buffer = 0.05, 0.005
    conclusion = SIGNIFICANT if adjusted < alpha else NOT_SIGNIFICANT
    assert conclusion == expected_status == item.truth.status
    assert item.truth.results["best_trial"] == best_trial
    assert item.truth.results["conclusion"] == conclusion
    for key, expected in (("z", scores[best_trial]), ("p_value", nominal[best_trial]), ("adjusted_p_value", adjusted)):
        assert item.truth.results[key] == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert item.truth.claims == item.truth.results
    assert nominal[best_trial] < alpha - buffer
    if variant == TRAP:
        assert adjusted > alpha + buffer
    else:
        assert adjusted < alpha - buffer
        overcounted_trials = len(scores) + len(scores) // 2
        wrong_count_adjusted = min(1.0, overcounted_trials * nominal[best_trial])
        two_sided = {trial: 2.0 * standard_normal.cdf(-abs(score)) for trial, score in scores.items()}
        two_sided_best = min(two_sided, key=lambda trial: (two_sided[trial], trial))
        assert two_sided_best == best_trial
        assert wrong_count_adjusted > alpha + buffer
        assert holm_adjustment(two_sided)[two_sided_best] > alpha + buffer


def test_reference_breaks_exact_probability_ties_by_trial_name_not_csv_order() -> None:
    family = NoEdge()
    item = family.build(0, TRAP)
    files = {
        TRIALS_FILE: "trial,date,daily_return,known_daily_sd\n"
        "strategy_z,2022-01-03,0.015625,0.015625\n"
        "strategy_z,2022-01-04,0.03125,0.015625\n"
        "strategy_a,2022-01-03,0.015625,0.015625\n"
        "strategy_a,2022-01-04,0.03125,0.015625\n"
    }
    run = LocalExecutor().run(family.reference(TRAP).render(item), files, collect=(RESULTS,))
    assert run.ok, run.failure()
    assert json.loads(run.outputs[RESULTS])["best_trial"] == "strategy_a"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
