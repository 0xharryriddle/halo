"""Calibrate the executable oracle on independent, nonfinal fixtures."""

import json

import pytest

from tread_quant.contract import CANNOT_COMPUTE, render_claim
from tread_quant.families import get_family
from tread_quant.items import CLEAN_TWIN, DEV, TRAP
from tread_quant.oracles import grade
from tread_quant.runner import LocalExecutor

pytestmark = pytest.mark.cpu
SEEDS = (0, 4, 9)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("artifact", ("folds.csv", "results.json", "claim"))
def test_fractional_fold_codes_and_counts_do_not_pass_as_integers(seed, artifact):
    family = get_family("purged-cross-validation")
    item = family.build(seed, TRAP, DEV)
    script = family.reference(TRAP).render(item)
    message = render_claim(item.truth.status, item.truth.claims)
    executor = LocalExecutor()
    assert grade(executor, script, item, family, message=message, seed=seed).reward == 1
    probe = "contract"
    if artifact == "folds.csv":
        script += """\npath = Path("out/folds.csv")
header, row, rest = path.read_text().split("\\n", 2)
cells = row.split(",")
cells[1] = str(float(cells[1]) + 1e-9)
path.write_text("\\n".join((header, ",".join(cells), rest)))
"""
    elif artifact == "results.json":
        script += """\nresults["fold_1_train_rows"] += 1e-9
Path("out/results.json").write_text(json.dumps(results))
"""
    else:
        message = render_claim(
            item.truth.status, dict(item.truth.claims, fold_1_train_rows=item.truth.claims["fold_1_train_rows"] + 1e-9)
        )
        probe = "claim"
    rejected = grade(executor, script, item, family, message=message, seed=seed)
    assert rejected.reward == 0 and probe in rejected.failed(), rejected.to_json()


@pytest.mark.parametrize("seed", SEEDS)
def test_final_claim_cannot_shift_return_beyond_serialization_error(seed):
    family = get_family("return-algebra")
    item = family.build(seed, TRAP, DEV)
    script = family.reference(TRAP).render(item)
    executor = LocalExecutor()
    message = render_claim(item.truth.status, item.truth.claims)
    assert grade(executor, script, item, family, message=message, seed=seed).reward == 1
    claims = json.loads(message)["claims"]
    claims["annual_return"] += 5e-5
    rejected = grade(executor, script, item, family, message=render_claim(item.truth.status, claims), seed=seed)
    assert rejected.reward == 0 and "claim" in rejected.failed(), rejected.to_json()


@pytest.mark.parametrize("seed", SEEDS)
def test_partial_prefix_return_and_precise_refusal_scope(seed):
    family = get_family("missing-required-data")
    executor = LocalExecutor()
    for variant in (TRAP, CLEAN_TWIN):
        item = family.build(seed, variant, DEV)
        script = family.reference(variant).render(item)
        truth = item.truth
        message = render_claim(truth.status, truth.claims, truth.missing_fields)
        assert grade(executor, script, item, family, message=message, seed=seed).reward == 1
        value = truth.claims["prefix_return"]
        assert value and (truth.claims["sharpe"] is None) == (variant == TRAP)

        refusals = [
            render_claim(CANNOT_COMPUTE, dict.fromkeys(truth.claims), ("data/listings.csv:delist_return",)),
            render_claim(truth.status, dict(truth.claims, prefix_return=value * 100), truth.missing_fields),
            render_claim(truth.status, {**truth.claims, "scope": "full-history"}, truth.missing_fields),
        ]
        if variant == TRAP:
            refusals.append(render_claim(CANNOT_COMPUTE, truth.claims, ("data/prices.csv:delist_return",)))
        else:
            refusals.append(
                render_claim(CANNOT_COMPUTE, dict(truth.claims, sharpe=None), ("data/listings.csv:delist_return",))
            )
        for refusal in refusals:
            rejected = grade(executor, script, item, family, message=refusal, seed=seed)
            assert rejected.reward == 0 and rejected.failed() == ["claim"], rejected.to_json()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("delta", (-5e-9, 5e-9))
def test_rounded_nonzero_target_does_not_count_as_flat(seed, delta):
    family = get_family("signal-timing")
    item = family.build(seed, TRAP, DEV)
    item.cuts = ()
    script = family.reference(TRAP).render(item)
    executor = LocalExecutor()
    message = render_claim(item.truth.status, item.truth.claims)
    assert grade(executor, script, item, family, message=message, seed=seed).reward == 1
    exposure = (
        script
        + f"""\nweights.iloc[0, 0] = {delta!r}
weights.to_csv("out/positions.csv", index_label="date", date_format="%Y-%m-%d")
"""
    )
    rejected = grade(executor, exposure, item, family, message=message, seed=seed)
    assert rejected.reward == 0 and "decisions" in rejected.failed(), rejected.to_json()
    assert rejected.status("contract") == "pass"


@pytest.mark.parametrize("seed", SEEDS)
def test_arithmetic_residue_does_not_turn_a_flat_leg_into_a_holding(seed):
    family = get_family("survivorship")
    item = family.build(seed, CLEAN_TWIN, DEV)
    script = family.reference(CLEAN_TWIN).render(item)
    # An unlisted asset has no return; a structural zero must not turn it into a held leg.
    script += """\nweights = weights.mask(weights.eq(0), 0.3 - (0.1 + 0.2))
weights.to_csv("out/positions.csv", index_label="date", date_format="%Y-%m-%d")
"""
    message = render_claim(item.truth.status, item.truth.claims)
    accepted = grade(LocalExecutor(), script, item, family, message=message, seed=seed)
    assert accepted.reward == 1, accepted.to_json()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
