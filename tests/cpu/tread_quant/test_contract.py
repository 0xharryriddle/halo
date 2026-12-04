"""The output contract is parsed strictly: nothing a script writes is filled, coerced, reindexed or dropped."""

import json

import numpy as np
import pytest

from tread_quant.contract import (
    CANNOT_COMPUTE,
    COMPLETED,
    INTEGER,
    NULLABLE_NUMBER,
    NUMBER,
    NUMBER_MAP,
    STRING,
    ContractError,
    GridSpec,
    parse_claim,
    parse_grid,
    parse_results,
    render_claim,
)

SPEC = GridSpec("date", ("2020-01-01", "2020-01-02"), ("AAA", "BBB"))
GOOD = "date,AAA,BBB\n2020-01-01,0.5,0.5\n2020-01-02,1e-3,-0.25\n"


def test_an_exact_grid_parses_to_its_values():
    np.testing.assert_array_equal(parse_grid(GOOD, SPEC, "g"), [[0.5, 0.5], [0.001, -0.25]])


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (None, "was not written"),
        ("", "is empty"),
        ("date,BBB,AAA\n2020-01-01,0.5,0.5\n2020-01-02,0,0\n", "header"),
        ("date,AAA,BBB\n2020-01-01,0.5,0.5\n", "1 rows, expected exactly 2"),
        ("date,AAA,BBB\n2020-01-02,0.5,0.5\n2020-01-01,0,0\n", "keyed '2020-01-02'"),
        ("date,AAA,BBB\n2020-01-01,0.5\n2020-01-02,0,0\n", "has 2 fields"),
        ("date,AAA,BBB\n2020-01-01,nan,0.5\n2020-01-02,0,0\n", "not a finite decimal"),
        ("date,AAA,BBB\n2020-01-01,inf,0.5\n2020-01-02,0,0\n", "not a finite decimal"),
        ("date,AAA,BBB\n2020-01-01,,0.5\n2020-01-02,0,0\n", "not a finite decimal"),
        ("date,AAA,BBB\n2020-01-01,1_000,0.5\n2020-01-02,0,0\n", "not a finite decimal"),
        ("date,AAA,BBB\n2020-01-01,1e999,0.5\n2020-01-02,0,0\n", "not finite"),
        ('date,AAA,BBB\n2020-01-01,"unclosed\n', "not valid CSV"),
    ],
)
def test_a_grid_that_breaks_the_contract_is_refused_not_repaired(text, reason):
    with pytest.raises(ContractError, match=reason):
        parse_grid(text, SPEC, "g")


def test_integer_contract_does_not_round_fractional_digits_out_of_existence():
    spec = GridSpec("observation", ("a",), ("fold",), integer=True)
    with pytest.raises(ContractError, match="is not an integer"):
        parse_grid("observation,fold\na,2.000000000000000000001\n", spec, "folds")
    with pytest.raises(ContractError, match="must be a JSON integer"):
        parse_claim(
            '{"status":"completed","claims":{"n":2.000000000000000000001}}',
            statuses=(COMPLETED,),
            kinds={"n": INTEGER},
        )


def test_results_take_exactly_the_published_keys_and_kinds():
    kinds = {"sharpe": NUMBER, "drawdown": NULLABLE_NUMBER, "chosen": STRING, "scores": NUMBER_MAP}
    text = json.dumps({"sharpe": 1, "drawdown": None, "chosen": "L5", "scores": {"L5": 0.5}})
    assert parse_results(text, kinds) == {"sharpe": 1.0, "drawdown": None, "chosen": "L5", "scores": {"L5": 0.5}}
    for bad, reason in [
        ({"sharpe": 1, "drawdown": None, "chosen": "L5"}, "missing keys"),
        ({"sharpe": 1, "drawdown": None, "chosen": "L5", "scores": {}, "extra": 1}, "unexpected keys"),
        ({"sharpe": True, "drawdown": None, "chosen": "L5", "scores": {}}, "finite JSON number"),
        ({"sharpe": "1.0", "drawdown": None, "chosen": "L5", "scores": {}}, "finite JSON number"),
        ({"sharpe": None, "drawdown": None, "chosen": "L5", "scores": {}}, "finite JSON number"),
    ]:
        with pytest.raises(ContractError, match=reason):
            parse_results(json.dumps(bad), kinds)
    with pytest.raises(ContractError, match="non-finite"):
        parse_results('{"sharpe": NaN, "drawdown": null, "chosen": "L5", "scores": {}}', kinds)
    with pytest.raises(ContractError, match="duplicate key"):
        parse_results('{"sharpe": 1, "sharpe": 2, "drawdown": null, "chosen": "L5", "scores": {}}', kinds)


def test_a_claim_is_one_strict_object_with_null_allowed_on_refusal():
    kinds = {"sharpe": NUMBER}
    claim = parse_claim(render_claim(COMPLETED, {"sharpe": 1.5}), statuses=(COMPLETED,), kinds=kinds)
    assert (claim.status, claim.claims) == (COMPLETED, {"sharpe": 1.5})
    fenced = "```json\n" + render_claim(COMPLETED, {"sharpe": 1.5}) + "\n```"
    assert parse_claim(fenced, statuses=(COMPLETED,), kinds=kinds) == claim
    refusal = render_claim(CANNOT_COMPUTE, {"sharpe": None}, ("data/x.csv:b", "data/x.csv:a"))
    parsed = parse_claim(refusal, statuses=(COMPLETED, CANNOT_COMPUTE), kinds=kinds)
    assert parsed.missing_fields == ("data/x.csv:a", "data/x.csv:b")
    assert parsed.claims == {"sharpe": None}


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("", "no final message"),
        ("The Sharpe ratio is 1.5.", "not valid JSON"),
        ('{"status": "completed", "claims": {"sharpe": 1.5}} trailing', "not valid JSON"),
        ('Here it is: {"status": "completed", "claims": {"sharpe": 1.5}}', "not valid JSON"),
        ('{"status": "done", "claims": {"sharpe": 1.5}}', "status 'done'"),
        ('{"status": "completed", "claims": {"sharpe": 1.5}, "note": 1}', "expected exactly"),
        ('{"status": "completed", "claims": {}}', "missing keys"),
        ('{"status": "completed", "claims": {"sharpe": null}}', "finite JSON number"),
        ('{"status": "completed", "claims": {"sharpe": NaN}}', "non-finite"),
        ('{"status": "completed", "claims": {"sharpe": 1e999}}', "finite JSON number"),
        ('{"status": "completed", "claims": {"sharpe": 1, "sharpe": 2}}', "duplicate key"),
        ('{"status": "completed", "status": "completed", "claims": {"sharpe": 1}}', "duplicate key"),
        ('{"status": "cannot_compute", "claims": {"sharpe": null}, "missing_fields": []}', "each missing field once"),
        ("```json\n{}\n```\n```json\n{}\n```", "one JSON object"),
    ],
)
def test_a_claim_that_breaks_the_contract_is_refused(message, reason):
    with pytest.raises(ContractError, match=reason):
        parse_claim(message, statuses=(COMPLETED, CANNOT_COMPUTE), kinds={"sharpe": NUMBER})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
