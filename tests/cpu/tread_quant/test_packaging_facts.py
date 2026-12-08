import pytest

from scripts.tread.packaging_facts import interval, ladder_row, pp, render

CELL = {"pass": 23, "n": 90, "rate_pct": 25.6, "wilson95": [17.7, 35.4], "infra_invalid": 0}


def test_unknown_fact_fails_loudly_and_unfilled_placeholders_survive():
    assert render("{{fact:a}} / {{LADDER:m}} / {{PENDING:x y}}", {"a": "1"}) == "1 / {{LADDER:m}} / {{PENDING:x y}}"
    with pytest.raises(KeyError):
        render("{{fact:missing}}", {})


def test_ladder_row_is_filled_only_from_a_summary_that_has_it():
    ladder = {
        "models": {
            "nb": {
                "model": "openai/gpt-oss-120b",
                "scope_items": 90,
                "cohorts": {"eval_out_trap": CELL, "pooled_all": CELL},
            },
            "ds": {"model": "x/partial", "scope_items": 306, "cohorts": {"pooled_all": {**CELL, "n": 71}}},
        },
        "final_arms": {"raw-base": {"seed0": {"eval_out_trap": CELL}}},
    }
    row = render("{{LADDER:openai/gpt-oss-120b}}", {}, ladder)
    assert row.startswith(
        "| openai/gpt-oss-120b (hosted, seed 0) | 23/90 (25.6%, Wilson 17.7\u201335.4) | \u2014 | \u2014 |"
    )
    assert render("{{LADDER:arm:raw-base}}", {}, ladder).startswith("| raw-base (our final arm, seed 0) |")
    assert render("{{LADDER:other/model}}", {}, ladder) == "{{LADDER:other/model}}"
    assert "incomplete: 71/306 items scored" in render("{{LADDER:x/partial}}", {}, ladder)
    assert ladder_row("x", {"eval_out_trap": {**CELL, "n": 0}}).count("\u2014") == 3
    assert ladder_row("x", {}).count("\u2014") == 3


def test_signed_numbers_use_a_true_minus_and_never_print_negative_zero():
    assert pp(-7.037) == "\u22127.04 pp"
    assert interval((-11.111, -0.001)) == "[\u221211.11, 0.00]"
