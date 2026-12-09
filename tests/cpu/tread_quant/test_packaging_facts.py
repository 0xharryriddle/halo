import pytest

from scripts.tread.packaging_facts import interval, ladder_row, pp, render, train_facts, volume_path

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
        "final_arms": {
            "raw-base": {
                "seed0": {"eval_out_trap": CELL},
                "seeds012_pooled_episodes": {"eval_out_trap": {**CELL, "pass": 28, "n": 270}},
            }
        },
    }
    row = render("{{LADDER:openai/gpt-oss-120b}}", {}, ladder)
    assert row.startswith(
        "| openai/gpt-oss-120b (hosted, seed 0) | 23/90 (25.6%, Wilson 17.7\u201335.4) | \u2014 | \u2014 |"
    )
    arm_rows = render("{{LADDER:arm:raw-base}}", {}, ladder).splitlines()
    assert arm_rows[0].startswith("| raw-base (our final arm, 3 seeds pooled; primary basis) | 28/270")
    assert arm_rows[1].startswith("| raw-base (our final arm, seed 0) | 23/90")
    assert render("{{LADDER:other/model}}", {}, ladder) == "{{LADDER:other/model}}"
    assert "incomplete: 71/306 items scored" in render("{{LADDER:x/partial}}", {}, ladder)
    assert ladder_row("x", {"eval_out_trap": {**CELL, "n": 0}}).count("\u2014") == 3
    assert ladder_row("x", {}).count("\u2014") == 3


def test_signed_numbers_use_a_true_minus_and_never_print_negative_zero():
    assert pp(-7.037) == "\u22127.04 pp"
    assert interval((-11.111, -0.001)) == "[\u221211.11, 0.00]"


def test_train_facts_come_from_the_config_and_reject_a_run_that_differs(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("learning_rate: 3.0e-05\nlora_r: 32\nlora_alpha: 64\nnum_train_epochs: 2.0\n")
    pinned = tmp_path / "pinned.yaml"
    state = tmp_path / "state.json"
    state.write_text(
        '{"epoch": 1.0, "global_step": 570, "log_history": [{"learning_rate": 3e-05}, {"learning_rate": 1e-05}]}'
    )
    pinned.write_text(config.read_text().replace("2.0", "1.0"))
    facts = train_facts("q", config, pinned, state)
    assert (facts["q.lr"], facts["q.epochs"], facts["q.config_epochs"]) == ("3e-05", "1", "2")
    pinned.write_text(config.read_text().replace("3.0e-05", "1.0e-04").replace("2.0", "1.0"))
    with pytest.raises(AssertionError):
        train_facts("q", config, pinned, state)
    assert volume_path("tread-runs", "/outputs/x/model") == "Modal volume `tread-runs`: /x/model"
