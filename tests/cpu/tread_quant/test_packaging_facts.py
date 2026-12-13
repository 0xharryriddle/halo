import pytest

from scripts.tread.packaging_facts import (
    _general_facts,
    _point,
    interval,
    ladder_table,
    pp,
    render,
    train_facts,
    volume_path,
)

CELL = {"pass": 23, "n": 90, "rate_pct": 25.6, "wilson95": [17.7, 35.4], "infra_invalid": 0}


def test_unknown_fact_fails_loudly_and_unfilled_placeholders_survive():
    assert render("{{fact:a}} / {{LADDER:m}} / {{PENDING:x y}}", {"a": "1"}) == "1 / {{LADDER:m}} / {{PENDING:x y}}"
    with pytest.raises(KeyError):
        render("{{fact:missing}}", {})


def test_ladder_table_ranks_all_rows_but_never_the_trained_in_distribution_cells():
    def cell(k, n):
        return {"pass": k, "n": n, "rate_pct": round(100 * k / n, 1), "wilson95": [0.0, 1.0]}

    arm = {"seeds012_pooled_episodes": {"eval_out_trap": cell(9, 270), "eval_in_all_excl_overlap": cell(325, 348)}}
    ladder = {
        "models": {
            "nb": {
                "model": "openai/gpt-oss-120b",
                "scope_items": 90,
                "cohorts": {
                    "eval_out_trap": cell(23, 90),
                    "eval_in_all_excl_overlap": cell(63, 116),
                    "pooled_all": cell(23, 90),
                },
            },
            "ds": {
                "model": "x/partial",
                "scope_items": 306,
                "cohorts": {"eval_out_trap": cell(1, 90), "pooled_all": cell(1, 71)},
            },
        },
        "final_arms": {
            "trained": arm,
            "raw-base": {
                "seeds012_pooled_episodes": {"eval_out_trap": cell(28, 270), "eval_in_all_excl_overlap": cell(84, 348)}
            },
            "prompted-base": {"seeds012_pooled_episodes": {"eval_out_trap": cell(25, 270)}},
        },
    }
    facts = {"oss.seeds": "3", "oss.primary.items": "90", "oss.bf16.pass": "26", "oss.bf16.n": "270"}
    rows = {line.split(" | ")[0]: line for line in ladder_table(ladder, facts).splitlines()[2:]}
    trained = rows["| \u25a0 **gpt-oss-20b trained (SFT)**"]
    assert "**93.4%" not in trained and "<u>93.4%" not in trained and "93.4% (325/348)\u00b2" in trained
    assert (
        "**54.3% (63/116)**" in rows["| openai/gpt-oss-120b"]
    )  # best ranked eval-in once the trained cell is excluded
    assert "<u>24.1% (84/348)</u>" in rows["| gpt-oss-20b raw base"]
    assert "**25.6% (23/90)**" in rows["| openai/gpt-oss-120b"]
    assert "incomplete, 71/306 items scored" in rows["| x/partial"]
    assert rows["| gpt-oss-20b BF16 base (control)"].count("\u2014") == 2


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
    release = tmp_path / "release" / "recipe.yaml"
    release.parent.mkdir()
    pinned.write_text(config.read_text().replace("2.0", "1.0") + "dataset:\n- /outputs/data/x\n")
    release.write_text(config.read_text().replace("2.0", "1.0") + "dataset:\n- data/tread_quant/hub/x\n")
    assert train_facts("q", release, pinned, state)["q.epochs"] == "1"
    release.write_text(config.read_text() + "dataset:\n- data/tread_quant/hub/x\n")  # 2 epochs: not the pinned run
    with pytest.raises(AssertionError, match="beyond the dataset path"):
        train_facts("q", release, pinned, state)
    assert volume_path("tread-runs", "/outputs/x/model") == "Modal volume `tread-runs`: /x/model"


def test_points_are_percent_of_episodes_with_their_denominator_in_the_label():
    assert _point("eval-out x", "24", "8", "90") == {
        "label": "eval-out x (baseline 24/90, value 8/90 episodes)",
        "baseline": 26.67,
        "value": 8.89,
    }


def test_general_rows_name_intervals_that_rest_on_no_or_few_discordant_items():
    caps = {"max_stratum_loss_pp": 5.0, "max_macro_loss_pp": 3.0, "breached": [], "verdict": "pass"}
    paired = [
        {"stratum": "math_knowledge", "n_items": 48, "diff_pp": 0.0, "ci_lo_pp": -39.2, "ci_hi_pp": 39.2},
        {"stratum": "python", "n_items": 48, "diff_pp": 0.0, "ci_lo_pp": -6.25, "ci_hi_pp": 6.25},
        {"stratum": "tools", "n_items": 48, "diff_pp": -18.75, "ci_lo_pp": -31.25, "ci_hi_pp": -8.33},
    ]
    counts = {"math_knowledge": (0, 0), "python": (1, 1), "tools": (0, 9)}
    details = {"paired": [{"stratum": k, "wins": w, "losses": n} for k, (w, n) in counts.items()]}
    facts = _general_facts({"caps": caps, "paired": paired}, details, "g")
    assert "Hoeffding fallback" in facts["g.row.math_knowledge"]
    assert "only 2 discordant items" in facts["g.row.python"]
    assert facts["g.row.tools"].endswith("[\u221231.25, \u22128.33] | \u22125.00 pp | within cap |")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
