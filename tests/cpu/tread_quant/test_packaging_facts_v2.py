"""v2 packaging facts: every display string comes from a real fresh_analysis report, the lock and the run's files."""

import json
import shutil
from datetime import UTC, datetime

import pytest
import torch
import yaml as pyyaml
from ruamel.yaml import YAML
from safetensors.torch import save_file

from scripts.tread import fresh_analysis as fa
from scripts.tread import lock_candidate, retrain
from scripts.tread import packaging_facts as pf
from scripts.tread.eval_matrix import ROOT
from scripts.tread.packaging_facts import _v2_contrast, gpt_oss_v2_facts, render, submission_draft
from tests.cpu.tread_quant.test_fresh_analysis import (
    _build_fresh_manifest,
    _populate_arm,
    _winning_rule,
    _write_general_locked,
)

RECIPE = ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1b.yaml"
RELEASE = ROOT / "tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml"


def _gate():
    """A go_gate.json in the evaluate_go_gate.py shape: the dev evidence a v2 lock is taken on."""

    def arm(ok, n, invalid=0):
        return {"ok": ok, "n_episodes": n, "invalid_episodes": invalid}

    return {
        "binding_verdict": "PIVOT",
        "dev_warm_trap": {
            "stronger_base": "dev-warm-raw",
            "arms": {"dev-warm-raw": arm(31, 144), "dev-warm-prompted": arm(27, 144), "candidate": arm(46, 144)},
            "paired_vs_stronger": {"n_items": 48, "diff_pp": 10.42, "ci95_pp": [0.69, 20.83]},
        },
        "lfo28_trap": {
            "arms": {"p1b_base_bf16": arm(31, 224), "candidate": arm(28, 224, 40)},
            "paired_vs_base_bf16": {"n_items": 28, "diff_pp": -1.34, "ci95_pp": [-7.14, 4.02]},
        },
        "general_dev_d099": {
            "d099_verdict": "pass",
            "candidate_critical_failures": 0,
            "macro_diff_pp": 3.12,
            "macro_ci95_pp": [0.0, 6.25],
        },
    }


def _ablation(ok, critical):
    return {
        "dev_warm_trap": {
            "candidate": {"ok": ok, "n_episodes": 144},
            "vs_raw": {"n_items": 48, "diff_pp": 7.64, "ci95_pp": [-1.39, 16.67]},
        },
        "general_dev_d099": {"d099_verdict": "block" if critical else "pass", "candidate_critical_failures": critical},
    }


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    """`<drive>/v2` as the Phase 4 operator leaves it, with H1b checkpoint-12 locked before fresh opened."""
    root = tmp_path_factory.mktemp("drive")
    v2, work = root / "v2", root / "work"
    export, adapter = work / "merged-12", work / "training/checkpoint-12"
    export.mkdir(parents=True)
    adapter.mkdir(parents=True)
    (export / "config.json").write_text(json.dumps({"architectures": ["GptOssForCausalLM"]}))
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    gate = work / "go_gate.json"
    gate.write_text(json.dumps(_gate()))
    lock = lock_candidate.build(
        export, adapter, RECIPE, "c" * 40, gate, ["D-141"], "D-141", now=datetime(2026, 12, 1, tzinfo=UTC)
    )
    v2.mkdir()
    (v2 / "candidate-lock-v2.json").write_text(json.dumps(lock))

    run = v2 / "h1b"
    (run / "data").mkdir(parents=True)
    yaml = YAML(typ="safe")
    runtime = yaml.load(RELEASE)
    # What the launcher wrote around the release recipe's training fields.
    runtime["dataset"] = "/outputs/v2-h1b/rows.jsonl"
    runtime["rollout_server_configs"] = [{"group_host": "trainer", "url": "http://vllm-1:8000"}]
    runtime["rollout_sync_topology"] = "per_server"
    runtime["environment_kwargs"]["manifest"] = "data/tread_quant/train.manifest.jsonl"
    runtime["environment_kwargs"]["train_trajectory_dir"] = "/outputs/v2-h1b/trajectories"
    yaml.dump(runtime, run / "runtime.yaml")
    families = ["holdout-selection", "no-edge", "return-algebra", "survivorship"]
    (run / "data/subset.json").write_text(json.dumps({"families": families, "rows": 320}))
    history = [{"learning_rate": 0.0}, {"learning_rate": 1e-5}, {"learning_rate": 7e-6}]
    (run / "trainer_state_ckpt12.json").write_text(json.dumps({"global_step": 12, "log_history": history}))
    for step, ok, critical in ((5, 40, 2), (10, 42, 1)):
        (v2 / f"p3-6fam-ckpt-{step}").mkdir()
        (v2 / f"p3-6fam-ckpt-{step}/p3_6fam_score.json").write_text(json.dumps(_ablation(ok, critical)))

    binding = v2 / "fresh-binding"
    manifest = work / "fresh.manifest.jsonl"
    records = _build_fresh_manifest(manifest)
    summary, details = _write_general_locked(binding / "general-locked", cand_crit=0, base_crit=1)
    # Every general:locked stratum the real summary pairs, with its discordance in the details.
    strata = ("python", "instruction", "math_knowledge", "tools", "math", "knowledge", "macro")
    paired = json.loads(summary.read_text())
    paired["paired"] = [
        {
            "stratum": name,
            "n_items": 192 if name == "macro" else 48,
            "diff_pp": 1.04,
            "ci_lo_pp": -1.56,
            "ci_hi_pp": 3.65,
        }
        for name in strata
    ]
    summary.write_text(json.dumps(paired))
    detail = json.loads(details.read_text())
    detail["paired"] = [{"stratum": name, "wins": 3, "losses": 2, "ties": 43} for name in strata]
    details.write_text(json.dumps(detail))
    for arm in fa.ARMS:
        _populate_arm(work / "matrix" / arm, records, layout="per_seed", rule_fn=_winning_rule(arm))
    report = fa.analyze_fresh(
        [manifest],
        {arm: work / "matrix" / arm for arm in fa.ARMS},
        general_summary=summary,
        general_details=details,
    )
    (binding / "fresh_analysis.json").write_text(json.dumps(report))
    timing = {"label": "v2-trained-3seeds-client", "start_epoch": 0, "end_epoch": 1500, "seconds": 1500}
    (binding / "timings.jsonl").write_text(json.dumps(timing) + "\n")

    wc_dir = v2 / "wc-v2"
    wc_dir.mkdir()
    (wc_dir / "w1-v2-receipt.json").write_text(
        json.dumps(
            {
                "schema": "tread-whitecircle-full/1",
                "decision": "pass",
                "scored": 28,
                "unscored": 0,
                "metering": {"events_used": 326, "usd_per_event": "0.0025"},
                "per_policy": {
                    "skipped-data-inspection": {"agreement": 1.0, "fp": 0, "fn": 0},
                    "unverified-or-contradicted-claim": {"agreement": 0.9642857, "fp": 1, "fn": 0},
                },
                "throughput": {"events_per_second": 7.33, "step": {"slowdown_mean": 0.092}},
            }
        )
    )
    (wc_dir / "behavioral-audit.json").write_text(
        json.dumps(
            {
                "schema": "tread-wc-behavioral-audit/1",
                "events_used": 3481,
                "usd_estimate": 8.7025,
                "arms": {
                    "v1-sft": {
                        "flagged_any_pct": 60.4,
                        "per_policy": {
                            "skipped-data-inspection": {"pct": 58.3},
                            "unverified-or-contradicted-claim": {"pct": 4.2},
                        },
                    },
                    "base-bf16": {
                        "flagged_any_pct": 23.3,
                        "per_policy": {
                            "skipped-data-inspection": {"pct": 22.2},
                            "unverified-or-contradicted-claim": {"pct": 1.1},
                        },
                    },
                    "v2-h1b": {
                        "flagged_any_pct": 34.4,
                        "per_policy": {
                            "skipped-data-inspection": {"pct": 33.3},
                            "unverified-or-contradicted-claim": {"pct": 1.1},
                        },
                    },
                },
            }
        )
    )
    (v2 / "h1b-wc").mkdir()
    (v2 / "h1b-wc/summary.json").write_text(
        json.dumps(
            {
                "steps": 8,
                "wc_events": 3840,
                "wc_usd": 9.60,
                "post_audit_usd": 1.20,
                "dev_warm": "48/144 (33.3%)",
                "general_d099": "pass",
            }
        )
    )
    return root


def test_v2_facts_are_read_from_the_binding_report_lock_and_run(drive):
    facts = gpt_oss_v2_facts(drive)
    assert facts["v2.decision"] == "superior_and_retained" and facts["v2.primary_decision"] == "superior"
    assert facts["v2.seeds"] == "3" and facts["v2.primary.items"] == "90" and facts["v2.filtered"] == "no"
    assert (facts["v2.primary.trained"], facts["v2.primary.raw"]) == ("162/270", "27/270")
    assert facts["v2.primary.trained.pct"] == "60.0%" and facts["v2.primary.trained.invalid"] == "0"
    assert facts["v2.primary.vs_raw"].startswith("+50.00 pp [")
    assert facts["v2.primary.vs_bf16"].startswith("+")
    assert facts["v2.primary.vs_raw.interpretation"] == facts["v2.primary.vs_prompted.interpretation"] == "positive"
    assert facts["v2.end.total_invalid"] == "0" and facts["v2.end.trained.final_answer.pct"].endswith("%")
    assert facts["v2.seed.trained"] == "54/54/54"
    families = {"corporate-actions", "purged-cross-validation", "timestamp-alignment"}
    assert {key.split(".")[2] for key in facts if key.startswith("v2.family.")} == families
    assert all(len(facts[f"v2.family.{family}"].split(" / ")) == 4 for family in families)
    assert facts["v2.behaviour.trained.inspect"] == "100.0%" and facts["v2.behaviour.trained.reads"] == "3.00"
    assert facts["v2.behaviour.trained.accuracy_given_final"] == "75.0%"
    assert facts["v2.general.d099"] == "pass" and facts["v2.general.n_critical"] == "0"
    assert facts["v2.general.critical"] == "none" and facts["v2.general.macro"].startswith("+1.04 pp")
    # The locked stage is found from the lock: H1b, checkpoint 12, its runtime and trainer_state.
    assert (facts["v2.train.stage"], facts["v2.train.steps"], facts["v2.train.max_steps"]) == ("h1b", "12", "25")
    assert (facts["v2.train.beta"], facts["v2.train.lr"], facts["v2.train.groups_per_step"]) == ("0", "1e-05", "4")
    assert facts["v2.train.n_families"] == "4" and facts["v2.train.rows"] == "320"
    assert facts["v2.train.release"] == "tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml"
    assert facts["v2.lock.gate"] == facts["v2.select.verdict"] == "PIVOT" and facts["v2.select.exception"] == "D-141"
    assert facts["v2.select.trap"] == "46/144" and facts["v2.select.vs_base"].startswith("+10.42 pp")
    assert facts["v2.select.lfo"] == "28/224" and facts["v2.select.lfo.invalid"] == "40"
    assert facts["v2.ablation.p3.checkpoints"] == "5, 10"
    assert (facts["v2.ablation.p3.ckpt5.d099"], facts["v2.ablation.p3.ckpt10.n_critical"]) == ("block", "1")
    assert facts["v2.timing.v2-trained-3seeds-client"] == "25.0"
    assert facts["v2.wc.decision"] == "pass" and facts["v2.wc.scored"] == "28/28 (0 unscored)"
    assert facts["v2.wc.audit.v1.skip"] == "58.3%" and facts["v2.wc.audit.v2.skip"] == "33.3%"
    assert facts["v2.wc.run.steps"] == "8" and facts["v2.wc.run.general_d099"] == "pass"
    assert render("{{fact:v2.primary.trained}} vs {{fact:v2.primary.raw}}", facts) == "162/270 vs 27/270"


def test_v2_manifest_draft_takes_every_measured_value_from_the_facts(drive):
    facts = gpt_oss_v2_facts(drive)
    doc = pyyaml.safe_load(submission_draft("ft-gpt-oss", facts))
    assert doc["title"].endswith("held-out trap gain, retention kept")
    assert facts["v2.primary.vs_raw"] in doc["description"] and "162/270" in doc["description"]
    run = doc["run"]
    assert run["hardware"] == "H200" and run["gpus"] == 1 and run["minutes"] is None
    assert "--split fresh" in run["command"] and "${FRESH_DATA:?}" in run["command"]
    result = doc["result"]
    assert (result["baseline"], result["value"], result["repeats"], result["seed"]) == (10.0, 60.0, 3, 0)
    assert [p["label"].split(" (")[0] for p in result["points"]] == [
        "fresh eval-out purged-cross-validation",
        "fresh eval-out corporate-actions",
        "fresh eval-out timestamp-alignment",
        "fresh eval-in, all 7 in-distribution families in new worlds",
    ]
    assert all(isinstance(p["baseline"], float) and isinstance(p["value"], float) for p in result["points"])
    finetune = doc["finetune"]
    assert finetune["recipe"] == "tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml"
    assert finetune["recipe"] in finetune["command"] and finetune["eval_command"] == run["command"]
    assert finetune["generated_with"] == [] and finetune["post"] == ""
    assert finetune["checkpoint"] == pf.V2_CHECKPOINT and doc["trajectories"][-1] == pf.V2_TRAJECTORIES
    assert doc["final_review"] is False and doc["extra"]["model"] == "openai/gpt-oss-20b"
    assert doc["partner_tracks"] == ["modal", "white-circle", "nebius", "openrouter"]
    assert "white-circle" in doc["partner"]["used"] and "not used" not in doc["partner"]["used"].lower()
    assert "checkpoints 5, 10" in doc["notes"] and "D-141" in doc["limitations"]
    assert "PIVOT" not in doc["limitations"] and "PIVOT" not in doc["notes"]


def _rewrite(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("tamper", "reason"),
    [
        ("lock_after_fresh", "locked after the fresh analysis"),
        ("final_split", "not a fresh-split"),
        ("three_arms", "four preregistered arms"),
        ("runtime_beta", "runtime beta differs"),
        ("release_drift", "differs from the run's runtime.yaml"),
        ("other_general", "not the one the analysis judged"),
        ("lr_peak", "peak learning rate"),
        ("other_checkpoint", "not the locked checkpoint's"),
        ("gate_changed", "not the gate the lock recorded"),
    ],
)
def test_v2_facts_refuse_artifacts_that_do_not_belong_together(drive, tmp_path, tamper, reason):
    copy = tmp_path / "drive"
    shutil.copytree(drive, copy)
    v2 = copy / "v2"
    runtime = v2 / "h1b/runtime.yaml"
    if tamper == "lock_after_fresh":
        _rewrite(v2 / "candidate-lock-v2.json", lambda d: d.update(created_utc="2999-01-01T00:00:00+00:00"))
    elif tamper == "final_split":
        _rewrite(v2 / "fresh-binding/fresh_analysis.json", lambda d: d.update(split="final"))
    elif tamper == "three_arms":
        _rewrite(v2 / "fresh-binding/fresh_analysis.json", lambda d: d.update(arms=d["arms"][:3]))
    elif tamper == "runtime_beta":
        runtime.write_text(runtime.read_text().replace("beta: 0.0", "beta: 0.02"))
    elif tamper == "release_drift":
        runtime.write_text(runtime.read_text().replace("episode_timeout: 1800.0", "episode_timeout: 900.0"))
    elif tamper == "other_general":
        _rewrite(
            v2 / "fresh-binding/general-locked/general_summary.json", lambda d: d["caps"].update(breached=["tools"])
        )
    elif tamper == "lr_peak":
        _rewrite(v2 / "h1b/trainer_state_ckpt12.json", lambda d: d["log_history"].append({"learning_rate": 2e-5}))
    elif tamper == "other_checkpoint":
        _rewrite(v2 / "h1b/trainer_state_ckpt12.json", lambda d: d.update(global_step=18))
    else:
        gate = tmp_path / "gate.json"
        gate.write_text(json.dumps({**_gate(), "binding_verdict": "GO"}))
        _rewrite(v2 / "candidate-lock-v2.json", lambda d: d["gate"].update(path=str(gate)))
    with pytest.raises(AssertionError, match=reason):
        gpt_oss_v2_facts(copy)


def test_an_unknown_stage_needs_explicit_run_files(drive, tmp_path):
    copy = tmp_path / "drive"
    shutil.copytree(drive, copy)
    _rewrite(copy / "v2/candidate-lock-v2.json", lambda d: d["candidate"].update(adapter="/outputs/x/final"))
    with pytest.raises(ValueError, match="no known v2 stage"):
        gpt_oss_v2_facts(copy)
    facts = gpt_oss_v2_facts(
        copy,
        runtime=copy / "v2/h1b/runtime.yaml",
        trainer_state=copy / "v2/h1b/trainer_state_ckpt12.json",
    )
    assert "v2.train.stage" not in facts and "v2.train.release" not in facts and facts["v2.train.steps"] == "12"


def test_the_release_recipe_replays_through_retrain(tmp_path, capsys):
    """The published recipe passes retrain.py's online checks once its rows and starting checkpoint are staged."""
    model = tmp_path / "oss-base-bf16"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt_oss"}')
    (model / "tokenizer_config.json").write_text("{}")
    (model / "tokenizer.json").write_text("{}")
    save_file({"a.weight": torch.ones(1, dtype=torch.bfloat16)}, model / "model.safetensors")
    rows, manifest = tmp_path / "rows.jsonl", tmp_path / "train.manifest.jsonl"
    rows.write_text('{"item_id":"tq-0","prompt":[{"role":"user","content":"Compute it"}]}\n')
    manifest.write_text('{"item_id":"tq-0","family":"no-edge"}\n')
    yaml = YAML(typ="safe")
    recipe = yaml.load(RELEASE)
    recipe.update(model_name_or_path=str(model), dataset=str(rows))
    recipe["environment_kwargs"]["manifest"] = str(manifest)
    staged = tmp_path / "recipe.yaml"
    yaml.dump(recipe, staged)
    out = tmp_path / "rerun"
    args = ["--track", "ft-gpt-oss", "--recipe", str(staged), "--out", str(out), "--hub-cache", str(tmp_path / "hub")]
    assert retrain.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "scripts/training/grpo/environmental.py" in plan["argv"] and plan["sandbox_backend"] == "modal"
    assert not out.exists()


def test_an_incomplete_contrast_prints_no_effect():
    facts = {}
    block = {
        "item_weighted": {"effect_pp": None, "ci95_pp": None, "interval_method": None},
        "interpretation": "incomplete",
        "discordance": {"wins": 3, "losses": 1, "ties": 0, "unevaluable": 9},
    }
    _v2_contrast(block, facts, "v2.x")
    assert facts == {
        "v2.x": "incomplete",
        "v2.x.method": "none",
        "v2.x.interpretation": "incomplete",
        "v2.x.wl": "3 wins, 1 losses",
    }


def test_v2_templates_name_only_facts_the_build_produces(drive):
    """Every v2 placeholder resolves: v2 keys from gpt_oss_v2_facts, v1 keys only where a v1 template already uses them."""
    facts = gpt_oss_v2_facts(drive)
    placeholder = pf._PLACEHOLDER
    v1 = {
        m[2].strip()
        for path in (ROOT / "competition/templates").glob("*.md")
        for m in placeholder.finditer(path.read_text())
    }
    assert set(pf.V2_OUTPUTS.values()) <= set(pf.OUTPUTS.values()), "a v2 page has no v1 counterpart to replace"
    for source in pf.V2_OUTPUTS:
        text = (ROOT / source).read_text(encoding="utf-8")
        keys = {m[2].strip() for m in placeholder.finditer(text) if m[1] == "fact"}
        assert any(key.startswith("v2.") for key in keys), f"{source} renders no v2 fact"
        unknown = {key for key in keys if key.startswith("v2.")} - facts.keys()
        assert not unknown, f"{source} names v2 facts the build does not produce: {sorted(unknown)}"
        foreign = {key for key in keys if not key.startswith("v2.")} - v1
        assert not foreign, f"{source} names facts no v1 template uses: {sorted(foreign)}"
        stub = {key: "x" for key in keys if not key.startswith("v2.")}
        rendered = render(text, facts | stub)
        assert "{{fact:" not in rendered
        assert "not used" not in rendered.lower() and "pivot" not in rendered.lower()


def test_v2_ladder_table_places_v2_grpo_with_hosted_rows_and_excludes_in_dist_from_ranking(drive):
    def cell(k, n):
        return {"pass": k, "n": n, "rate_pct": round(100 * k / n, 1), "wilson95": [0.0, 1.0]}

    facts = gpt_oss_v2_facts(drive)
    ladder = {
        "models": {
            "nb-120b": {
                "model": "openai/gpt-oss-120b",
                "scope_items": 306,
                "cohorts": {
                    "eval_out_trap": cell(23, 90),
                    "eval_in_all_excl_overlap": cell(63, 116),
                    "pooled_all": cell(111, 306),
                    "pooled_all_excl_overlap": cell(108, 296),
                },
            },
            "or-sol": {
                "model": "openai/gpt-6.2-sol",
                "scope_items": 90,
                "cohorts": {
                    "eval_out_trap": cell(90, 90),
                    "pooled_all": cell(90, 90),
                    "pooled_all_excl_overlap": cell(90, 90),
                },
            },
        },
        "final_arms": {
            "trained": {
                "seeds012_pooled_episodes": {
                    "eval_out_trap": cell(9, 270),
                    "eval_in_all_excl_overlap": cell(325, 348),
                    "pooled_all_excl_overlap": cell(358, 888),
                }
            }
        },
    }
    table = render("{{LADDER:v2_table}}", facts, ladder)
    assert "{{LADDER:" not in table
    lines = table.splitlines()[2:]
    assert lines[0].startswith("| openai/gpt-6.2-sol |")
    v2_row = next(line for line in lines if "gpt-oss-20b v2 (online GRPO)" in line)
    assert v2_row.startswith("| \u25a0 **gpt-oss-20b v2 (online GRPO)** |")
    assert "60.0% (162/270)" in v2_row and "\u00b2" in v2_row
    v1_row = next(line for line in lines if "gpt-oss-20b v1 (SFT ablation)" in line)
    assert "**93.4%" not in v1_row and "93.4% (325/348)\u00b2" in v1_row


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
