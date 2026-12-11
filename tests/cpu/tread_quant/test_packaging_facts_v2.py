"""v2 packaging facts: every display string comes from a real fresh_analysis report, the lock and the run's files."""

import json
import shutil
from datetime import UTC, datetime

import pytest
from ruamel.yaml import YAML

from scripts.tread import fresh_analysis as fa
from scripts.tread import lock_candidate
from scripts.tread.eval_matrix import ROOT
from scripts.tread.packaging_facts import _v2_contrast, gpt_oss_v2_facts, render
from tests.cpu.tread_quant.test_fresh_analysis import (
    _build_fresh_manifest,
    _populate_arm,
    _winning_rule,
    _write_general_locked,
)

pytestmark = pytest.mark.cpu

RECIPE = ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3-6fam.yaml"


@pytest.fixture(scope="module")
def drive(tmp_path_factory):
    """`<drive>/v2` as the Phase 4 operator leaves it, with the candidate locked before fresh opened."""
    root = tmp_path_factory.mktemp("drive")
    v2 = root / "v2"
    work = root / "work"
    export, adapter = work / "export", work / "adapter"
    export.mkdir(parents=True)
    adapter.mkdir()
    (export / "config.json").write_text(json.dumps({"_name_or_path": "/outputs/v2-h1b/merged-12"}))
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter")
    recipe = work / "recipe.yaml"
    shutil.copyfile(RECIPE, recipe)
    gate = work / "go_gate.json"
    gate.write_text(json.dumps({"binding_verdict": "GO"}))
    lock = lock_candidate.build(
        export, adapter, recipe, "c" * 40, gate, ["D-140"], None, now=datetime(2026, 12, 1, tzinfo=UTC)
    )
    v2.mkdir()
    (v2 / "candidate-lock-v2.json").write_text(json.dumps(lock))

    run = v2 / "v2-p3-6fam"
    run.mkdir()
    yaml = YAML(typ="safe")
    runtime = yaml.load(recipe)
    # The launcher rewrites the servers and the trajectory directory; no training field changes.
    runtime["rollout_server_configs"] = [{"url": "http://vllm-1:8000", "group_host": "trainer"}]
    runtime["environment_kwargs"]["train_trajectory_dir"] = "/outputs/v2-p3-6fam/trajectories"
    yaml.dump(runtime, run / "runtime.yaml")
    history = [
        {"learning_rate": 5e-6, "step": 1},
        {"learning_rate": 1e-5, "step": 2},
        {"learning_rate": 1e-5, "step": 10},
    ]
    (run / "trainer_state.json").write_text(json.dumps({"global_step": 10, "log_history": history}))

    manifest = work / "fresh.manifest.jsonl"
    records = _build_fresh_manifest(manifest)
    summary, details = _write_general_locked(v2 / "fresh-binding/general-locked", cand_crit=0, base_crit=1)
    for arm in fa.ARMS:
        _populate_arm(work / "matrix" / arm, records, layout="per_seed", rule_fn=_winning_rule(arm))
    report = fa.analyze_fresh(
        [manifest],
        {arm: work / "matrix" / arm for arm in fa.ARMS},
        general_summary=summary,
        general_details=details,
    )
    (v2 / "fresh-binding").mkdir(exist_ok=True)
    (v2 / "fresh-binding/fresh_analysis.json").write_text(json.dumps(report))
    return root


def test_v2_facts_are_read_from_the_binding_report_lock_and_run(drive):
    facts = gpt_oss_v2_facts(drive)
    assert facts["v2.decision"] == "superior_and_retained" and facts["v2.primary_decision"] == "superior"
    assert facts["v2.seeds"] == "3" and facts["v2.primary.items"] == "90" and facts["v2.filtered"] == "no"
    assert (facts["v2.primary.trained"], facts["v2.primary.raw"]) == ("162/270", "27/270")
    assert facts["v2.primary.trained.pct"] == "60.0%" and facts["v2.primary.trained.invalid"] == "0"
    assert facts["v2.primary.vs_raw"].startswith("+50.00 pp [") and facts["v2.primary.vs_raw.interpretation"] == (
        "positive"
    )
    assert facts["v2.primary.vs_prompted.interpretation"] == "positive"
    assert facts["v2.seed.trained"] == "54/54/54"
    families = {"corporate-actions", "purged-cross-validation", "timestamp-alignment"}
    assert {key.split(".")[2] for key in facts if key.startswith("v2.family.")} == families
    assert all(len(facts[f"v2.family.{family}"].split(" / ")) == 4 for family in families)
    assert facts["v2.behaviour.trained.inspect"] == "100.0%" and facts["v2.behaviour.trained.reads"] == "3.00"
    assert facts["v2.behaviour.trained.accuracy_given_final"] == "75.0%"
    assert facts["v2.general.d099"] == "pass" and facts["v2.general.n_critical"] == "0"
    assert facts["v2.general.critical"] == "none" and facts["v2.general.macro"].startswith("+1.04 pp")
    assert (facts["v2.train.beta"], facts["v2.train.lr"], facts["v2.train.groups_per_step"]) == ("0.02", "1e-05", "4")
    assert (facts["v2.train.steps"], facts["v2.train.max_steps"], facts["v2.train.attn"]) == ("10", "15", "eager")
    assert facts["v2.lock.gate"] == "GO" and facts["v2.lock.decisions"] == "D-140"
    assert render("{{fact:v2.primary.trained}} vs {{fact:v2.primary.raw}}", facts) == "162/270 vs 27/270"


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
        ("recipe_changed", "is not the locked recipe"),
        ("other_general", "not the one the analysis judged"),
        ("lr_peak", "peak learning rate"),
    ],
)
def test_v2_facts_refuse_artifacts_that_do_not_belong_together(drive, tmp_path, tamper, reason):
    copy = tmp_path / "drive"
    shutil.copytree(drive, copy)
    v2 = copy / "v2"
    if tamper == "lock_after_fresh":
        _rewrite(v2 / "candidate-lock-v2.json", lambda d: d.update(created_utc="2999-01-01T00:00:00+00:00"))
    elif tamper == "final_split":
        _rewrite(v2 / "fresh-binding/fresh_analysis.json", lambda d: d.update(split="final"))
    elif tamper == "three_arms":
        _rewrite(v2 / "fresh-binding/fresh_analysis.json", lambda d: d.update(arms=d["arms"][:3]))
    elif tamper == "runtime_beta":
        runtime = v2 / "v2-p3-6fam/runtime.yaml"
        runtime.write_text(runtime.read_text().replace("beta: 0.02", "beta: 0.0"))
    elif tamper == "recipe_changed":
        edited = tmp_path / "recipe.yaml"
        edited.write_text(RECIPE.read_text() + "# edited after the lock\n")
        _rewrite(v2 / "candidate-lock-v2.json", lambda d: d["recipe"].update(yaml=str(edited)))
    elif tamper == "other_general":
        _rewrite(
            v2 / "fresh-binding/general-locked/general_summary.json", lambda d: d["caps"].update(breached=["tools"])
        )
    else:
        _rewrite(v2 / "v2-p3-6fam/trainer_state.json", lambda d: d["log_history"].append({"learning_rate": 2e-5}))
    with pytest.raises(AssertionError, match=reason):
        gpt_oss_v2_facts(copy)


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
