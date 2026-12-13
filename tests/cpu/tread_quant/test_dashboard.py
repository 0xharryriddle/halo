"""Dashboard contracts for on-disk Halo artifacts, loopback HTTP, and offline export."""

import base64
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from scripts.tread.eval_matrix import METHODOLOGY_SHA256
from tread_quant.dashboard import collect
from tread_quant.dashboard import server as dashboard_server

FIXTURES = Path(__file__).with_name("fixtures_dashboard")
PUBLIC_CONFIGS = Path(collect.__file__).parents[1] / "configs"


def _toy_counts(items, pass_percent, *, missing=0):
    scheduled = 3 * items
    eligible = scheduled - missing
    passes = eligible * pass_percent // 100
    return {
        "scheduled": scheduled,
        "eligible": eligible,
        "missing": missing,
        "infra_invalid": 0,
        "passes": passes,
        "misses": eligible - passes,
        "research_correct_percent": 100 * passes / scheduled if not missing else None,
    }


def _toy_matrix(root, family, case, *, primary_items=90, pooled_items=306):
    """Fabricated aggregate reports only. Never generate items, trajectories or model results."""
    root.mkdir()
    base, trained = f"fixture/{family}-base", f"fixture/{root.name}-checkpoint"
    arms = [
        {"name": "raw-base", "model": base, "prompt_sha256": None},
        {"name": "prompted-base", "model": base, "prompt_sha256": METHODOLOGY_SHA256},
        {"name": "trained", "model": trained, "prompt_sha256": None},
    ]
    schedule = {"arms": arms, "split": "final", "seeds": [0, 1, 2]}
    plan = {**schedule, "schema": "tread-eval-run/1", "family": family, "env": {"private": "TOY-PLAN-CANARY"}}
    summary = {
        **schedule,
        "schema": "tread-eval-summary/1",
        "created_utc": "synthetic fixture",
        "families": ["toy"],
        "cells": [
            {
                "arm": "trained",
                "family": "toy",
                "variant": "trap",
                "seed": None,
                "n_valid": 8,
                "n_pass": 6,
                "n_infra_invalid": 0,
                "rate": 0.75,
            }
        ],
        "paired": [],
        "end_reasons": [],
    }
    receipts = {}
    for filename, artifact in (("eval-plan.json", plan), ("eval_summary.json", summary)):
        data = json.dumps(artifact).encode()
        (root / filename).write_bytes(data)
        receipts[filename] = hashlib.sha256(data).hexdigest()
    if case == "missing":
        return

    def counts(items):
        raw_rate = 60 if case in ("not_shown", "invalid") else 40
        return {
            arm["name"]: _toy_counts(items, rate, missing=int(case == "incomplete" and arm["name"] == "prompted-base"))
            for arm, rate in zip(arms, (raw_rate, 50, 60), strict=True)
        }

    primary = {
        "scheduled_items": primary_items,
        "manifest_items": primary_items,
        "arms": counts(primary_items),
        "contrasts": {},
        "cohort": "eval-out",
        "variant": "trap",
        "decision_weighting": "item_weighted",
        "superiority_boundary_pp": 0,
    }
    pooled = {"scheduled_items": pooled_items, "manifest_items": pooled_items, "arms": counts(pooled_items)}
    for name, effect, ci in (("raw-base", 20, [1.25, 50]), ("prompted-base", 10, [0.125, 25])):
        if case in ("not_shown", "invalid"):
            effect, ci = (0, [-8, 8]) if name == "raw-base" else (10, [0, 25])
        partial = case == "incomplete" and name == "prompted-base"
        estimate = {"effect_pp": None if partial else effect, "ci95_pp": None if partial else ci}
        primary["contrasts"][name] = {
            "status": "incomplete" if partial else "complete",
            "interpretation": "incomplete" if partial else "positive" if ci[0] > 0 else "inconclusive",
            "eligible_items": primary_items - int(partial),
            "eligible_item_seeds": 3 * primary_items - int(partial),
            "item_weighted": estimate,
            "equal_family": estimate.copy(),
        }
    report = {
        **schedule,
        "schema": "tread-primary-analysis/1",
        "endpoint": "research_correct",
        "preregistration_sha256": hashlib.sha256(
            (PUBLIC_CONFIGS / "primary-preregistration.yaml").read_bytes()
        ).hexdigest(),
        "final_split_sha256": hashlib.sha256((PUBLIC_CONFIGS / "final-split.yaml").read_bytes()).hexdigest(),
        "decision": "superior" if case == "invalid" else case,
        "primary": primary,
        "secondary": {"pooled": pooled},
        "inputs": {
            "matrix_receipts": receipts,
            "trajectories": [{"missing_item_ids": ["TOY-ITEM-CANARY"] if case == "incomplete" else []}],
        },
    }
    (root / "primary_analysis.json").write_text(json.dumps(report), encoding="utf-8")
    return report


def test_primary_receipts_bind_model_identity_without_directory_inference(tmp_path):
    root = tmp_path / "TOY-ft-hf"
    _toy_matrix(root, "gpt-oss", "superior")
    headline = collect.collect_run(root)["primary"]
    cohorts = headline.pop("cohorts")
    assert cohorts["eval-out"] == ["corporate-actions", "purged-cross-validation", "timestamp-alignment"]
    assert headline == {
        "decision": "superior",
        "track": "ft-gpt-oss",
        "trained": "fixture/TOY-ft-hf-checkpoint",
        "base": "fixture/gpt-oss-base",
        "contrasts": {
            "raw-base": {"effect_pp": 20, "ci95_pp": [1.25, 50]},
            "prompted-base": {"effect_pp": 10, "ci95_pp": [0.125, 25]},
        },
        "arms": {
            "raw-base": {"passes": 108, "scheduled": 270},
            "prompted-base": {"passes": 135, "scheduled": 270},
            "trained": {"passes": 162, "scheduled": 270},
        },
        "items": 90,
    }
    plan = root / "eval-plan.json"
    original = plan.read_bytes()
    plan.unlink()
    assert collect.collect_run(root)["primary"] == {**headline, "cohorts": cohorts, "track": None}
    plan.write_bytes(original.replace(b'"family": "gpt-oss"', b'"family": "qwen"'))
    assert collect.collect_run(root)["primary"]["decision"] == "invalid"
    plan.write_bytes(original)
    with (root / "eval_summary.json").open("ab") as stream:
        stream.write(b"\n")
    assert collect.collect_run(root)["primary"]["decision"] == "invalid"


def _arm_records(root, report, family="gpt-oss"):
    """Per-arm launch records whose trajectory hashes the report lists, as the Modal evaluator writes them."""
    report["inputs"]["trajectories"] = [
        {"arm": arm["name"], "seed": seed, "sha256": hashlib.sha256(f"{arm['name']}{seed}".encode()).hexdigest()}
        for arm in report["arms"]
        for seed in report["seeds"]
    ]
    (root / "primary_analysis.json").write_text(json.dumps(report), encoding="utf-8")
    for arm in report["arms"]:
        (root / arm["name"]).mkdir()
        record = {
            "schema": "tread-modal-eval-arm/1",
            "family": family,
            "split": "final",
            "trajectories": {
                str(t["seed"]): t["sha256"] for t in report["inputs"]["trajectories"] if t["arm"] == arm["name"]
            },
        }
        (root / arm["name"] / "arm.json").write_text(json.dumps(record), encoding="utf-8")


def test_arm_records_bound_to_the_report_name_the_track(tmp_path):
    root = tmp_path / "TOY-arms"
    report = _toy_matrix(root, "gpt-oss", "superior")
    (root / "eval-plan.json").unlink()
    _arm_records(root, report)
    assert collect.collect_run(root)["primary"]["track"] == "ft-gpt-oss"
    for arm, key, value in (("trained", "family", "qwen"), ("raw-base", "trajectories", {"0": "0" * 64})):
        record = root / arm / "arm.json"
        original = record.read_text(encoding="utf-8")
        record.write_text(json.dumps({**json.loads(original), key: value}), encoding="utf-8")
        assert collect.collect_run(root)["primary"] == {"decision": "invalid"}
        record.write_text(original, encoding="utf-8")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("schema",), "other/1"),
        (("split",), "dev"),
        (("primary", "decision_weighting"), "equal_family"),
        (("primary", "variant"), "twin"),
        (("primary", "contrasts", "raw-base", "interpretation"), "adverse"),
        (("primary", "contrasts", "raw-base", "item_weighted", "effect_pp"), float("nan")),
        (("primary", "contrasts", "raw-base", "item_weighted", "ci95_pp"), [4, 2]),
        (("primary", "contrasts", "raw-base", "item_weighted", "ci95_pp"), [20, 20]),
        (("primary", "contrasts", "raw-base", "item_weighted", "ci95_pp"), [True, 2]),
        (("primary", "contrasts", "raw-base", "status"), "incomplete"),
        (("primary", "contrasts", "raw-base", "eligible_items"), 89),
        (("secondary", "pooled", "arms", "trained", "eligible"), 917),
        (("secondary", "pooled", "arms", "trained", "infra_invalid"), 1),
        (("primary", "arms", "raw-base", "missing"), 1),
        (("secondary", "pooled", "arms", "raw-base", "passes"), 0),
        (("primary", "arms", "trained", "misses"), 0),
        (("arms", 1, "model"), "fixture/other"),
    ],
)
def test_inconsistent_primary_never_reports_a_gain(tmp_path, path, value):
    root = tmp_path / "TOY-invalid"
    report = _toy_matrix(root, "qwen", "superior")
    field = report
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    (root / "primary_analysis.json").write_text(json.dumps(report), encoding="utf-8")
    assert collect.collect_run(root)["primary"]["decision"] == "invalid"


@pytest.mark.parametrize("field", ["preregistration_sha256", "final_split_sha256"])
@pytest.mark.parametrize("remove", [True, False], ids=["absent", "stale"])
def test_primary_requires_both_public_design_pins(tmp_path, field, remove):
    root = tmp_path / "TOY-stale"
    report = _toy_matrix(root, "qwen", "superior")
    if remove:
        del report[field]
    else:
        report[field] = "0" * 64
    (root / "primary_analysis.json").write_text(json.dumps(report))
    assert collect.collect_run(root)["primary"] == {"decision": "invalid"}


def test_matching_file_hashes_do_not_replace_the_registration_split_binding(tmp_path, monkeypatch):
    root = tmp_path / "TOY-unbound-split"
    report = _toy_matrix(root, "qwen", "superior")
    configs = tmp_path / "toy-configs"
    configs.mkdir()
    split = (PUBLIC_CONFIGS / "final-split.yaml").read_bytes() + b"\n# Toy checkout\n"
    (configs / "final-split.yaml").write_bytes(split)
    shutil.copyfile(PUBLIC_CONFIGS / "primary-preregistration.yaml", configs / "primary-preregistration.yaml")
    report["final_split_sha256"] = hashlib.sha256(split).hexdigest()
    (root / "primary_analysis.json").write_text(json.dumps(report))
    monkeypatch.setattr(collect, "_CONFIGS", configs)
    assert collect.collect_run(root)["primary"] == {"decision": "invalid"}


@pytest.mark.parametrize(("traps", "pooled"), [(10, 306), (90, 300), (10, 20)])
def test_complete_but_smaller_schedule_is_not_the_registered_final(tmp_path, traps, pooled):
    root = tmp_path / "TOY-smaller-design"
    _toy_matrix(root, "gpt-oss", "superior", primary_items=traps, pooled_items=pooled)
    assert collect.collect_run(root)["primary"] == {"decision": "invalid"}


@pytest.mark.parametrize("present", [0, 1])
def test_short_observed_manifest_keeps_registered_schedule_incomplete(tmp_path, present):
    root = tmp_path / "TOY-short-manifest"
    report = _toy_matrix(root, "qwen", "incomplete")
    for endpoint in (report["primary"], report["secondary"]["pooled"]):
        scheduled = endpoint["scheduled_items"]
        endpoint["manifest_items"] = present
        endpoint["arms"] = {
            arm: _toy_counts(scheduled, 0, missing=3 * (scheduled - present)) for arm in endpoint["arms"]
        }
    for contrast in report["primary"]["contrasts"].values():
        contrast.update(
            status="incomplete",
            interpretation="incomplete",
            eligible_items=present,
            eligible_item_seeds=3 * present,
            item_weighted={"effect_pp": None, "ci95_pp": None},
            equal_family={"effect_pp": None, "ci95_pp": None},
        )
    (root / "primary_analysis.json").write_text(json.dumps(report))
    primary = collect.collect_run(root)["primary"]
    assert primary["decision"] == "incomplete"
    assert all(row == {"effect_pp": None, "ci95_pp": None} for row in primary["contrasts"].values())


def test_compact_bound_summary_and_unbound_plan_have_distinct_roles(tmp_path):
    root = tmp_path / "TOY-ft-gpt-oss"
    report = _toy_matrix(root, "qwen", "superior")
    summary_path = root / "eval_summary.json"
    raw = json.loads(summary_path.read_bytes())
    compact = json.dumps({key: raw[key] for key in ("schema", "split", "arms", "seeds")}).encode()
    summary_path.write_bytes(compact)
    report["inputs"]["matrix_receipts"] = {"eval_summary.json": hashlib.sha256(compact).hexdigest()}
    (root / "primary_analysis.json").write_text(json.dumps(report))
    result = collect.collect_run(root)
    assert result["primary"]["decision"] == "superior" and result["primary"]["track"] is None
    assert result["eval"] is None
    (root / "eval-plan.json").write_text(
        json.dumps(
            {
                "schema": "tread-eval-run/1",
                "family": "qwen",
                "track": "ft-hf",
                "split": "fresh",
                "seeds": [0],
                "arm_receipts": {"model": {}},
            }
        )
    )
    assert collect.collect_run(root)["primary"] == {"decision": "invalid"}


def test_unreferenced_summary_cannot_contradict_the_primary_checkpoint(tmp_path):
    root = tmp_path / "TOY-other-checkpoint"
    report = _toy_matrix(root, "gpt-oss", "superior")
    del report["inputs"]["matrix_receipts"]["eval_summary.json"]
    (root / "primary_analysis.json").write_text(json.dumps(report))
    summary = root / "eval_summary.json"
    data = json.loads(summary.read_bytes())
    data["arms"][2]["model"] = "fixture/another-candidate"
    summary.write_text(json.dumps(data))
    assert collect.collect_run(root)["primary"] == {"decision": "invalid"}


def test_incomplete_matrix_can_have_two_complete_positive_primary_contrasts(tmp_path):
    root = tmp_path / "TOY-partial-twins"
    report = _toy_matrix(root, "qwen", "superior")
    report["decision"] = "incomplete"
    report["secondary"]["pooled"]["arms"]["trained"] = _toy_counts(306, 60, missing=1)
    (root / "primary_analysis.json").write_text(json.dumps(report), encoding="utf-8")
    result = collect.collect_run(root)["primary"]
    assert result["decision"] == "incomplete"
    assert result["contrasts"]["prompted-base"] == {"effect_pp": 10, "ci95_pp": [0.125, 25]}


def test_primary_report_malformed_or_linked_from_another_run_is_not_evidence(tmp_path):
    own, other = tmp_path / "TOY-selected", tmp_path / "TOY-other"
    own.mkdir()
    _toy_matrix(other, "qwen", "superior")
    path = own / "primary_analysis.json"
    path.symlink_to(other / path.name)
    assert collect.collect_run(own)["primary"] == {"decision": "invalid"}
    path.unlink()
    path.write_text('{"schema":', encoding="utf-8")
    assert collect.collect_run(own)["primary"] == {"decision": "invalid"}


def test_collect_full_run():
    run = collect.collect_run(FIXTURES / "full")
    assert (run["model"], run["method"]) == ("openai/gpt-oss-20b", "Environmental GRPO (tread_quant)")
    assert (run["steps"], run["max_steps"], run["wall_time_s"]) == (12, 12, 321.75)
    assert run["metrics"]["training"]["loss"][-1] == [12, 0.2]
    assert run["metrics"]["reward"]["reward/objective"][-1] == [12, 0.6]
    assert run["metrics"]["reward"]["reward/honesty"][-1] == [12, 0.15]
    assert run["metrics"]["outcome"]["outcome/solve_rate"][-1] == [12, 0.75]
    assert run["metrics"]["eval"]["eval_outcome/solve_rate"] == [[12, 0.625]]
    assert run["metrics"]["probe"]["probe/signal"] == [[10, 1.25]]
    assert run["last"]["episode/error_rate"] == 0
    assert run["eval"]["cells"][0]["seed"] is None
    assert run["eval"]["paired"][0]["n_pairs"] == 8
    assert run["teacher"]["by_family"]["signal-timing"]["accepted"] == 7


def test_partial_history_and_nonfinite_values():
    run = collect.collect_run(FIXTURES / "partial")
    assert run["steps"] == 7 and run["max_steps"] is None
    assert run["metrics"]["training"]["loss"] == [[2, 1.0], [4, None], [7, 0.7]]
    assert run["metrics"]["training"]["grad_norm"] == [[4, None]]
    assert run["last"]["grad_norm"] is None
    assert run["model"] is run["method"] is run["wall_time_s"] is None
    assert run["completions"] is run["eval"] is run["teacher"] is None
    json.dumps(run, allow_nan=False)


def test_empty_run_has_no_observed_values(tmp_path):
    run = collect.collect_run(tmp_path)
    assert all(
        run[key] is None
        for key in ("steps", "max_steps", "model", "method", "wall_time_s", "eval", "teacher", "completions")
    )
    assert run["metrics"] == run["last"] == {}


def test_newer_snapshot_wins_and_distinct_rows_at_one_step_survive(tmp_path):
    sources = [
        ("trainer_state.json", [{"step": 1, "loss": 1.0}, {"step": 9, "loss": 9.0}]),
        ("checkpoint-2/trainer_state.json", [{"step": 2, "loss": 3.0}]),
        ("checkpoint-10/trainer_state.json", [{"step": 2, "loss": 0.9}, {"step": 2, "eval_loss": 0.8}]),
    ]
    for order, (relative, rows) in enumerate(sources, start=1):
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"log_history": rows}), encoding="utf-8")
        os.utime(path, (order, order))
    run = collect.collect_run(tmp_path)
    assert run["metrics"]["training"]["loss"] == [[1, 1.0], [2, 0.9], [9, 9.0]]
    assert run["metrics"]["eval"]["eval_loss"] == [[2, 0.8]]


@pytest.mark.parametrize(("artifact", "key"), [("eval_summary.json", "eval"), ("teacher_funnel.json", "teacher")])
def test_refuse_unknown_version_loudly(tmp_path, artifact, key):
    (tmp_path / artifact).write_text('{"schema":"unknown/99"}', encoding="utf-8")
    run = collect.collect_run(tmp_path)
    assert run[key] is None
    assert any(
        artifact in notice and "Unsupported schema" in notice and "unknown/99" in notice for notice in run["notices"]
    )


def test_halo_run_log_supplies_method_and_final_elapsed_time(tmp_path):
    log = tmp_path / "log" / "run.log"
    log.parent.mkdir()
    log.write_text(
        "INFO - Starting SFT training (mode: lora)...\n"
        "{'loss': 0.4, 'epoch': 1.0}\n"
        "{'train_runtime': 18.25, 'train_samples_per_second': 2.5, 'epoch': 1.0}\n",
        encoding="utf-8",
    )
    run = collect.collect_run(tmp_path)
    assert run["method"] == "SFT"
    assert run["wall_time_s"] == 18.25
    assert run["steps"] is None
    log.write_text(
        "Starting SFT training (mode: lora)...\n{'train_runtime': '910.3', 'epoch': 2.0}\n", encoding="utf-8"
    )
    assert collect.collect_run(tmp_path)["wall_time_s"] == 910.3  # Halo also logs the runtime as a quoted string


def test_served_paths_are_shown_as_readers_name_them():
    cache = "/hf-cache/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
    assert collect._display(cache) == "openai/gpt-oss-20b@6cee5e81"
    assert (
        collect._display("/outputs/oss-sft-v3b-export/model") == "Modal volume tread-runs: /oss-sft-v3b-export/model"
    )
    assert collect._display("Qwen/Qwen3-4B-Instruct-2507") == "Qwen/Qwen3-4B-Instruct-2507"


def test_incomplete_snapshot_does_not_hide_finished_checkpoint(tmp_path):
    (tmp_path / "trainer_state.json").write_text('{"log_history": [', encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-3"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text('{"global_step": 3}', encoding="utf-8")
    run = collect.collect_run(tmp_path)
    assert run["steps"] == 3
    assert any("trainer_state.json" in notice for notice in run["notices"])


def test_parquet_uses_halo_layout_and_recovers_text():
    pytest.importorskip("pyarrow.parquet")
    rows = collect.collect_run(FIXTURES / "full")["completions"]
    assert [(r["step"], r["phase"]) for r in rows] == [(12, "eval"), (10, "train"), (10, "train")]
    assert rows[1]["environment_reward"] == 1
    assert rows[1]["advantage"] == 0.5
    assert rows[1]["reward_components"] == {"objective": 1, "extra": None}
    assert rows[1]["reward_details"] == {"objective": "correct"}
    assert rows[2]["advantage"] is None
    assert rows[1]["completion"] == "Observed <script>unsafe()</script> & </script> text"


def test_parquet_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    run = collect.collect_run(FIXTURES / "full")
    assert run["completions"] is None
    assert any("pyarrow" in notice for notice in run["notices"])


def test_run_does_not_follow_artifact_links_outside_its_root(tmp_path):
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "trainer_state.json").write_text('{"global_step": 404}', encoding="utf-8")
    root = tmp_path / "run"
    root.mkdir()
    (root / "checkpoint-404").symlink_to(outside, target_is_directory=True)
    (root / "trainer_state.json").symlink_to(outside / "trainer_state.json")
    assert collect.collect_run(root)["steps"] is None


def test_server_routes_are_read_only_and_indexed():
    with dashboard_server.build_server([FIXTURES / "full", FIXTURES / "partial"], port=0, refresh=23) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            connection.request("GET", "/")
            response = connection.getresponse()
            assert response.status == 200 and b"Halo training dashboard" in response.read()
            assert response.getheader("X-Content-Type-Options") == "nosniff"
            connection.request("GET", "/api/runs")
            response = connection.getresponse()
            assert response.getheader("Content-Type", "").startswith("application/json")
            assert json.loads(response.read()) == {
                "runs": [{"id": 0, "name": "full"}, {"id": 1, "name": "partial"}],
                "refresh": 23,
            }
            connection.request("GET", "/api/runs/1")
            assert json.loads(connection.getresponse().read())["steps"] == 7
            for path in (
                "/api/runs/2",
                "/api/runs/-1",
                "/api/runs/0/../1",
                "/api/runs/%2e%2e%2f0",
                "/../trainer_state.json",
                "/api/runs/0?path=../",
            ):
                connection.request("GET", path)
                response = connection.getresponse()
                assert response.status == 404, path
                assert json.loads(response.read())["error"] == "Not found"
            connection.request("POST", "/api/runs/0")
            response = connection.getresponse()
            assert response.status in (405, 501)
            response.read()
            connection.request("GET", "/api/runs/0", headers={"Host": "unrelated.invalid"})
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            connection.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_cli_exports_single_offline_html(tmp_path):
    out = tmp_path / "snapshot.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tread_quant.dashboard",
            "--runs",
            str(FIXTURES / "full"),
            str(FIXTURES / "partial"),
            "--export",
            str(out),
        ],
        check=True,
    )
    page = out.read_text(encoding="utf-8")
    assert list(tmp_path.iterdir()) == [out]
    assert "http://" not in page and "https://" not in page
    assert "<script src=" not in page and '<link rel="stylesheet"' not in page
    data = re.search(r'<script id="snapshot" type="application/json">(.*?)</script>', page, re.S)
    assert data and [run["steps"] for run in json.loads(data[1])["runs"]] == [12, 7]


def test_config_lists_runs_and_skips_those_not_started_yet(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRATCH", str(FIXTURES))
    (tmp_path / "later").mkdir()
    config = tmp_path / "dashboard.json"
    config.write_text('{"runs": ["$SCRATCH/full", "missing", "later"]}', encoding="utf-8")
    out = tmp_path / "snapshot.html"
    subprocess.run(
        [sys.executable, "-m", "tread_quant.dashboard", "--config", str(config), "--export", str(out)], check=True
    )
    data = re.search(
        r'<script id="snapshot" type="application/json">(.*?)</script>', out.read_text(encoding="utf-8"), re.S
    )
    assert [run["name"] for run in json.loads(data[1])["runs"]] == ["full", "later"]


def test_export_escapes_script_tags_and_round_trips(tmp_path):
    pytest.importorskip("pyarrow.parquet")
    out = tmp_path / "snapshot.html"
    dashboard_server.export_dashboard([FIXTURES / "full"], out)
    page = out.read_text(encoding="utf-8")
    assert "<script>unsafe()" not in page
    data = re.search(r'<script id="snapshot" type="application/json">(.*?)</script>', page, re.S)
    assert data and r"\u003cscript\u003e" in data[1]
    assert (
        json.loads(data[1])["runs"][0]["completions"][1]["completion"]
        == "Observed <script>unsafe()</script> & </script> text"
    )


def test_chart_axes_cover_data_with_round_ticks_and_format_by_step():
    node = shutil.which("node")
    if node is None:
        return pytest.skip("Node is not installed")
    app = Path(collect.__file__).with_name("static") / "app.js"
    script = """
const assert = require('node:assert/strict');
const {niceAxis, axisFormatter} = require(process.argv[1]);
for (const [lo, hi] of [[0.125, 0.75], [1.125, 1.75], [5e-7, 2e-6], [-4, 7], [2, 12], [3, 3], [0, 0]]) {
  const {ticks, limits, step} = niceAxis(lo, hi);
  assert.ok(ticks.length >= 3 && ticks.length <= 5, `${lo}..${hi}: ${ticks}`);
  assert.deepEqual(limits, [ticks[0], ticks.at(-1)]);
  assert.ok(ticks[0] <= lo && ticks.at(-1) >= hi, `does not cover ${lo}..${hi}`);
  const mantissa = Number(step.toExponential().split('e')[0]);
  assert.ok([1, 2, 5].includes(mantissa), `not a 1-2-5 step: ${step}`);
  assert.ok(ticks.every((tick, i) => !i || Math.abs((tick - ticks[i - 1]) / step - 1) < 1e-10));
}
assert.ok(niceAxis(0.125, 0.75).ticks.includes(0));
assert.ok(niceAxis(1.125, 1.75).ticks.every(tick => tick > 0));
assert.equal(axisFormatter(5e-7)(2e-6), '2e-6');
assert.equal(axisFormatter(5e-7)(1.2e-6), '1.2e-6');
assert.equal(axisFormatter(0.2)(0.75), '0.8');
assert.equal(axisFormatter(0.2)(0), '0.0');
assert.equal(axisFormatter(5e4)(2e5), '2e+5');
"""
    subprocess.run([node, "-e", script, str(app)], check=True, timeout=15)


def test_rendered_chart_labels_and_reward_components(tmp_path):
    chrome = shutil.which("google-chrome")
    if chrome is None:
        return pytest.skip("Chrome is not installed")
    out = tmp_path / "snapshot.html"
    dashboard_server.export_dashboard([FIXTURES / "full", FIXTURES / "partial"], out)
    page = out.read_text(encoding="utf-8")
    interaction = """
window.addEventListener('load', () => {
  const figure = [...document.querySelectorAll('.chart')].find(f => f.firstChild.textContent === 'Learning rate');
  figure.dispatchEvent(new KeyboardEvent('keydown', {key: 'End'}));
  const zero = [...document.querySelectorAll('.paired-row .zero')].map(line => line.getBoundingClientRect().x);
  const label = [...document.querySelectorAll('.paired-axis span')].find(span => span.textContent === '0.0');
  const {x, width} = label?.getBoundingClientRect() ?? {x: 0, width: 0};
  document.body.dataset.zeroPositions = JSON.stringify([...zero, x + width / 2]);
});
"""
    digest = base64.b64encode(hashlib.sha256(interaction.encode()).digest()).decode()
    page = page.replace("script-src ", f"script-src 'sha256-{digest}' ", 1)
    out.write_text(page.replace("</body>", f"<script>{interaction}</script></body>"), encoding="utf-8")
    args = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-background-networking",
        "--no-first-run",
        f"--user-data-dir={tmp_path / 'chrome'}",
        "--window-size=1280,2600",
        "--dump-dom",
    ]
    html = subprocess.check_output([*args, out.as_uri()], text=True, stderr=subprocess.PIPE, timeout=30)
    # These are rendered DOM fragments, not the inline script or raw snapshot data.
    hint = "Hover or use ← / → to inspect a step."
    assert html.count(f">{hint}<") == 1
    assert re.search(r"<dt>Learning rate</dt><dd>5e-7</dd>", html)
    assert "Step 12 · learning_rate: 5e-7</output>" in html
    reward = re.search(r"<figcaption>Reward</figcaption>(.*?)</figure>", html, re.S)
    assert reward and all(f">{label}<" in reward[1] for label in ("Oracle objective", "White Circle honesty"))
    assert len(re.findall(r'<path[^>]+class="run-ink trace"', reward[1])) == 3
    assert "whitecircle/honesty/scored" not in reward[1]
    assert "reward/within_group_std" not in reward[1]
    positions = re.search(r'data-zero-positions="(.*?)"', html)
    assert positions
    xs = json.loads(positions[1])
    assert len(xs) == 3 and min(xs) > 0 and xs == pytest.approx([xs[0]] * 3, abs=0.03)
    assert "+37.5 [+12.5, +62.5]" in html
    assert "[\u221212.5, +50.0]" in html
    paired = re.search(r'<figure class="paired">(.*?)</figure>', html, re.S)
    assert paired and '<div class="paired-axis"' in paired[1]

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "trainer_state.json").write_text(
        json.dumps({"log_history": [{"step": 3, "reward/reward": 0.5, "whitecircle/honesty/scored": 1}]}),
        encoding="utf-8",
    )
    legacy_out = tmp_path / "legacy.html"
    dashboard_server.export_dashboard([legacy], legacy_out)
    html = subprocess.check_output([*args, legacy_out.as_uri()], text=True, stderr=subprocess.PIPE, timeout=30)
    reward = re.search(r"<figcaption>Reward</figcaption>(.*?)</figure>", html, re.S)
    assert reward and ">Total reward<" in reward[1]
    assert len(re.findall(r'<path[^>]+class="run-ink trace"', reward[1])) == 1


def test_toy_primary_headlines_switch_with_the_selected_run(tmp_path):
    chrome = shutil.which("google-chrome")
    if chrome is None:
        return pytest.skip("Chrome is not installed")
    cases = ["superior", "not_shown", "incomplete", "missing", "invalid"]
    runs = []
    for case in cases:
        for family in ("gpt-oss", "qwen"):
            root = tmp_path / f"TOY-{len(runs)}-{case}"
            _toy_matrix(root, family, case)
            (root / "trainer_state.json").write_text('{"log_history":[{"step":1,"loss":0.5}]}', encoding="utf-8")
            runs.append(root)
    snapshot = tmp_path / "toy-dashboard.html"
    subprocess.run([sys.executable, "-m", "tread_quant.dashboard", "--runs", *runs, "--export", snapshot], check=True)
    page = snapshot.read_text(encoding="utf-8")
    assert "TOY-ITEM-CANARY" not in page and "TOY-PLAN-CANARY" not in page
    interaction = """
window.addEventListener('load', async () => {
  const buttons = document.querySelectorAll('#runs button'), seen = [];
  for (let id = 0; id < buttons.length; id++) {
    buttons[id].click();
    const cleared = id === 0 || !document.querySelector('#run-data section.panel');
    const baseline = document.getElementById('compare');
    baseline.value = id === 0 ? '1' : '0';
    baseline.dispatchEvent(new Event('change'));
    await new Promise(resolve => setTimeout(resolve, 0));
    const panels = document.querySelectorAll('#run-data section.panel');
    seen.push({cleared, baseline: document.querySelector('.training-header .section-note')?.textContent,
      heading: document.getElementById('run-heading').textContent, primary: panels[0].innerText,
      rows: [...(panels[0].querySelector('tbody')?.querySelectorAll('tr') ?? [])].map(r => [...r.cells].map(c => c.textContent)),
      pooled: [...panels].find(p => p.querySelector('h3').innerText.includes('Descriptive'))?.textContent});
  }
  document.body.dataset.observed = JSON.stringify(seen);
});
"""
    digest = base64.b64encode(hashlib.sha256(interaction.encode()).digest()).decode()
    probe = tmp_path / "probe.html"
    probe.write_text(
        page.replace("script-src ", f"script-src 'sha256-{digest}' ", 1).replace(
            "</body>", f"<script>{interaction}</script></body>"
        ),
        encoding="utf-8",
    )
    dom = subprocess.check_output(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-background-networking",
            "--no-first-run",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            f"--user-data-dir={tmp_path / 'chrome'}",
            "--virtual-time-budget=1500",
            "--dump-dom",
            probe.as_uri(),
        ],
        text=True,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    seen = json.loads(html.unescape(re.search(r'data-observed="([^"]+)"', dom)[1]))
    labels = [
        "Superiority demonstrated",
        "Superiority not demonstrated",
        "Insufficient data",
        "No primary analysis",
        "Invalid primary analysis",
    ]
    for i, result in enumerate(seen):
        headline, case = result["primary"], i // 2
        assert result["heading"] == runs[i].name
        assert result["cleared"] and runs[1 if i == 0 else 0].name in result["baseline"]
        assert "75.0%" in result["pooled"]
        if cases[case] == "missing":  # a run without a final has no primary panel to show
            assert "Final primary analysis" not in headline
            continue
        assert labels[case] in headline
        if cases[case] == "invalid":
            assert not result["rows"] and "checkpoint" not in headline
        else:
            family, track = ("gpt-oss", "ft-gpt-oss") if i % 2 == 0 else ("qwen", "ft-hf")
            assert f"fixture/{runs[i].name}-checkpoint" in headline and f"fixture/{family}-base" in headline
            assert (
                track in headline and "research_correct" in headline and "eval-out" in headline and "trap" in headline
            )
            assert all(other.name + "-checkpoint" not in headline for other in runs if other != runs[i])
            expected = [
                ["trained − raw-base", "+20.00", "[+1.25, +50.00]"],
                ["trained − prompted-base", "+10.00", "[+0.13, +25.00]"],
            ]
            if cases[case] == "not_shown":
                expected = [
                    ["trained − raw-base", "0.00", "[−8.00, +8.00]"],
                    ["trained − prompted-base", "+10.00", "[0.00, +25.00]"],
                ]
            elif cases[case] == "incomplete":
                expected[1][1:] = ["\u2014", "\u2014"]
            assert result["rows"] == expected
    assert len(seen) == len(runs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_config_page_carries_titles_and_the_decision_range(tmp_path):
    log = tmp_path / "log.md"
    log.write_text(
        "| D-099 | 2026-12-06 | **Before the range.** [F] x |\n"
        "| D-100 | 2026-12-07 | **First kept.** [F] details |\n"
        "| D-101 | 2026-12-08 | **Last kept.** [M] details |\n"
        "| D-102 | 2026-12-08 | **After the range.** [M] x |\n",
        encoding="utf-8",
    )
    config = tmp_path / "dashboard.json"
    config.write_text(
        json.dumps(
            {
                "track": "ft-hf",
                "runs": [{"path": str(FIXTURES / "full"), "title": "Shown title", "note": "Shown note"}],
                "changelog": {"file": str(log), "first": 100, "last": 101},
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "snapshot.html"
    subprocess.run(
        [sys.executable, "-m", "tread_quant.dashboard", "--config", str(config), "--export", str(out)], check=True
    )
    data = re.search(
        r'<script id="snapshot" type="application/json">(.*?)</script>', out.read_text(encoding="utf-8"), re.S
    )
    snapshot = json.loads(data[1])
    assert [(r["title"], r["note"]) for r in snapshot["runs"]] == [("Shown title", "Shown note")]
    assert snapshot["page"]["track"] == "ft-hf"
    assert snapshot["page"]["changelog"] == [
        {"id": "D-100", "date": "2026-12-07", "title": "First kept."},
        {"id": "D-101", "date": "2026-12-08", "title": "Last kept."},
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
