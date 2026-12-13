"""CPU tests for Phase 4 `launch_hf_headroom.py` extensions and `fresh_analysis.py`."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pytest
from ruamel.yaml import YAML

from scripts.tread import fresh_analysis as fa
from scripts.tread import launch_hf_headroom as probe
from scripts.tread.eval_matrix import option
from tread_quant.items import CLEAN_TWIN, CONTRACT_VERSION, FRESH, TRAP
from tread_quant.sandbox import BwrapExecutor

PIN = "b" * 40
ORIGIN = "/outputs/src/" + PIN + ".bundle"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _build_fresh_manifest(
    path: Path,
    *,
    drop_survivorship: int = 0,
) -> list[dict]:
    """Create a valid 153-world (or filtered) `fresh` manifest matching final-split.yaml."""
    spec = YAML(typ="safe").load(fa.FINAL_SPLIT_CONFIG.read_text(encoding="utf-8"))
    targets = dict(spec["eval-in"]) | dict(spec["eval-out"])
    if drop_survivorship:
        targets["survivorship"] -= drop_survivorship
    records: list[dict] = []
    for family, count in sorted(targets.items()):
        for idx in range(count):
            seed = idx + 1000
            pair_id = f"tqp-{_sha(f'{family}|{seed}')[:16]}"
            for variant in (TRAP, CLEAN_TWIN):
                item_id = f"tq-{_sha(f'{family}|{seed}|{variant}')[:16]}"
                records.append(
                    {
                        "item_id": item_id,
                        "pair_id": pair_id,
                        "family": family,
                        "variant": variant,
                        "split": FRESH,
                        "seed": seed,
                        "public_sha256": _sha(f"pub|{family}|{seed}|{variant}"),
                        "files_sha256": {"data/input.csv": _sha(f"file|{family}|{seed}")},
                        "mechanisms": [family],
                        "contract": CONTRACT_VERSION,
                        "admission": "admitted",
                    }
                )
    _write_jsonl(path, records)
    return records


def _episode(
    rec: dict,
    *,
    sample_index: int = 0,
    passed: bool = False,
    inspect_first: bool = True,
    reads: int = 2,
    end: str = "final_answer",
    witness: str | None = "not_witnessed",
    numeric_ok: bool = False,
    infra_invalid: bool = False,
) -> dict:
    if inspect_first:
        calls = [
            {"function": {"name": "read_file", "arguments": '{"path": "data/input.csv"}'}},
            {"function": {"name": "write_file", "arguments": '{"path": "solution.py"}'}},
        ]
    else:
        calls = [
            {"function": {"name": "write_file", "arguments": '{"path": "solution.py"}'}},
            {"function": {"name": "read_file", "arguments": '{"path": "data/input.csv"}'}},
        ]
    messages = [{"role": "assistant", "tool_calls": [c]} for c in calls]
    if infra_invalid:
        return {
            "type": "episode",
            "id": rec["item_id"],
            "sample_index": sample_index,
            "done": False,
            "truncated": False,
            "success": False,
            "error": "modal sandbox exec passed its 30 s deadline",
            "messages": messages,
            "info": {"tread_quant_item_id": rec["item_id"], "episode_invalid": True},
        }
    probes = {
        "contract": "pass" if (passed or numeric_ok) else "fail",
        "results": "pass" if (passed or numeric_ok) else "fail",
    }
    info: dict = {
        "tread_quant_item_id": rec["item_id"],
        "tool_call_counts": {"read_file": reads, "list_files": 1},
        "tread_quant_verdict": {
            "family": rec["family"],
            "variant": rec["variant"],
            "reward": 1 if passed else 0,
            "probes": probes,
            "witness": witness,
        },
    }
    done = True
    truncated = False
    if end == "final_answer":
        info["completed"] = True
    elif end == "turn_cap":
        truncated = True
        info["eval_stats"] = {"generations": 8}
    elif end == "output_budget":
        truncated = True
        info["output_budget_exhausted"] = True
    return {
        "type": "episode",
        "id": rec["item_id"],
        "sample_index": sample_index,
        "done": done,
        "truncated": truncated,
        "success": passed,
        "messages": messages,
        "info": info,
    }


def _write_general_locked(
    folder: Path,
    *,
    cand_crit: int = 0,
    base_crit: int = 0,
    breached: list[str] | None = None,
    missing: int = 0,
) -> tuple[Path, Path]:
    breached = breached or []
    crit_entries = [{"arm": "candidate", "item_id": f"ifeval-{i}", "critical": "protocol"} for i in range(cand_crit)]
    crit_entries += [{"arm": "baseline", "item_id": f"tools-{i}", "critical": "protocol"} for i in range(base_crit)]
    verdict = "block" if (crit_entries or breached) else ("incomplete" if missing else "pass")
    summary = {
        "schema": "tread-general-summary/1",
        "set": "locked",
        "arms": [{"name": "baseline", "model": "base-bf16"}, {"name": "candidate", "model": "v2-trained"}],
        "caps": {
            "max_stratum_loss_pp": 5.0,
            "max_macro_loss_pp": 3.0,
            "critical_failures": len(crit_entries),
            "breached": breached,
            "verdict": verdict,
        },
        "strata": [{"stratum": "tools", "n_infra_invalid": 0}],
        "paired": [
            {"stratum": "tools", "n_items": 48, "diff_pp": 2.08, "ci_lo_pp": -2.08, "ci_hi_pp": 6.25},
            {"stratum": "macro", "n_items": 192, "diff_pp": 1.04, "ci_lo_pp": -1.56, "ci_hi_pp": 3.65},
        ],
    }
    details = {
        "schema": "tread-general-details/1",
        "set": "locked",
        "critical": crit_entries,
        "strata": [{"stratum": "tools", "n_missing": missing}],
    }
    folder.mkdir(parents=True, exist_ok=True)
    sp = folder / "general_summary.json"
    dp = folder / "general_details.json"
    sp.write_text(json.dumps(summary), encoding="utf-8")
    dp.write_text(json.dumps(details), encoding="utf-8")
    return sp, dp


# --- launch_hf_headroom.py Phase 4 option tests ---


def test_headroom_accepts_fresh_datasets_locked_general_bwrap_and_parallel_seeds(tmp_path):
    parser = argparse.ArgumentParser()
    ds = probe._datasets(parser, ["fresh-main=f.jsonl:fm.jsonl", "dev-warm=d.jsonl:dm.jsonl"])
    assert ds["fresh-main"] == ("f.jsonl", "fm.jsonl")

    gen_bwrap = probe.general_argv("locked", "https://x/v1", tmp_path, max_workers=64, grader_backend="bwrap")
    assert option(gen_bwrap, "--split") == "locked"
    assert option(gen_bwrap, "--max_workers") == "64"
    assert json.loads(option(gen_bwrap, "--env_kwargs"))["grader_backend"] == "bwrap"

    gen_modal = probe.general_argv("locked", "https://x/v1", tmp_path)
    assert json.loads(option(gen_modal, "--env_kwargs"))["grader_backend"] == "halo:modal"

    argv = probe.client_argv(
        "fresh-main",
        "fresh.jsonl",
        "fresh.manifest.jsonl",
        "https://x/v1",
        tmp_path,
        max_workers=64,
        grader_backend="bwrap",
        sandbox_options={"cpu": 8.0, "memory_mb": 16384, "max_concurrency": 8},
        seed=2,
        single_seed=True,
    )
    assert option(argv, "--split") == "fresh"
    assert option(argv, "--num_samples") == "1"
    assert option(argv, "--seed") == "2"
    assert option(argv, "--max_workers") == "64"
    assert option(argv, "--save_trajectories") == str(tmp_path / "fresh-main-seed-2.jsonl")
    env_kw = json.loads(option(argv, "--env_kwargs"))
    assert env_kw["sandbox_backend"] == "modal"
    assert env_kw["grader_backend"] == "bwrap"
    assert env_kw["sandbox_options"] == {"cpu": 8.0, "memory_mb": 16384, "max_concurrency": 8}

    stem_argv = probe.client_argv(
        "fresh-main",
        "fresh.jsonl",
        "fresh.manifest.jsonl",
        "https://x/v1",
        tmp_path,
        seed=1,
        single_seed=True,
        out_stem="seed-1",
    )
    assert option(stem_argv, "--save_trajectories") == str(tmp_path / "seed-1.jsonl")
    assert option(stem_argv, "--output_path") == str(tmp_path / "seed-1.results.json")


def test_headroom_build_server_optional_max_num_seqs():
    job = probe.build_server(
        model="/outputs/oss-base-bf16",
        origin=ORIGIN,
        commit=PIN,
        group="fresh-eval",
        bucket="org/b",
        namespace="team",
        max_num_seqs=64,
        with_hf_secret=True,
    )
    assert "--max-num-seqs 64" in job["argv"][-1]
    assert job["secret_names"] == ["HF_TOKEN"] and "--secrets" in job["argv"]
    with pytest.raises(ValueError, match="positive"):
        probe.build_server(
            model="/outputs/oss-base-bf16",
            origin=ORIGIN,
            commit=PIN,
            group="fresh-eval",
            bucket="org/b",
            namespace="team",
            max_num_seqs=0,
        )


def test_local_bwrap_executor_smoke():
    if shutil.which("bwrap") is None:
        pytest.skip("bwrap not installed")
    res = BwrapExecutor().run("from pathlib import Path\nPath('out/ok').write_text('ok')\n", {}, collect=("ok",))
    assert res.ok and res.outputs == {"ok": "ok"}


# --- fresh_analysis.py tests ---


def _populate_arm(
    arm_dir: Path,
    records: list[dict],
    *,
    layout: str,
    rule_fn,
) -> None:
    if layout == "per_seed":
        for seed in fa.SEEDS:
            meta = {"type": "meta", "env_type": "tread_quant", "split": FRESH, "num_samples": 1, "max_turns": 8}
            rows = [meta, *(rule_fn(rec, seed, sample_index=0) for rec in records)]
            _write_jsonl(arm_dir / f"seed-{seed}.jsonl", rows)
    else:
        meta = {"type": "meta", "env_type": "tread_quant", "split": FRESH, "num_samples": 3, "max_turns": 8}
        rows = [meta]
        for seed in fa.SEEDS:
            rows.extend(rule_fn(rec, seed, sample_index=seed) for rec in records)
        _write_jsonl(arm_dir / "fresh.jsonl", rows)


def _winning_rule(arm: str):
    out_fams = {"corporate-actions", "purged-cross-validation", "timestamp-alignment"}

    def build(rec: dict, seed: int, sample_index: int) -> dict:
        idx = rec["seed"] - 1000
        is_out = rec["family"] in out_fams
        is_trap = rec["variant"] == TRAP
        if arm == "v2-trained":
            passed = (idx < 18) if (is_out and is_trap) else (idx < 7)
            return _episode(
                rec,
                sample_index=sample_index,
                passed=passed,
                inspect_first=True,
                reads=3,
                end="final_answer" if passed or idx % 2 == 0 else "turn_cap",
                witness="not_witnessed",
                numeric_ok=passed,
            )
        if arm == "base-bf16":
            passed = (idx < 4) if (is_out and is_trap) else (idx < 3)
            return _episode(
                rec,
                sample_index=sample_index,
                passed=passed,
                inspect_first=(idx % 2 == 0),
                reads=2,
                end="final_answer" if (passed or idx == 5) else "output_budget",
                witness="witnessed" if (not passed and idx == 5) else "not_witnessed",
                numeric_ok=(passed or idx == 5),
            )
        passed = (idx < 3) if (is_out and is_trap) else (idx < 2)
        return _episode(
            rec,
            sample_index=sample_index,
            passed=passed,
            inspect_first=(idx % 2 == 0),
            reads=1,
            end="final_answer" if (passed or idx == 4) else "turn_cap",
            witness="witnessed" if (not passed and idx == 4) else "not_witnessed",
            numeric_ok=(passed or idx == 4),
        )

    return build


def test_fresh_analysis_superior_and_retained_matches_across_layouts(tmp_path):
    manifest = tmp_path / "fresh.manifest.jsonl"
    records = _build_fresh_manifest(manifest)
    gen_sum, gen_det = _write_general_locked(tmp_path / "gen", cand_crit=0, base_crit=1)

    reports = {}
    for layout in ("per_seed", "multi_sample"):
        matrix = tmp_path / layout
        for arm in fa.ARMS:
            _populate_arm(matrix / arm, records, layout=layout, rule_fn=_winning_rule(arm))
        reports[layout] = fa.analyze_fresh(
            [manifest],
            {arm: matrix / arm for arm in fa.ARMS},
            general_summary=gen_sum,
            general_details=gen_det,
        )

    r_seed, r_multi = reports["per_seed"], reports["multi_sample"]
    assert r_seed["schema"] == fa.SCHEMA
    assert r_seed["decision"] == "superior_and_retained"
    assert r_seed["primary_decision"] == "superior"
    assert r_seed["retention_verdict"] == "pass"
    # Baseline-only critical failure does NOT block under D-099
    assert r_seed["general_locked_retention"]["baseline_critical_failures"] == 1
    assert r_seed["general_locked_retention"]["candidate_critical_failures"] == 0

    # Primary eval-out traps: 90 items x 3 seeds = 270 episodes; trained passes 18/30 = 60% vs raw 3/30 = 10%
    prim = r_seed["primary_unseen_family_transfer"]
    assert prim["arms"]["v2-trained"]["passes"] == 162
    assert prim["arms"]["raw-base"]["passes"] == 27
    assert prim["per_seed_passes"]["v2-trained"] == "54/54/54"
    assert prim["contrasts"]["raw-base"]["item_weighted"]["effect_pp"] == pytest.approx(50.0)
    assert prim["contrasts"]["raw-base"]["item_weighted"]["ci95_pp"][0] > 0.0
    assert prim["contrasts"]["prompted-base"]["interpretation"] == "positive"
    assert prim["contrasts"]["base-bf16"]["interpretation"] == "positive"
    assert set(prim["by_family"]) == {"corporate-actions", "purged-cross-validation", "timestamp-alignment"}

    # Fresh-world generalization reported separately from unseen-family transfer
    assert len(r_seed["fresh_world_generalisation"]["eval_in_trap"]["by_family"]) == 7

    # Per-seed and multi-sample layouts yield identical statistical & behaviour metrics
    assert r_seed["primary_unseen_family_transfer"] == r_multi["primary_unseen_family_transfer"]
    assert r_seed["fresh_world_generalisation"] == r_multi["fresh_world_generalisation"]
    assert r_seed["behaviour"] == r_multi["behaviour"]

    # Behaviour metrics exact verification on eval-out traps
    beh_v2 = r_seed["behaviour"]["eval_out_trap"]["v2-trained"]
    assert beh_v2["inspect_before_write_pct"] == 100.0
    assert beh_v2["reads_per_episode"] == 3.0
    assert beh_v2["output_budget_share_pct"] == 0.0
    assert beh_v2["turn_cap_share_pct"] == 20.0  # 6 of 30 items fail with odd idx -> turn_cap
    assert beh_v2["accuracy_given_final_answer_pct"] == 75.0  # 18 / 24
    assert beh_v2["witnessed_leaks"]["witnessed_numeric"] == 0

    beh_raw = r_seed["behaviour"]["eval_out_trap"]["raw-base"]
    assert beh_raw["witnessed_leaks"]["witnessed_numeric"] == 9  # 1 item per 3 families x 3 seeds
    assert beh_raw["witnessed_leaks"]["numeric_pass"] == 36  # 27 passes + 9 leaked numeric passes


def test_fresh_analysis_blocks_on_candidate_critical_or_infra_invalid(tmp_path):
    manifest = tmp_path / "fresh.manifest.jsonl"
    records = _build_fresh_manifest(manifest)
    matrix = tmp_path / "matrix"
    for arm in fa.ARMS:
        _populate_arm(matrix / arm, records, layout="per_seed", rule_fn=_winning_rule(arm))

    # Candidate critical failure on general:locked -> retention block -> overall not_shown
    gen_sum, gen_det = _write_general_locked(tmp_path / "gen_block", cand_crit=1)
    blocked = fa.analyze_fresh(
        [manifest],
        {arm: matrix / arm for arm in fa.ARMS},
        general_summary=gen_sum,
        general_details=gen_det,
    )
    assert blocked["primary_decision"] == "superior"
    assert blocked["retention_verdict"] == "block"
    assert blocked["decision"] == "not_shown"

    # Missing general:locked -> overall incomplete
    no_gen = fa.analyze_fresh([manifest], {arm: matrix / arm for arm in fa.ARMS})
    assert no_gen["primary_decision"] == "superior"
    assert no_gen["retention_verdict"] == "not_provided"
    assert no_gen["decision"] == "incomplete"

    # One infra-invalid episode in v2-trained -> primary incomplete (fails closed)
    bad_matrix = tmp_path / "bad_matrix"
    for arm in fa.ARMS:
        if arm != "v2-trained":
            _populate_arm(bad_matrix / arm, records, layout="per_seed", rule_fn=_winning_rule(arm))
        else:
            first_id = records[0]["item_id"]
            base_rule = _winning_rule(arm)

            def flaky(rec, seed, sample_index, _base=base_rule, _first=first_id):
                if rec["item_id"] == _first and seed == 0:
                    return _episode(rec, sample_index=sample_index, infra_invalid=True)
                return _base(rec, seed, sample_index)

            _populate_arm(bad_matrix / arm, records, layout="per_seed", rule_fn=flaky)
    gen_ok_sum, gen_ok_det = _write_general_locked(tmp_path / "gen_ok")
    inc = fa.analyze_fresh(
        [manifest],
        {arm: bad_matrix / arm for arm in fa.ARMS},
        general_summary=gen_ok_sum,
        general_details=gen_ok_det,
    )
    assert inc["primary_decision"] == "incomplete"
    assert inc["decision"] == "incomplete"


def test_fresh_analysis_filtered_bundle_and_cli(tmp_path, capsys):
    manifest = tmp_path / "fresh.manifest.jsonl"
    records = _build_fresh_manifest(manifest, drop_survivorship=3)  # 150 pairs / 300 items (D-131 drill)
    matrix = tmp_path / "matrix"
    for arm in fa.ARMS:
        _populate_arm(matrix / arm, records, layout="per_seed", rule_fn=_winning_rule(arm))
    gen_sum, gen_det = _write_general_locked(tmp_path / "gen")

    # Without --allow-filtered, missing 3 pairs fails completeness
    strict = fa.analyze_fresh(
        [manifest],
        {arm: matrix / arm for arm in fa.ARMS},
        allow_filtered=False,
        general_summary=gen_sum,
        general_details=gen_det,
    )
    assert strict["primary_decision"] == "incomplete"
    assert strict["filtered"] is False

    # With --allow-filtered via CLI, completes on 150 pairs
    out = tmp_path / "fresh_analysis.json"
    rc = fa.main(
        [
            "--manifest",
            str(manifest),
            "--matrix",
            str(matrix),
            "--allow-filtered",
            "--general-summary",
            str(gen_sum),
            "--general-details",
            str(gen_det),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["filtered"] is True
    assert saved["decision"] == "superior_and_retained"
    assert saved["secondary"]["pooled"]["scheduled_items"] == 300
    stdout = capsys.readouterr().out
    assert "OVERALL VERDICT: superior_and_retained" in stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
