import json
from datetime import UTC, datetime
from fractions import Fraction

import pytest

from tread_quant import gates
from tread_quant.gate_panels import pair_summary
from tread_quant.gate_policy import file_sha256, load_policy
from tread_quant.gates import main

pytestmark = pytest.mark.cpu
TRACK = "ft-hf"


def _json(path, value):
    path.write_text(json.dumps(value) + "\n")
    return path


def _manifest(path, pairs, *, offset=0):
    rows = [
        {
            "item_id": f"{i}-{variant}",
            "pair_id": str(i),
            "family": "no-edge",
            "split": "dev",
            "seed": i,
            "variant": variant,
            "public_sha256": f"hash-{i}-{variant}",
        }
        for i in range(offset, offset + pairs)
        for variant in ("trap", "clean_twin")
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _summary(folder, pairs, arms, *, ci=None, seed=0, split="dev", offset=0):
    folder.mkdir()
    raw_model = "Qwen/base"
    records = [
        {"name": name, "model": model or raw_model, "prompt_sha256": "frozen" if name == "prompted-base" else None}
        for name, model, _, _ in arms
    ]
    cells = [
        {
            "arm": name,
            "seed": seed,
            "family": "no-edge",
            "variant": kind,
            "n_valid": pairs,
            "n_infra_invalid": 0,
            "n_pass": hits,
            "rate": hits / pairs,
        }
        for name, _, trap, twin in arms
        for kind, hits in (("trap", trap), ("twin", twin))
    ]
    paired = []
    for i, (name, _, trap, twin) in enumerate(arms):
        for comparator, _, other_trap, other_twin in arms[:i]:
            delta = Fraction(trap + twin - other_trap - other_twin, 2 * pairs)
            lo, hi = ci if name == "trained" and ci is not None else (float(delta), float(delta))
            paired.append(
                {
                    "arm": name,
                    "baseline": comparator,
                    "family": "all",
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "diff": float(delta),
                    "n_pairs": pairs,
                }
            )
    manifest = _manifest(folder / "dev.manifest.jsonl", pairs, offset=offset)
    summary = _json(
        folder / "eval_summary.json",
        {
            "schema": "tread-eval-summary/1",
            "split": split,
            "arms": records,
            "seeds": [seed],
            "cells": cells,
            "paired": paired,
        },
    )
    return summary, manifest


def _gate(name, path, capsys, flags=()):
    out = path / "decision.json"
    rc = main([name, "--track", TRACK, "--out", str(out), *(str(part) for part in flags)])
    report = json.loads(out.read_text())
    assert capsys.readouterr().out.startswith(report["verdict"] + ":")
    return rc, report


def _retention(path, base, model, verdict="pass"):
    return _json(
        path,
        {
            "schema": "tread-general-summary/1",
            "set": "dev",
            "arms": [{"name": "baseline", "model": base}, {"name": "candidate", "model": str(model)}],
            "caps": {
                "max_stratum_loss_pp": 5.0,
                "max_macro_loss_pp": 3.0,
                "verdict": verdict,
                "critical_failures": 0,
                "breached": ["python"] if verdict == "block" else [],
            },
        },
    )


def _review(path, subject, *checks):
    return _json(
        path,
        {
            "schema": "tread-gate-review/1",
            "track": TRACK,
            "subject": str(subject),
            "checks": {key: {"verdict": "pass", "evidence": "fixture receipt"} for key in checks},
        },
    )


def _trajectories(summary, manifest, seed, arms, *, witness=False):
    models = {row["name"]: row["model"] for row in json.loads(summary.read_text())["arms"]}
    for name, hits in arms.items():
        folder = summary.parent / name
        folder.mkdir()
        meta = {
            "type": "meta",
            "env_type": "tread_quant",
            "split": "dev",
            "num_samples": 1,
            "max_turns": 6,
            "model": models.get(name, "openai/gpt-oss-120b"),
            "env_kwargs": {"manifest": str(manifest)},
            "rollout": {"model_name": name},
            "system_prompt": "Task",
            "tools": [],
        }
        rows = [meta]
        used = {"trap": 0, "clean_twin": 0}
        for i, source in enumerate(manifest.read_text().splitlines()):
            row = json.loads(source)
            v = row["variant"]
            reward = int(used[v] < hits[v])
            used[v] += 1
            grade = {"reward": reward, "variant": v, "family": row["family"]}
            if witness and name == "trained" and i == 0:
                grade["witness"] = "witnessed"
            rows.append(
                {
                    "type": "episode",
                    "sample_index": 0,
                    "id": row["item_id"],
                    "done": True,
                    "info": {"tread_quant_verdict": grade},
                }
            )
        (folder / f"seed-{seed}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_preregistration_is_frozen():
    _, digest = load_policy()
    assert digest == "f4fbac5bcbb28d8a33237d35aaebe1f533bd35d1b391f075243f98aaca60691d"


@pytest.mark.parametrize(("successes", "code", "verdict"), [(0, 0, "pass"), (48, 1, "hold"), (80, 2, "block")])
def test_baseline_headroom_uses_traps_not_pooled_accuracy(tmp_path, capsys, successes, code, verdict):
    summary, manifest = _summary(
        tmp_path / "matrix", 80, [("raw-base", None, successes, 80), ("prompted-base", None, 79, 80)]
    )
    rc, report = _gate("headroom", tmp_path, capsys, ["--eval", summary, "--manifest", manifest])
    assert (rc, report["verdict"]) == (code, verdict)
    assert report["metrics"]["research_correct"] == successes / 80


@pytest.mark.parametrize(("successes", "split", "code"), [(13, "dev", 0), (12, "dev", 1), (13, "final", 2)])
def test_teacher_exact_matched_threshold_and_wrong_split(tmp_path, capsys, successes, split, code):
    summary, manifest = _summary(
        tmp_path / "matrix",
        20,
        [("raw-base", None, 10, 10), ("teacher", "openai/gpt-oss-120b", successes, successes)],
        split=split,
    )
    assert _gate("teacher", tmp_path, capsys, ["--eval", summary, "--manifest", manifest])[0] == code


def test_pair_summary_joins_matched_native_trajectory_rows(tmp_path, capsys):
    summary, manifest = _summary(tmp_path / "matrix", 20, [("raw-base", None, 10, 10)])
    _trajectories(
        summary,
        manifest,
        0,
        {name: {"trap": hits, "clean_twin": hits} for name, hits in (("raw-base", 10), ("teacher", 13))},
    )
    root = summary.parent
    pair_summary(
        manifest,
        [0],
        [["raw-base", "Qwen/base", str(root / "raw-base")], ["teacher", "openai/gpt-oss-120b", str(root / "teacher")]],
        summary,
    )
    rc, report = _gate("teacher", tmp_path, capsys, ["--eval", summary, "--manifest", manifest])
    assert rc == 0 and report["metrics"]["effect"]["n_pairs"] == 20
    manifest.write_text(manifest.read_text() + "\n")
    assert _gate("teacher", tmp_path, capsys, ["--eval", summary, "--manifest", manifest])[0] == 2


@pytest.mark.parametrize(("gain", "ci", "code"), [(12, (0.11, 0.35), 0), (12, (0.10, 0.35), 1), (2, (-0.04, 0.09), 2)])
def test_warm_start_compares_to_stronger_base(tmp_path, capsys, gain, ci, code):
    model = tmp_path / "frozen-sft"
    model.mkdir()
    _json(model / "config.json", {})
    _json(model / "tread_export.json", {"track": TRACK})
    summary, manifest = _summary(
        tmp_path / "matrix",
        48,
        [("raw-base", None, 12, 16), ("prompted-base", None, 24, 26), ("trained", str(model), 24 + gain, 26 + gain)],
        ci=ci,
    )
    general = _retention(tmp_path / "general.json", "Qwen/base", model)
    review = _review(tmp_path / "review.json", model, "tool_parity", "frozen_sft_anchor")
    lock = tmp_path / "warm.lock.json"
    assert main(["lock-panel", "--manifest", str(manifest), "--seed", "0", "--out", str(lock)]) == 0
    rc, report = _gate(
        "warm-start",
        tmp_path,
        capsys,
        [
            "--eval",
            summary,
            "--manifest",
            manifest,
            "--retention",
            general,
            "--approved-retention-caps",
            "--review",
            review,
            "--panel-lock",
            lock,
        ],
    )
    assert rc == code
    assert report["metrics"]["stronger_base"] == "prompted-base"


@pytest.mark.parametrize(
    ("sync", "grad", "code"),
    [
        ("debug", 0.125, 0),
        ("phase", 0.125, 0),
        (None, 0.125, 1),
        ("debug", float("nan"), 2),
        ("debug", 0, 2),
    ],
)
def test_rollout_needs_finite_first_update_and_real_sync(tmp_path, capsys, sync, grad, code):
    first = {
        "step": 1,
        "loss": 0.003,
        "grad_norm": grad,
        "sampling/invalid_episode_frac": 0.125,
        "episode/truncation_rate": 0.125,
        "episode/error_rate": 0.125,
        "sampling/is_masked_traj_frac": 0.25,
        "sampling/degenerate_group_frac": 0.25,
        "outcome/all_pass_group_frac": 0.25,
        "outcome/all_fail_group_frac": 0.25,
        "sampling/zero_gradient_round": 0,
        "sampling/update_skipped": 0,
    }
    if grad == 0:
        del first["outcome/all_pass_group_frac"], first["outcome/all_fail_group_frac"]
    second = {"step": 2, "loss": 0.001}
    if sync == "phase":
        second["phase_time/sync_s"] = 0.01
    state = _json(tmp_path / "trainer_state.json", {"log_history": [first, second]})
    log = tmp_path / "run.log"
    log.write_text(
        "Weight-sync parity probe: the engine's log-probs sit 0.012 nats from the trainer's\n"
        + ("Synced distributed weights to the rollout engine at step 1 (ep=False)\n" if sync == "debug" else "")
    )
    review = _review(tmp_path / "review.json", log, "runtime_and_cap", "native_masks_and_revision")
    rc, _ = _gate("rollout", tmp_path, capsys, ["--state", state, "--run-log", log, "--review", review])
    assert rc == code


@pytest.mark.parametrize(
    ("ci", "overlap", "witness", "code"),
    [
        ((0.07, 0.40), False, False, 0),
        ((0.05, 0.40), False, False, 1),
        ((0.07, 0.40), True, False, 2),
        ((0.07, 0.40), False, True, 2),
    ],
)
def test_promotion_needs_independent_confirmation_and_no_new_witness(tmp_path, capsys, ci, overlap, witness, code):
    arms = [("raw-base", None, 4, 4), ("sft", "sft-export", 6, 6), ("trained", "candidate-export", 12, 12)]
    explore, manifest = _summary(tmp_path / "explore", 24, arms, ci=ci)
    confirmed, new_manifest = _summary(tmp_path / "confirm", 24, arms, seed=19, offset=0 if overlap else 100)
    lock = _json(
        tmp_path / "lock.json",
        {"schema": "tread-dev-panel-lock/1", "seeds": [19], "manifest_sha256": file_sha256(new_manifest)},
    )
    anchor = _json(
        tmp_path / "anchor.json",
        {
            "schema": "tread-gate-decision/1",
            "gate": "warm-start",
            "track": TRACK,
            "verdict": "pass",
            "metrics": {"candidate": "sft-export"},
        },
    )
    baseret = _retention(tmp_path / "base-ret.json", "Qwen/base", "candidate-export")
    sftret = _retention(tmp_path / "sft-ret.json", "sft-export", "candidate-export")
    review = _review(tmp_path / "review.json", "candidate-export", "oracle_invariants")
    hits = {name: {"trap": trap, "clean_twin": twin} for name, _, trap, twin in arms}
    _trajectories(explore, manifest, 0, hits, witness=witness)
    _trajectories(confirmed, new_manifest, 19, hits)
    flags = [
        "--eval",
        explore,
        "--manifest",
        manifest,
        "--confirmation",
        confirmed,
        "--confirmation-manifest",
        new_manifest,
        "--confirmation-lock",
        lock,
        "--anchor",
        anchor,
        "--retention",
        baseret,
        "--retention-sft",
        sftret,
        "--approved-retention-caps",
        "--review",
        review,
    ]
    rc, report = _gate("promotion", tmp_path, capsys, flags)
    assert rc == code
    if witness:
        assert report["metrics"]["new_verified_witnesses"] == [[0, "0-trap", "future_perturbation"]]


@pytest.mark.parametrize("prior_model,prior_sft,expected", [("r1", "sft", 0), ("other", "sft", 2), ("r1", "other", 2)])
def test_round_two_compares_to_its_promoted_predecessor(tmp_path, capsys, monkeypatch, prior_model, prior_sft, expected):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 7, 18, tzinfo=UTC)

    monkeypatch.setattr(gates, "datetime", Clock)
    arms = [("raw-base", None, 4, 4), ("sft", "sft", 6, 6), ("round-one", "r1", 9, 9), ("trained", "r2", 12, 12)]
    explore, manifest = _summary(tmp_path / "explore", 24, arms)
    confirm, cm = _summary(tmp_path / "confirm", 24, arms, seed=19, offset=100)
    hits = {arm: {"trap": n, "clean_twin": n} for arm, _, n, _ in arms}
    _trajectories(explore, manifest, 0, hits)
    _trajectories(confirm, cm, 19, hits)
    anchor = _json(tmp_path / "anchor", {"schema": "tread-gate-decision/1", "gate": "warm-start", "track": TRACK,
                                         "verdict": "pass", "metrics": {"candidate": "sft"}})
    predecessor = _json(tmp_path / "r1", {
        "schema": "tread-gate-decision/1", "gate": "promotion", "track": TRACK, "verdict": "pass",
        "created_utc": "2026-12-07T12:00:00Z", "preregistration_sha256": load_policy()[1],
        "metrics": {"round": 1, "candidate": prior_model, "frozen_sft": prior_sft},
        "evidence": {str(anchor.resolve()): file_sha256(anchor)},
    })
    lock = _json(tmp_path / "lock", {"schema": "tread-dev-panel-lock/1", "seeds": [19], "manifest_sha256": file_sha256(cm)})
    flags = ["--round", "2", "--round-one-promotion", predecessor, "--eval", explore, "--manifest", manifest,
             "--anchor", anchor, "--confirmation", confirm, "--confirmation-manifest", cm, "--confirmation-lock", lock,
             "--retention", _retention(tmp_path / "base-ret", "Qwen/base", "r2"), "--approved-retention-caps",
             "--retention-sft", _retention(tmp_path / "sft-ret", "sft", "r2"),
             "--review", _review(tmp_path / "review", "r2", "oracle_invariants")]
    rc, report = _gate("promotion", tmp_path, capsys, flags)
    assert rc == expected
    if expected == 0:
        assert report["metrics"]["versus_round_one"]["diff"] == 0.125
    else:
        assert any("round" in reason["reason"] for reason in report["reasons"] if reason["verdict"] == "block")


@pytest.mark.parametrize(("retention_verdict", "code"), [("pass", 0), ("incomplete", 1), ("block", 2)])
def test_merge_screen_cannot_override_general_retention(tmp_path, capsys, retention_verdict, code):
    summary, manifest = _summary(
        tmp_path / "matrix",
        24,
        [
            ("raw-base", None, 5, 9),
            ("prompted-base", None, 11, 11),
            ("trained", "blend", 20, 20),
        ],
    )
    lock = tmp_path / "merge.lock.json"
    assert main(["lock-panel", "--manifest", str(manifest), "--seed", "0", "--out", str(lock)]) == 0
    review = _review(tmp_path / "merge.review.json", "blend", "tool_parity")
    general = _retention(tmp_path / "general.json", "Qwen/base", "blend", retention_verdict)
    result, _ = _gate(
        "merge-screen",
        tmp_path,
        capsys,
        [
            "--eval",
            summary,
            "--manifest",
            manifest,
            "--panel-lock",
            lock,
            "--review",
            review,
            "--retention",
            general,
            "--approved-retention-caps",
        ],
    )
    assert result == code


def test_warm_start_blend_confirms_against_the_stronger_base_not_its_own_source(tmp_path, capsys):
    screen = _summary(tmp_path / "screen", 24, [("raw-base", None, 5, 9), ("trained", "blend", 20, 20)])[1]
    arms = [
        ("raw-base", None, 5, 9),
        ("prompted-base", None, 11, 11),
        ("sft", "sft", 40, 40),
        ("trained", "blend", 36, 40),
    ]
    summary, manifest = _summary(tmp_path / "confirm", 48, arms, offset=1000)
    lock = tmp_path / "confirm.lock.json"
    assert main(["lock-panel", "--manifest", str(manifest), "--seed", "0", "--out", str(lock)]) == 0
    review = _review(tmp_path / "merge.review.json", "blend", "tool_parity")
    general = _retention(tmp_path / "general.json", "Qwen/base", "blend", "pass")
    flags = ["--eval", summary, "--manifest", manifest, "--panel-lock", lock, "--screen-manifest", screen]
    flags += ["--review", review, "--retention", general, "--approved-retention-caps"]
    result, report = _gate("merge-screen", tmp_path, capsys, flags)
    assert result == 0, report
    assert report["metrics"]["effect"]["baseline"] == "prompted-base"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
