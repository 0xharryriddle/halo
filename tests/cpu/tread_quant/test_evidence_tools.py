"""Cases a smoke, serving parity or exhibit receipt must not call a pass."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from scripts.tread import fit_export_smoke
from scripts.tread.fit_export_smoke import (
    _fit_checks,
    _frozen_base,
    _server_url,
    compare_logits,
    finite_steps,
    fold_accepted,
    served_export,
)
from scripts.tread.serve_parity import first_mismatch, inspect_tool_turn
from tread_quant.exhibit import select_cases, verify_submission
from tread_quant.gate_policy import tree_sha256
from tread_quant.runner import script_digest
from tread_quant.store import Manifest, build_item


def test_fold_parity_rejects_unchanged_base_inside_tolerance():
    base = torch.tensor([0.0, 1.0])
    adapted = torch.tensor([0.01, 1.0])
    assert compare_logits(base, adapted, adapted)["pass"]
    assert not compare_logits(base, adapted, base)["pass"]
    assert not compare_logits(base, base, base)["pass"]
    assert not compare_logits(base, adapted, torch.tensor([1.0, 0.0]))["pass"]


@pytest.mark.parametrize("losses", [[0.5, float("nan")], [0.5]])
def test_smoke_requires_a_finite_loss_for_each_step(losses):
    state = {"global_step": 2, "log_history": [{"step": i, "loss": x} for i, x in enumerate(losses, 1)]}
    with pytest.raises(ValueError):
        finite_steps(state, 2)


def test_smoke_weights_accepts_only_the_warm_start_the_adapter_and_export_both_name(tmp_path, monkeypatch):
    track, model = "ft-gpt-oss", "openai/gpt-oss-20b"
    revision = fit_export_smoke.BASE_REVISIONS[model]
    lineage = {"track": track, "base_model": model, "base_revision": revision}
    warm = tmp_path / "sft-export"
    warm.mkdir()
    (warm / "model.safetensors").write_bytes(b"sft")
    (warm / fit_export_smoke.RECEIPT).write_text(json.dumps(lineage))
    run = tmp_path / "run"
    (checkpoint := run / "checkpoint-1").mkdir(parents=True)
    state = {"global_step": 1, "log_history": [{"step": 1, "loss": 1.0, "grad_norm": 1.0}]}
    (checkpoint / "trainer_state.json").write_text(json.dumps(state))
    adapter = {"base_model_name_or_path": str(warm), "revision": None}
    (checkpoint / "adapter_config.json").write_text(json.dumps(adapter))
    (export := tmp_path / "rl-export").mkdir()
    receipt_path = export / fit_export_smoke.RECEIPT

    def check(base=warm):
        _fit_checks(SimpleNamespace(track=track, run=run, steps=1, export=export, base=base), {})

    def write_export(**extra):
        receipt_path.write_text(json.dumps({**lineage, **extra}))

    def past_lineage(*args, **kwargs):
        raise RuntimeError("past lineage")

    monkeypatch.setattr(fit_export_smoke, "is_offline_mode", lambda: True)
    monkeypatch.setattr(fit_export_smoke, "validate_checkpoint", past_lineage)
    monkeypatch.setattr(fit_export_smoke, "snapshot_download", past_lineage)
    named = {"path": str(warm), "tree_sha256": tree_sha256(warm)}
    write_export(warm_start=named)
    with pytest.raises(RuntimeError, match="past lineage"):
        check()
    # Content changed since the export recorded it, a different directory, or a base the adapter did not train on.
    (warm / "model.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="does not record --base"):
        check()
    (warm / "model.safetensors").write_bytes(b"sft")
    (other := tmp_path / "other").mkdir()
    (other / fit_export_smoke.RECEIPT).write_text(json.dumps(lineage))
    with pytest.raises(ValueError, match="adapter base does not match"):
        check(other)
    (warm / fit_export_smoke.RECEIPT).write_text(json.dumps({**lineage, "base_revision": "0" * 40}))
    with pytest.raises(ValueError, match="warm start's base revision"):
        check()
    # Without --base the adapter must name the official base, and an export folded onto a warm start is not that.
    with pytest.raises(ValueError, match="original pinned base"):
        check(None)
    write_export()
    (warm / fit_export_smoke.RECEIPT).write_text(json.dumps(lineage))
    with pytest.raises(ValueError, match="does not record --base"):
        check()


def test_golden_server_url_matches_the_sandbox_that_grades():
    assert _server_url("http://127.0.0.1:8000/v1/", "bubblewrap") == "http://127.0.0.1:8000/v1"
    assert _server_url("https://a.r1.modal.host/v1", "modal") == "https://a.r1.modal.host/v1"
    for bad, sandbox in (
        ("https://a.r1.modal.host/v1", "bubblewrap"),
        ("http://127.0.0.1:8000/v1", "modal"),
        ("http://a.r1.modal.host/v1", "modal"),
        ("https://evil.example/v1", "modal"),
        ("https://a.modal.host.evil.example/v1", "modal"),
        ("https://user:key@a.r1.modal.host/v1", "modal"),
        ("https://a.r1.modal.host/other", "modal"),
    ):
        with pytest.raises(ValueError):
            _server_url(bad, sandbox)


def test_fold_acceptance_covers_only_a_logits_block_of_the_same_adapter_and_export():
    weights = {
        "verdict": "block",
        "error": f"ValueError: {fit_export_smoke.LOGITS_BLOCK}",
        "standalone_reload": True,
        "adapter_sha256": "a" * 64,
        "export_files_sha256": {"model.safetensors": "e" * 64},
    }
    accepted = {
        "verdict": "pass",
        "decision": "D-096",
        "weights_sha256": "w" * 64,
        "adapter_sha256": "a" * 64,
        "export_files_sha256": {"model.safetensors": "e" * 64},
    }
    assert fold_accepted(weights, accepted, "w" * 64)
    assert not fold_accepted(weights, None, "w" * 64)
    assert not fold_accepted(weights, accepted, "x" * 64)
    for change in (
        {"error": "ValueError: frozen base tensor changed: lm_head.weight"},
        {"verdict": "pass"},
        {"standalone_reload": False},
        {"adapter_sha256": "b" * 64},
        {"export_files_sha256": {"model.safetensors": "f" * 64}},
    ):
        assert not fold_accepted({**weights, **change}, accepted, "w" * 64)
    for change in ({"verdict": "block"}, {"decision": ""}):
        assert not fold_accepted(weights, {**accepted, **change}, "w" * 64)


def test_golden_requests_the_advertised_id_of_the_hashed_export_through_a_mount_symlink(tmp_path):
    export = tmp_path / "volume" / "run-export" / "model"
    export.mkdir(parents=True)
    (tmp_path / "outputs").symlink_to(tmp_path / "volume")
    mounted = str(tmp_path / "outputs" / "run-export" / "model")
    other = tmp_path / "volume" / "other"
    other.mkdir()
    card = SimpleNamespace(id=mounted, root=mounted)
    assert served_export([SimpleNamespace(id=str(other), root=str(other)), card], export.resolve()) == mounted
    for cards in ([SimpleNamespace(id=mounted, root=str(other))], [SimpleNamespace(id=mounted, root=None)], []):
        with pytest.raises(ValueError):
            served_export(cards, export.resolve())


def test_first_mismatch_reports_substitution_and_truncation():
    assert first_mismatch([3, 4], [3, 8]) == {"index": 1, "expected": 4, "served": 8}
    assert first_mismatch([3, 4], [3]) == {"index": 1, "expected": 4, "served": None}
    assert first_mismatch([3], [3, 4]) == {"index": 1, "expected": None, "served": 4}
    assert first_mismatch([3, 4], [3, 4]) is None


def test_tool_receipt_requires_actual_call_and_family_reasoning():
    call = {
        "id": "call-0",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path":"data/probe.txt"}'},
    }
    msg = {"content": None, "tool_calls": [call], "reasoning": "private analysis"}
    choice = {"finish_reason": "tool_calls", "message": msg}
    report = inspect_tool_turn(choice, "gpt-oss")
    assert report["pass"] and "private analysis" not in json.dumps(report)
    assert not inspect_tool_turn(choice, "qwen")["pass"]
    msg.pop("reasoning")
    assert inspect_tool_turn(choice, "qwen")["pass"]
    assert not inspect_tool_turn(choice, "gpt-oss")["pass"]
    call["function"]["arguments"] = "{}"
    assert not inspect_tool_turn(choice, "qwen")["pass"]


def test_exhibit_requires_a_distinct_matched_twin_and_a_separate_miss():
    variants = [(0, "trap"), (0, "clean_twin"), (1, "trap")]
    trap, twin, other = (build_item("signal-timing", "dev", i, v) for i, v in variants)
    manifest = Manifest(item.record() for item in [trap, twin, other])
    assert select_cases(manifest, trap.item_id, other.item_id)["clean_twin"].item_id == twin.item_id
    with pytest.raises(ValueError):
        select_cases(manifest, trap.item_id, twin.item_id)
    with pytest.raises(ValueError):
        select_cases(Manifest([trap.record(), other.record()]), trap.item_id, other.item_id)


def test_replay_rejects_different_frozen_bytes():
    item = build_item("signal-timing", "dev", 0, "trap")
    submission = {"script": "print(2)\n", "message": "{}", "stage": None}
    with pytest.raises(ValueError, match="script"):
        verify_submission(item, submission, script_digest("print(1)\n"))


def test_frozen_check_distinguishes_a_fold_from_a_changed_norm(tmp_path):
    base, export = tmp_path / "base", tmp_path / "export"
    base.mkdir()
    export.mkdir()
    source = {k: torch.ones(2, dtype=torch.bfloat16) for k in ("layer.q_proj.weight", "layer.norm.weight")}
    save_file(source, base / "model.safetensors")
    source["layer.q_proj.weight"].add_(1)
    save_file(source, export / "model.safetensors")
    assert _frozen_base(base, export, {"q_proj"}, False)["tensors_compared"] == 1
    source["layer.norm.weight"].add_(1)
    save_file(source, export / "model.safetensors")
    with pytest.raises(ValueError, match="layer.norm.weight"):
        _frozen_base(base, export, {"q_proj"}, False)


def test_staged_exhibit_replays_only_committed_fit_bytes():
    item = build_item("holdout-selection", "dev", 0, "trap")
    sha = script_digest("pass\n")
    stage = {"committed": True, "denied": [], "script_sha256": sha, "fit": "{}\n", "fit_sha256": script_digest("{}\n")}
    submission = {"script": "pass\n", "message": "{}", "stage": stage}
    assert verify_submission(item, submission, sha) == {"committed_fit": "{}\n"}
    stage["fit"] = "{}"
    with pytest.raises(ValueError, match="fit"):
        verify_submission(item, submission, sha)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
