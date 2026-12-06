"""Cases a smoke, serving parity or exhibit receipt must not call a pass."""

import json

import pytest
import torch
from safetensors.torch import save_file

from scripts.tread.fit_export_smoke import _frozen_base, _server_url, compare_logits, finite_steps
from scripts.tread.serve_parity import first_mismatch, inspect_tool_turn
from tread_quant.exhibit import select_cases, verify_submission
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
