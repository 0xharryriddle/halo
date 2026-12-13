"""The candidate lock records hashes and refuses to outlive a PIVOT gate without a named exception."""

import json

import pytest

from scripts.tread.lock_candidate import build


def _files(tmp_path, verdict):
    export, adapter = tmp_path / "export", tmp_path / "adapter"
    export.mkdir()
    adapter.mkdir()
    (export / "config.json").write_text(
        json.dumps({"_name_or_path": "openai/gpt-oss-20b", "architectures": ["GptOssForCausalLM"]})
    )
    (export / "model.safetensors").write_bytes(b"weights")
    (adapter / "adapter_model.safetensors").write_bytes(b"lora")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("learning_rate: 1.0e-05\n")
    gate = tmp_path / "go_gate.json"
    gate.write_text(json.dumps({"binding_verdict": verdict}))
    return export, adapter, recipe, gate


def test_a_pivot_gate_is_refused_without_a_named_exception(tmp_path):
    export, adapter, recipe, gate = _files(tmp_path, "PIVOT")
    with pytest.raises(SystemExit, match="PIVOT"):
        build(export, adapter, recipe, "a" * 40, gate, ["D-120"], None)


def test_the_exception_must_be_one_of_the_decisions(tmp_path):
    export, adapter, recipe, gate = _files(tmp_path, "PIVOT")
    with pytest.raises(SystemExit, match="also appear"):
        build(export, adapter, recipe, "a" * 40, gate, ["D-120"], "D-122")


def test_a_go_gate_locks_the_export_and_adapter_it_hashed(tmp_path):
    export, adapter, recipe, gate = _files(tmp_path, "GO")
    lock = build(export, adapter, recipe, "a" * 40, gate, ["D-120"], None)
    assert lock["gate"]["verdict"] == "GO"
    assert lock["candidate"]["export_tree_sha256"].startswith("tree-sha256:")
    assert lock["candidate"]["adapter_sha256"] == __import__("hashlib").sha256(b"lora").hexdigest()
    assert lock["candidate"]["architectures"] == ["GptOssForCausalLM"]
    assert lock["selection_frozen"] is True and lock["fresh_opened"] is False


def test_the_export_digest_changes_when_a_file_changes(tmp_path):
    export, adapter, recipe, gate = _files(tmp_path, "GO")
    first = build(export, adapter, recipe, "a" * 40, gate, ["D-120"], None)["candidate"]["export_tree_sha256"]
    (export / "model.safetensors").write_bytes(b"other weights")
    second = build(export, adapter, recipe, "a" * 40, gate, ["D-120"], None)["candidate"]["export_tree_sha256"]
    assert first != second


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
