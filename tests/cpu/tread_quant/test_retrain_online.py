"""Replay of a v2 online-GRPO stage: one trainer and its local vLLM rollout servers on one node."""

import contextlib
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest
import torch
from ruamel.yaml import YAML
from safetensors.torch import save_file

from scripts.tread import retrain
from scripts.tread.eval_matrix import ROOT

RECIPE = ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3-6fam.yaml"
TRAINER = "scripts/training/grpo/environmental.py"


@pytest.fixture
def stage(tmp_path):
    model = tmp_path / "merged-12"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"gpt_oss"}')
    (model / "tokenizer_config.json").write_text("{}")
    (model / "tokenizer.json").write_text("{}")
    save_file({"a.weight": torch.ones(1, dtype=torch.bfloat16)}, model / "model.safetensors")
    rows = tmp_path / "rows.jsonl"
    rows.write_text('{"item_id":"tq-0","prompt":[{"role":"user","content":"Compute it"}]}\n')
    manifest = tmp_path / "train.manifest.jsonl"
    manifest.write_text('{"item_id":"tq-0","family":"no-edge"}\n')
    yaml = YAML(typ="safe")
    recipe = yaml.load(RECIPE)
    recipe.update(model_name_or_path=str(model), dataset=str(rows))
    recipe["environment_kwargs"]["manifest"] = str(manifest)
    path = tmp_path / "recipe.yaml"
    yaml.dump(recipe, path)
    out = tmp_path / "rerun"
    args = ["--track", "ft-gpt-oss", "--recipe", str(path), "--out", str(out), "--hub-cache", str(tmp_path / "hub")]
    return path, args, out


class _Healthy:
    status = 200


def _serve(monkeypatch, *, healthy: bool) -> list[str]:
    probed = []

    def urlopen(url, timeout):
        probed.append(url)
        if not healthy:
            raise urllib.error.URLError("connection refused")
        return contextlib.nullcontext(_Healthy())

    monkeypatch.setattr(retrain.urllib.request, "urlopen", urlopen)
    return probed


def test_preview_plans_the_servers_and_the_trainer_without_touching_disk(stage, capsys):
    _, args, out = stage
    assert retrain.main([*args, "--servers", "2"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert TRAINER in plan["argv"] and "--report_to=none" in plan["argv"] and "--push_to_hub=false" in plan["argv"]
    assert "--nproc_per_node" not in " ".join(plan["argv"]) and plan["trainer_devices"] == "0"
    first, second = plan["servers"]
    assert first["argv"][:2] == ["vllm", "serve"] and first["argv"][2] == plan["model"]
    assert "--enable-return-routed-experts" in first["argv"] and first["image"] == retrain.ROLLOUT_IMAGE
    assert first["argv"][first["argv"].index("--port") + 1] == "8000" and first["url"] == "http://127.0.0.1:8000"
    assert second["url"] == "http://127.0.0.1:8001" and second["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert first["env"] == {"CUDA_VISIBLE_DEVICES": "1", "VLLM_SERVER_DEV_MODE": "1", "VLLM_ENABLE_R3": "1"}
    assert plan["sandbox_backend"] == "modal" and plan["credentials"] == ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"]
    assert not out.exists()


def test_execute_runs_the_recorded_recipe_against_live_local_servers(stage, monkeypatch, capsys):
    path, args, out = stage
    for name, value in {
        "MODAL_TOKEN_ID": "id",
        "MODAL_TOKEN_SECRET": "secret",
        "HF_TOKEN": "must-not-inherit",
    }.items():
        monkeypatch.setenv(name, value)
    probed = _serve(monkeypatch, healthy=True)

    def trainer(argv, *, env, cwd, check):
        assert cwd == ROOT and TRAINER in argv and "HF_TOKEN" not in env
        assert (env["MODAL_TOKEN_ID"], env["MODAL_TOKEN_SECRET"]) == ("id", "secret")
        assert env["CUDA_VISIBLE_DEVICES"] == "0" and env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1" and Path(env["HOME"]).is_relative_to(out)
        frozen = YAML(typ="safe").load(Path(argv[argv.index(TRAINER) + 1]))
        recorded = YAML(typ="safe").load(path)
        assert frozen["rollout_server_configs"] == [{"url": "http://127.0.0.1:8000", "group_port": 51216}]
        assert frozen["environment_kwargs"]["train_trajectory_dir"] == str(out / "trajectories")
        assert frozen["environment_kwargs"]["sandbox_backend"] == "modal"
        for key in ("seed", "beta", "learning_rate", "max_steps", "attn_implementation", "model_name_or_path"):
            assert frozen[key] == recorded[key]
        assert frozen["output_dir"] == str(out / "training") and frozen["report_to"] == "none"
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(retrain.subprocess, "run", trainer)
    assert retrain.main([*args, "--execute"]) == 0
    assert probed == ["http://127.0.0.1:8000/health"]


@pytest.mark.parametrize("missing", ["servers", "credentials"])
def test_execute_needs_live_servers_and_the_sandbox_credentials(stage, monkeypatch, missing):
    _, args, out = stage
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)
    if missing == "servers":
        monkeypatch.setenv("MODAL_TOKEN_ID", "id")
        monkeypatch.setenv("MODAL_TOKEN_SECRET", "secret")
    _serve(monkeypatch, healthy=False)
    monkeypatch.setattr(retrain.subprocess, "run", lambda *a, **k: pytest.fail("the trainer must not start"))
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])
    assert not out.exists()


def test_bubblewrap_sandbox_replays_without_modal_credentials(stage, monkeypatch, capsys):
    _, args, out = stage
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "must-not-inherit")
    _serve(monkeypatch, healthy=True)

    def trainer(argv, *, env, cwd, check):
        assert not {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} & env.keys()
        frozen = YAML(typ="safe").load(Path(argv[argv.index(TRAINER) + 1]))
        assert frozen["environment_kwargs"]["sandbox_backend"] == "bubblewrap"
        return subprocess.CompletedProcess(argv, 5)

    monkeypatch.setattr(retrain.subprocess, "run", trainer)
    assert retrain.main([*args, "--sandbox-backend", "bubblewrap", "--execute"]) == 5
    assert json.loads(capsys.readouterr().out)["credentials"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"rewards": [{"source": "whitecircle"}]},
        {"rewards": [{"source": "environment"}, {"source": "length"}]},
        {"attn_implementation": "flash_attention_2"},
        {"attn_implementation": None},
        {"reset_sinks": True},
        {"use_peft": False},
        {"push_to_hub": True},
        {"report_to": "wandb"},
        {"model_revision": "main"},
        {"model_name_or_path": "openai/gpt-oss-20b"},
        {"dataset": "org/rows"},
        {"rollout_adapter_sync": True},
        {"trust_remote_code": True},
        {"environment_kwargs.sandbox_backend": "local"},
        {"environment_kwargs.manifest": "org/manifest"},
    ],
)
def test_unrecorded_or_unsafe_online_recipes_never_create_output(stage, monkeypatch, change):
    path, args, out = stage
    yaml = YAML(typ="safe")
    recipe = yaml.load(path)
    for key, value in change.items():
        parent, _, child = key.rpartition(".")
        (recipe[parent] if parent else recipe)[child] = value
    yaml.dump(recipe, path)
    _serve(monkeypatch, healthy=True)
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])
    assert not out.exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--track", "ft-hf"],
        ["--warm-start", "/tmp"],
        ["--servers", "0"],
        ["--trainer-gpus", "0"],
        ["--sandbox-backend", "local"],
    ],
)
def test_online_flags_are_checked(stage, extra):
    _, args, out = stage
    with pytest.raises(SystemExit):
        retrain.main([*args, *extra])
    assert not out.exists()


def test_online_only_flags_are_refused_for_an_sft_stage(tmp_path):
    recipe = tmp_path / "sft.yaml"
    yaml = YAML(typ="safe")
    yaml.dump({**yaml.load(ROOT / "tread_quant/configs/sft-qwen3-4b-lora.yaml"), "seed": 1}, recipe)
    out = tmp_path / "rerun"
    with pytest.raises(SystemExit):
        retrain.main(["--track", "ft-hf", "--recipe", str(recipe), "--out", str(out), "--servers", "1"])
    assert not out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
