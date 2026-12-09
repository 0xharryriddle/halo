"""Keyless replay of the staged inputs actually used by a training stage."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import torch
from datasets import Dataset, DatasetDict
from ruamel.yaml import YAML
from safetensors.torch import save_file

from scripts.tread import retrain
from scripts.tread.eval_matrix import BASE_REVISIONS, ROOT
from scripts.tread.modal_app import build_spec

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = BASE_REVISIONS[MODEL]


@pytest.fixture
def inputs(tmp_path):
    cache = tmp_path / "hub"
    snapshot = cache / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"model_type":"qwen3"}')
    (snapshot / "tokenizer_config.json").write_text("{}")
    (snapshot / "tokenizer.json").write_text("{}")
    save_file({"a.weight": torch.ones(1, dtype=torch.bfloat16)}, snapshot / "model.safetensors")
    rows = Dataset.from_dict({"messages": [[{"role": "assistant", "content": "answer"}]]})
    data = tmp_path / "sft-data"
    DatasetDict({"train": rows, "test": rows}).save_to_disk(str(data))
    yaml = YAML(typ="safe")
    recipe = yaml.load(ROOT / "tread_quant/configs/sft-qwen3-4b-lora.yaml")
    recipe.update(dataset=[str(data)], seed=731)
    path = tmp_path / "recipe.yaml"
    yaml.dump(recipe, path)
    out = tmp_path / "rerun"
    args = ["--track", "ft-hf", "--recipe", str(path), "--hub-cache", str(cache), "--out", str(out)]
    return path, args, out, snapshot


def test_preview_and_train_use_same_seed_pin_and_keyless_command(inputs, monkeypatch, capsys):
    path, args, out, _ = inputs
    monkeypatch.setenv("HF_TOKEN", "must-not-inherit")
    monkeypatch.setenv("AWS_PROFILE", "must-not-inherit")
    monkeypatch.setenv("CUDA_HOME", "/usr/local/cuda")
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    assert retrain.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["seed"] == 731 and not out.exists()
    assert plan["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    def trainer(argv, *, env, cwd, check):
        assert argv == plan["argv"] and cwd == ROOT
        assert "scripts/training/sft.py" in argv and "--report_to=none" in argv and "--push_to_hub=false" in argv
        assert not {"HF_TOKEN", "AWS_PROFILE"} & env.keys()
        assert env["CUDA_HOME"] == "/usr/local/cuda" and env["TRITON_PTXAS_PATH"] == "/usr/local/cuda/bin/ptxas"
        assert env["HF_HUB_OFFLINE"] == env["HF_DATASETS_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1" and Path(env["HOME"]).is_relative_to(out)
        frozen = YAML(typ="safe").load(Path(argv[argv.index("scripts/training/sft.py") + 1]))
        assert (frozen["model_name_or_path"], frozen["model_revision"], frozen["seed"]) == (MODEL, REVISION, 731)
        return subprocess.CompletedProcess(argv, 17)

    monkeypatch.setattr(retrain.subprocess, "run", trainer)
    assert retrain.main([*args, "--execute"]) == 17
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])


@pytest.mark.parametrize(
    "change",
    [
        {"push_to_hub": True},
        {"report_to": "wandb"},
        {"dataset": ["org/dataset"]},
        {"dataset": ["s3://bucket/rows"]},
        {"model_revision": "main"},
        {"environment_type": "tread_quant"},
        {"trust_remote_code": True},
        {"hub_model_id": "org/model"},
        {"attn_implementation": "org/unreviewed-kernel"},
    ],
)
def test_unsafe_or_unstaged_recipes_never_create_output(inputs, change):
    path, args, out, _ = inputs
    yaml = YAML(typ="safe")
    yaml.dump({**yaml.load(path), **change}, path)
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])
    assert not out.exists()


@pytest.mark.parametrize("missing", ["weights", "rows"])
def test_incomplete_staging_does_not_launch(inputs, missing):
    path, args, out, snapshot = inputs
    if missing == "weights":
        (snapshot / "model.safetensors").unlink()
    else:
        data = Path(YAML(typ="safe").load(path)["dataset"][0])
        next((data / "train").glob("*.arrow")).unlink()
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])
    assert not out.exists()


def test_offline_grpo_requires_matching_standalone_export(inputs, tmp_path, capsys):
    path, args, out, snapshot = inputs
    yaml = YAML(typ="safe")
    config = yaml.load(ROOT / "tread_quant/configs/grpo-offline-qwen3-4b-lora.yaml")
    rows = tmp_path / "offline.jsonl"
    rows.write_text('{"prompt":[{"role":"user","content":"Compute it"}],"completions":["1","2"],"rewards":[0,1]}\n')
    yaml.dump({**config, "dataset": str(rows)}, path)
    with pytest.raises(SystemExit):
        retrain.main(args)
    warm = tmp_path / "sft-export"
    snapshot.rename(warm)
    receipt = warm / "tread_export.json"
    origin = {"track": "ft-hf", "base_model": MODEL, "base_revision": REVISION}
    receipt.write_text(json.dumps({**origin, "base_revision": "0" * 40}))
    args.extend(["--warm-start", str(warm)])
    with pytest.raises(SystemExit):
        retrain.main(args)
    receipt.write_text(json.dumps(origin))
    assert retrain.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "scripts/training/grpo/offline.py" in plan["argv"] and plan["model"] == str(warm)
    assert not out.exists()


def test_modal_receipt_binds_trainer_topology_and_external_yaml(inputs, tmp_path, capsys):
    path, args, out, _ = inputs
    yaml = YAML(typ="safe")
    yaml.dump({**yaml.load(path), "model_revision": REVISION}, path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    launch = build_spec("sft", gpu="B200", gpus=2, commit=commit, output_name="sft", config=str(path))
    launch["snapshot_sha256"] = "a" * 64
    receipt = tmp_path / "launch.json"
    receipt.write_text(json.dumps(launch))
    args[args.index(str(path))] = str(receipt)
    with pytest.raises(SystemExit):
        retrain.main(args)
    args.extend(["--recipe-sha256", hashlib.sha256(path.read_bytes()).hexdigest()])
    assert retrain.main(args) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "--nproc_per_node=2" in plan["argv"] and plan["image"] == launch["image"]
    receipt.write_text(json.dumps({**launch, "argv": [*launch["argv"], "--push_to_hub=true"]}))
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])
    receipt.write_text(json.dumps(launch))
    path.write_text(path.read_text().replace("731", "732"))
    with pytest.raises(SystemExit):
        retrain.main([*args, "--execute"])
    assert not out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
