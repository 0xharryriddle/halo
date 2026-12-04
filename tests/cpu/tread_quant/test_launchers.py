"""Check offline evaluation and hosted launch contracts without submitting jobs."""

import hashlib
import json
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from halo.entrypoints.run_setup import _validate_output_dir
from scripts.tread import eval_matrix, modal_app
from scripts.tread import launch_hf_online_grpo as hf
from tread_quant.budgets import load_budget_preregistration
from tread_quant.halo_env import SYSTEM_PROMPT

PIN = "c" * 40
ORIGIN = "https://github.com/example/private-halo.git"


def test_matrix_uses_same_items_and_seeds_with_a_prompt_on_one_arm(tmp_path):
    dataset = tmp_path / "rows.jsonl"
    manifest = tmp_path / "manifest.jsonl"
    dataset.touch()
    manifest.touch()
    prompt = tmp_path / "method.txt"
    prompt.write_bytes(b"Inspect decision times.\r\n")
    output = tmp_path / "runs" / "matrix"
    plan = eval_matrix.build_matrix(
        base_model="org/base",
        trained_model="org/trained",
        family="qwen",
        dataset=dataset,
        manifest=manifest,
        prompt=prompt,
        allow_prompt_override=True,
        output=output,
        split="dev",
    )
    assert [arm["model"] for arm in plan["arms"]] == ["org/base", "org/base", "org/trained"]
    assert [arm["prompt_sha256"] for arm in plan["arms"]] == [
        None,
        hashlib.sha256(prompt.read_bytes()).hexdigest(),
        None,
    ]
    assert len(plan["servers"]) == 3
    for server in plan["servers"]:
        assert server["argv"][:2] == ["vllm", "serve"]
        assert [json.loads(run["env"]["HALO_EVAL_EXTRA_BODY"])["seed"] for run in server["runs"]] == [0, 1, 2]
        for run in server["runs"]:
            argv = run["argv"]
            assert argv[0] == sys.executable
            assert "scripts/environments/inference/eval_env.py" in argv
            assert argv[argv.index("--env_type") + 1] == "tread_quant"
            assert argv[argv.index("--dataset") + 1] == str(dataset)
            assert argv[argv.index("--num_samples") + 1] == "1"
            assert Path(argv[argv.index("--save_trajectories") + 1]).is_relative_to(output)
            assert (str(prompt) in argv) == (server["name"] == "prompted-base")
    assert not output.exists()
    with pytest.raises(ValueError, match="outside"):
        eval_matrix.build_matrix(
            base_model="base",
            trained_model="trained",
            family="qwen",
            dataset=dataset,
            manifest=manifest,
            prompt=prompt,
            output=Path.cwd() / "out",
            split="dev",
        )


def test_prompted_eval_appends_exact_text_and_rejects_drift(tmp_path, monkeypatch):
    prompt = tmp_path / "method.txt"
    prompt.write_bytes(b"Keep exact times.\r\n")
    run = eval_matrix.build_eval_run(
        dataset=tmp_path / "rows.jsonl",
        manifest=tmp_path / "manifest.jsonl",
        output=tmp_path,
        split="dev",
        seed=0,
        base_url="http://127.0.0.1:8000/v1",
        contract=tmp_path / "eval.yaml",
        family="qwen",
        sandbox="bubblewrap",
        max_workers=1,
        prompt=prompt,
        prompt_sha256=hashlib.sha256(prompt.read_bytes()).hexdigest(),
    )
    _, _, program, *argv = run["argv"]
    calls = []

    def capture(path, *, run_name):
        assert path == "scripts/environments/inference/eval_env.py" and run_name == "__main__"
        calls.append(json.loads(sys.argv[sys.argv.index("--env_kwargs") + 1]))

    monkeypatch.setattr(runpy, "run_path", capture)
    monkeypatch.setattr(sys, "argv", ["-c", *argv])
    exec(program, {})
    assert calls[0]["system_prompt"] == SYSTEM_PROMPT + "\n\nKeep exact times.\r\n"
    monkeypatch.setattr(sys, "argv", ["-c", *argv])
    prompt.write_text("Different text")
    with pytest.raises(SystemExit, match="prompt changed"):
        exec(program, {})
    assert len(calls) == 1


@pytest.mark.parametrize("kind,script", [("sft", "sft.py"), ("offline-grpo", "grpo/offline.py")])
def test_modal_training_is_pinned_and_runs_checkout_scripts(kind, script):
    def spec(commit):
        return modal_app.build_spec(
            kind, gpu="H100", gpus=2, commit=commit, output_name="run-01", config="config.yaml"
        )

    with pytest.raises(ValueError, match="commit"):
        spec("main")
    job = spec(PIN)
    assert job["commit"] == PIN
    assert job["cwd"] == "/workspace"
    assert job["image"].endswith(":hopper-1.3.0")
    assert job["gpu"] == "H100:2"
    assert job["timeout"] > 0
    assert job["argv"][:3] == ["python", "-m", "torch.distributed.run"]
    assert f"scripts/training/{script}" in job["argv"]
    assert "--report_to=none" in job["argv"]
    assert "--push_to_hub=false" in job["argv"]
    assert "--output_dir=/outputs/run-01/training" in job["argv"]
    assert job["env"]["PYTHONPATH"] == "/workspace"
    assert job["secret_names"] == []


def test_modal_launch_metadata_does_not_make_halo_output_nonempty(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_app, "OUTPUTS", str(tmp_path))
    job = modal_app.build_spec("sft", gpu="B200", gpus=1, commit=PIN, output_name="sft", config="config.yaml")
    job["cwd"] = str(tmp_path)
    job["env"]["HF_DATASETS_CACHE"] = str(tmp_path / "cache")
    with monkeypatch.context() as m:
        m.chdir(tmp_path)
        output = modal_app._prepare_remote_output(job, "test-digest")
    assert (output / "launch.json").is_file()
    halo_out = next(arg.partition("=")[2] for arg in job["argv"] if arg.startswith("--output_dir="))
    _validate_output_dir(halo_out)
    with pytest.raises(ValueError, match="not empty"):
        _validate_output_dir(str(output))


def test_modal_converted_checkpoint_pin_changes_when_weights_change_under_the_same_lineage(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"first")
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (weights, config)}
    lineage = {"schema": "tread-gpt-oss-bf16-lineage/1", "output_files": hashes}
    (tmp_path / "lineage.json").write_text(json.dumps(lineage))
    original = modal_app._checkpoint_pin(str(tmp_path), None)
    weights.write_bytes(b"other")
    assert modal_app._checkpoint_pin(str(tmp_path), None) != original


def test_modal_eval_separates_engine_and_evaluator():
    options = {
        "gpu": "B200",
        "gpus": 1,
        "commit": PIN,
        "output_name": "test",
        "family": "gpt-oss",
        "dataset": "/outputs/rows.jsonl",
        "manifest": "/outputs/items.jsonl",
        "sandbox_secret": "tread-sandbox",
        "vllm_secret": "tread-vllm",
        "hf_secret": "tread-hub",
    }
    with pytest.raises(ValueError, match="pinned Hub"):
        modal_app.build_spec("eval", model="org/model", **options)
    job = modal_app.build_spec("eval", model="openai/gpt-oss-20b", **options)
    assert job["server_image"] == "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
    assert job["image"].endswith(":blackwell-1.3.0")
    assert job["server_argv"][:3] == ["vllm", "serve", "openai/gpt-oss-20b"]
    assert int(eval_matrix.option(job["server_argv"], "--max-model-len")) == (
        load_budget_preregistration().raise_rule.serving_window
    )
    assert job["sandbox_secret"] == "tread-sandbox"
    assert job["hf_secret"] == "tread-hub"
    assert job["output"] == "/outputs/test"


@pytest.mark.parametrize(
    "family,model,trainer_gpus,servers",
    [
        ("gpt-oss", "unsloth/gpt-oss-20b-BF16", 2, 2),
        ("qwen", "Qwen/Qwen3-4B-Instruct-2507", 1, 1),
    ],
)
def test_hf_jobs_use_pinned_code_and_disjoint_gpu_allocations(tmp_path, family, model, trainer_gpus, servers):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "environment_type": "tread_quant",
                "environment_kwargs": {"sandbox_backend": "modal"},
                "model_name_or_path": model,
            }
        )
    )
    jobs = hf.build_jobs(
        config,
        root=tmp_path,
        family=family,
        origin=ORIGIN,
        commit=PIN,
        group="tread-test",
        bucket="org/private",
        model="org/warm-start",
    )
    assert len(jobs) == servers + 1
    assert len({job["alias"] for job in jobs}) == len(jobs)
    devices = [set(job["allocation"]) for job in jobs]
    assert len(set.union(*devices)) == sum(map(len, devices)) == servers + trainer_gpus
    for job in jobs:
        argv = job["argv"]
        script = argv[-1]
        assert argv[:4] == ["hf", "jobs", "run", "--detach"]
        assert argv[argv.index("--network-group") + 1] == "tread-test"
        assert PIN in script and ORIGIN in script
        assert "TREAD_GIT_TOKEN" in script
        assert "org/warm-start" in script
        assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--secrets"] == job["secret_names"]
        assert all("=" not in name for name in job["secret_names"])
        assert subprocess.run(["bash", "-n", "-c", script], check=False).returncode == 0
    trainer = jobs[-1]
    assert trainer["gpus"] == trainer_gpus
    assert "scripts/training/grpo/environmental.py" in trainer["argv"][-1]
    assert "--report_to=none" in trainer["argv"][-1]
    assert "--output_dir=/outputs/tread-test/training" in trainer["argv"][-1]
    assert "HF_NETWORK_GROUP_PREFIX" in trainer["argv"][-1]
    assert {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"} <= set(trainer["secret_names"])
    words = shlex.split(trainer["argv"][-1][trainer["argv"][-1].index("python -c ") :])
    # Run precisely the generated config rewrite, not the Git fetch or trainer.
    rewrite = [sys.executable, "-c", words[2], str(config), str(tmp_path / "runtime.yaml"), *words[5 : 8 + servers]]
    subprocess.run(rewrite, cwd=tmp_path, env={"HF_NETWORK_GROUP_PREFIX": "ng-"}, check=True)
    runtime = yaml.safe_load((tmp_path / "runtime.yaml").read_text())
    assert runtime["environment_kwargs"]["train_trajectory_dir"] == str(tmp_path / "trajectories")
    assert runtime["rollout_server_configs"] == [
        {"url": f"http://ng-vllm-{i}:8000", "group_host": "ng-trainer"} for i in range(1, servers + 1)
    ]
    assert runtime["rollout_sync_topology"] == "per_server"
    if family == "gpt-oss":
        assert runtime["force_chat_template"] is True
        assert runtime["chat_template"].endswith("gpt-oss-harmony.jinja")
    window = load_budget_preregistration().raise_rule.serving_window
    for server in jobs[:-1]:
        assert server["gpus"] == 1
        assert "MODAL_TOKEN_ID" not in server["secret_names"]
        assert "--tensor-parallel-size 1" in server["argv"][-1]
        server_argv = shlex.split(server["argv"][-1].rsplit("\nexec ", 1)[1])
        assert int(eval_matrix.option(server_argv, "--max-model-len")) == window
        if family == "gpt-oss":
            assert "VLLM_ENABLE_R3=1" in server["argv"]
            for option in (
                "--enable-return-routed-experts",
                "--tool-parser-plugin",
                "--reasoning-parser-plugin",
                "gpt-oss-harmony.jinja",
            ):
                assert option in server["argv"][-1]
        else:
            assert "--tool-call-parser hermes" in server["argv"][-1]
            assert "--enable-return-routed-experts" not in server["argv"][-1]
    with pytest.raises(ValueError, match="commit"):
        hf.build_jobs(
            config,
            root=tmp_path,
            family=family,
            origin=ORIGIN,
            commit="main",
            group="tread-test",
            bucket="org/private",
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
