"""Check offline evaluation and hosted launch contracts without submitting jobs."""

import dataclasses
import hashlib
import json
import re
import runpy
import shlex
import shutil
import subprocess
import sys
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from halo.configs.rollout_arguments import RolloutSamplingArguments
from halo.entrypoints.run_setup import _validate_output_dir
from scripts.tread import eval_matrix, modal_app
from scripts.tread import launch_hf_online_grpo as hf
from tread_quant import whitecircle_calibration
from tread_quant.budgets import load_budget_preregistration
from tread_quant.gate_policy import tree_sha256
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
        assert [eval_matrix.option(run["argv"], "--seed") for run in server["runs"]] == ["0", "1", "2"]
        assert not any("seed" in json.loads(run["env"]["HALO_EVAL_EXTRA_BODY"]) for run in server["runs"])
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
    assert job["secret_names"] == ["tread-hub", "tread-vllm"]
    assert job["hf_secret"] == "tread-hub"
    assert job["output"] == "/outputs/test"


def test_modal_gpt_oss_engine_serves_the_checkout_parser_not_the_baked_one(tmp_path):
    job = modal_app.build_spec(
        "eval", gpu="H100", commit=PIN, output_name="e", family="gpt-oss", vllm_secret="tread-vllm",
        model="openai/gpt-oss-20b", dataset="tread_quant/data/dev.jsonl", manifest="/outputs/items.jsonl",
    )  # fmt: skip
    plugin = eval_matrix.option(job["server_argv"], "--tool-parser-plugin")
    assert plugin == "/workspace/docker/vllm/plugins/gpt_oss_text_tool_parser.py"
    assert modal_app.eval_launch_binding(job)["family"] == "gpt-oss"


def test_modal_general_retention_serves_one_named_arm_over_the_dev_panel_only(tmp_path, monkeypatch):
    model = tmp_path / "export"
    model.mkdir()
    (model / "config.json").write_text("{}")
    options = {"gpu": "H100", "commit": PIN, "output_name": "gen", "family": "qwen", "vllm_secret": "tread-vllm"}
    job = modal_app.build_spec("eval", model=str(model), general=True, **options)
    assert (job["dataset"], job["split"], job["seeds"], job["manifest"]) == (
        "tread_quant/general/data/dev.jsonl",
        "dev",
        [1729],
        None,
    )
    # The summary names each arm by the model the evaluator requested, so the server must answer to the checkpoint.
    assert eval_matrix.option(job["server_argv"], "--served-model-name") == str(model)
    assert modal_app.eval_launch_binding(job)["served_model"] == str(model)
    for fault in (
        {"dataset": "tread_quant/general/data/locked.jsonl"},
        {"manifest": "/outputs/items.jsonl"},
        {"prompt": "tread_quant/prompts/methodology.txt"},
        {"keep_reasoning": True},
        {"split": "final"},
    ):
        with pytest.raises(ValueError, match="general"):
            modal_app.build_spec("eval", model=str(model), general=True, **options, **fault)
    for tampered in ({"dataset": "tread_quant/general/data/locked.jsonl"}, {"split": "final"}, {"seeds": [0]}):
        with pytest.raises(ValueError, match="evaluation launch"):
            modal_app.eval_launch_binding({**job, **tampered})

    commands = []
    (output := tmp_path / "out").mkdir()
    (output / "launch.json").write_text("{}")

    def evaluator(argv, *, env, check):
        commands.append((argv, env))
        Path(argv[argv.index("--save_trajectories") + 1]).write_text("trajectory\n")

    monkeypatch.setattr(modal_app.subprocess, "run", evaluator)
    modal_app._run_general(job, "https://engine", output)
    ((argv, env),) = commands
    option = lambda name: argv[argv.index(name) + 1]  # noqa: E731
    assert (option("--env_type"), option("--split"), option("--model")) == ("tread_general", "dev", str(model))
    assert json.loads(option("--env_kwargs")) == {"panel_set": "dev", "seed": 1729, "grader_backend": "halo:modal"}
    assert (option("--dataset"), option("--base_url"), option("--max_turns")) == (
        "tread_quant/general/data/dev.jsonl",
        "https://engine/v1",
        "10",
    )
    assert [float(option(f"--{k}")) for k in ("temperature", "top_p", "max_tokens")] == [0, 1, 8192]
    assert json.loads(env["HALO_EVAL_EXTRA_BODY"]) == {} and option("--seed") == "1729"
    assert not any("locked" in arg for arg in argv)
    arm = json.loads((output / "arm.json").read_text())
    assert arm["schema"] == modal_app.GENERAL_ARM_SCHEMA != modal_app.ARM_SCHEMA
    assert arm["checkpoint_pin"].startswith("tree-sha256:") and arm["seeds"] == [1729]
    assert arm["trajectories"] == {"1729": hashlib.sha256(b"trajectory\n").hexdigest()}


def test_modal_general_preview_is_admitted_on_the_eval_route(offline_launcher, monkeypatch, capsys):
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(_pricing("modal-eval")))
    args = [
        *("eval", "--gpu", "B200", "--output-name", "gen", "--timeout", "3600", "--workspace", "research"),
        *("--general", "--family", "qwen", "--vllm-secret", "tread-vllm", "--model", "/outputs/export/model"),
    ]
    _run_launcher(monkeypatch, modal_app, args, "--max-usd", "60", "--pricing", str(price))
    job = json.loads(capsys.readouterr().out)
    assert job["panel"] == "general" and job["gpu"] == "B200"
    assert {name: Decimal(cost) for name, cost in job["spend_admission"]["allocations_usd"].items()} == {
        "server": Decimal("7.5"),  # (3600 s run + 900 s startup) at $6/h
        "server-cpu": Decimal("15"),  # 8 sandbox cores x 1.25 h x $1.5
        "server-memory": Decimal("24"),  # 64 GiB x 1.25 h x $0.3
        "evaluator-cpu": Decimal("6"),  # 4 nonpreemptible cores x 1 h x $1.5
        "evaluator-memory": Decimal("2.4"),  # 8 GiB x 1 h x $0.3
    }


def test_modal_smoke_routes_run_the_fit_checks_on_the_volume_artifacts(
    offline_launcher, monkeypatch, capsys, tmp_path
):
    fit = {
        "track": "ft-hf",
        "export": "/outputs/exp/model",
        "output_name": "smoke",
        "commit": PIN,
        "gpu": "B200",
        "timeout": 3600,
    }
    weights = modal_app.build_spec("smoke-weights", run="/outputs/fit/training", steps=11, **fit)
    assert weights["gpu"] == "B200" and weights["env"]["HF_HUB_OFFLINE"] == "1"
    assert weights["argv"] == [
        *("python", "-m", "scripts.tread.fit_export_smoke", "weights", "--track", "ft-hf"),
        *("--run", "/outputs/fit/training", "--steps", "11", "--export", "/outputs/exp/model"),
        *("--out", "/outputs/smoke/weights.json"),
    ]
    golden = modal_app.build_spec(
        "smoke-golden", weights="/outputs/smoke/weights.json", vllm_secret="tread-vllm", startup_timeout=600, **fit
    )
    # The golden check requires /models to name the tested directory as both the served ID and the root.
    assert (
        golden["server_argv"][2] == eval_matrix.option(golden["server_argv"], "--served-model-name") == fit["export"]
    )
    assert golden["family"] == "qwen" and golden["hf_secret"] is None
    for kind, extra in (
        ("smoke-weights", {"run": "/outputs/fit/training", "steps": 11}),
        ("smoke-golden", {"weights": "/outputs/smoke/weights.json", "vllm_secret": "tread-vllm"}),
    ):
        for fault in (
            {"export": "/tmp/model"},
            {"export": "/outputs/../tmp/model"},
            {"track": "other"},
            {"gpus": 2},
            {"hf_secret": "tread-hub"},
            *({"steps": 0}, {"vllm_secret": "tread-vllm"}) * (kind == "smoke-weights"),
            *({"weights": "/tmp/weights.json"}, {"vllm_secret": None}) * (kind == "smoke-golden"),
        ):
            with pytest.raises(ValueError):
                modal_app.build_spec(kind, **{**fit, **extra, **fault})
    price = offline_launcher.with_name("pricing.json")
    for route, job, cost in (("weights", weights, "16.4"), ("golden", golden, "51.8")):
        price.write_text(json.dumps(_pricing(f"modal-smoke-{route}")))
        args = ["smoke-" + route, "--gpu", "B200", "--track", "ft-hf", "--export", "/outputs/exp/model"]
        args += ["--output-name", "smoke", "--workspace", "research", "--timeout", "3600"]
        args += (
            ["--run", "/outputs/fit/training", "--steps", "11"]
            if route == "weights"
            else [
                *(
                    "--weights",
                    "/outputs/smoke/weights.json",
                    "--vllm-secret",
                    "tread-vllm",
                    "--startup-timeout",
                    "600",
                )
            ]
        )
        _run_launcher(monkeypatch, modal_app, args, "--max-usd", "60", "--pricing", str(price))
        out = json.loads(capsys.readouterr().out)
        assert (
            out["argv" if route == "weights" else "server_argv"]
            == job["argv" if route == "weights" else "server_argv"]
        )
        assert sum(Decimal(v) for v in out["spend_admission"]["allocations_usd"].values()) == Decimal(cost)
    with pytest.raises(ValueError, match="tested export"):
        modal_app.run_modal(
            {**golden, "server_argv": [*golden["server_argv"], "--trust-remote-code"]},
            cache_volume="tread-hf-cache",
            output_volume="tread-runs",
            root=tmp_path,
            workspace="research",
            max_usd="70",
            pricing=price,
        )


def test_modal_golden_grades_through_modal_sandboxes_on_the_tunnel(monkeypatch, tmp_path):
    job = {"weights": "/outputs/smoke/weights.json"}
    commands = []
    monkeypatch.setattr(modal_app.subprocess, "run", lambda argv, check: commands.append(argv))
    modal_app._run_golden(job, "https://abc.r1.modal.host", tmp_path)
    (argv,) = commands
    assert argv[:5] == ["python", "-m", "scripts.tread.fit_export_smoke", "golden", "--weights"]
    assert argv[argv.index("--base-url") + 1] == "https://abc.r1.modal.host/v1"
    assert argv[argv.index("--sandbox") + 1] == "modal"
    assert argv[argv.index("--out") + 1] == str(tmp_path / "golden.json")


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
            assert " docker/vllm/plugins/gpt_oss_text_tool_parser.py " in server["argv"][-1]
            assert "/opt/gpt_oss_text_tool_parser.py" not in server["argv"][-1]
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


@pytest.fixture
def offline_launcher(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("provider contact, staging or credential access before monetary admission")

    monkeypatch.setattr(hf.subprocess, "run", unexpected)
    monkeypatch.setattr(hf, "os", SimpleNamespace(environ=SimpleNamespace(get=unexpected)))
    monkeypatch.setitem(sys.modules, "modal", None)
    monkeypatch.setattr(modal_app, "stage_checkout", unexpected)
    monkeypatch.setattr(modal_app, "get_checkout_pin", lambda *args, **kwargs: (PIN, False))
    monkeypatch.setattr(hf, "ROOT", tmp_path)
    config = tmp_path / "grpo.yaml"
    config.write_text("environment_type: tread_quant\nenvironment_kwargs: {sandbox_backend: modal}\n")
    return config


def _run_launcher(monkeypatch, launcher, args, *flags):
    monkeypatch.setattr(sys, "argv", [launcher.__name__, *args, *flags])
    launcher.main()


def _hf_args(config, family="qwen"):
    return [
        "--config",
        str(config),
        "--family",
        family,
        "--model",
        "/outputs/staged-sft",
        "--commit",
        PIN,
        "--origin",
        ORIGIN,
        "--bucket",
        "team/data",
        "--group",
        "test",
        "--namespace",
        "team",
        "--sandbox-workspace",
        "sandboxes",
        "--trainer-timeout",
        "59s",
        "--server-timeout",
        "61s",
    ]


def _modal_args(kind):
    if kind == "stage-weights":
        return [kind, "--model", "Qwen/Qwen3-4B-Instruct-2507", "--workspace", "research", "--timeout", "3600"]
    if kind == "convert-bf16":
        return [kind, "--output-name", "test", "--workspace", "research", "--timeout", "3600"]
    if kind == "merge":
        run = ["--output-name", "test", "--workspace", "research", "--timeout", "3600"]
        blend = ["--base", "/outputs/b/model", "--checkpoint", "/outputs/c/model", "--retention", "/outputs/g.json"]
        return [kind, *blend, "--source-stage", "warm-start", "--note", "exploratory", *run]
    if kind == "export":
        checkpoint = "/outputs/sft/training/checkpoint-3"
        run = ["--output-name", "test", "--workspace", "research", "--timeout", "3600"]
        return [kind, "--track", "ft-hf", "--checkpoint", checkpoint, *run]
    if kind == "replay":
        run = ["--gpu", "B200", "--output-name", "test", "--timeout", "3600", "--startup-timeout", "600"]
        return [kind, *run, "--workspace", "research", "--rows-per-source", "7", "--vllm-secret", "tread-vllm"]
    common = [kind, "--gpu", "B200", "--gpus", "2", "--output-name", "test", "--timeout", "3600"]
    if kind not in ("eval", "rollout"):
        return [*common, "--config", "/outputs/train.yaml", "--workspace", "research"]
    return [
        *common,
        *(("--samples", "2", "--split", "train") if kind == "rollout" else ()),
        "--workspace",
        "research",
        "--startup-timeout",
        "600",
        "--model",
        "openai/gpt-oss-20b",
        "--family",
        "gpt-oss",
        "--dataset",
        "/outputs/dev.jsonl",
        "--manifest",
        "/outputs/dev.manifest.jsonl",
        "--vllm-secret",
        "tread-vllm",
    ]


def _rate(provider, account, resource, usd_per_hour, attempts=1):
    return {
        "provider": provider,
        "account": account,
        "resource": resource,
        "usd_per_hour": usd_per_hour,
        "attempts": attempts,
        "provenance": "synthetic-quote",
    }


def _ceiling(provider, account, usd, *covers):
    return {
        "provider": provider,
        "account": account,
        "provider_gross_usd": usd,
        "covers": list(covers),
        "t02_evidence": "synthetic-t02",
        "t82_evidence": "synthetic-t82",
    }


def _host_rates(suffix):  # USD per core-hour and GiB-hour; the sandbox class bills 3x
    cpu, memory = (1.5, 0.3) if suffix else (0.5, 0.1)
    return [_rate("modal", "research", "CPU" + suffix, cpu), _rate("modal", "research", "MEM-GiB" + suffix, memory)]


def _pricing(route):
    if route == "hf-online-grpo":
        rates = [_rate("hf", "team", "H200", 6)]
        ceilings = [
            _ceiling("hf", "team", 0.32, "jobs-overhead", "bucket:team/data"),
            _ceiling("modal", "sandboxes", 0.03, "trainer-sandboxes"),
        ]
    elif route == "modal-stage-weights":
        rates = _host_rates("-sandbox")
        ceilings = [_ceiling("modal", "research", 2, "app-overhead", "volume:tread-hf-cache")]
    elif route in ("modal-export", "modal-convert-bf16", "modal-merge"):
        rates = _host_rates("-sandbox")
        ceilings = [_ceiling("modal", "research", 2, "app-overhead", "volume:tread-hf-cache", "volume:tread-runs")]
    else:
        rates = [_rate("modal", "research", "B200", 6)]
        ceilings = [
            _ceiling("modal", "research", 11, "app-overhead", "volume:tread-hf-cache", "volume:tread-runs"),
        ]
        serves = route in ("modal-eval", "modal-rollout", "modal-replay", "modal-smoke-golden")
        rates += _host_rates("-sandbox" if serves else "")
        if serves and route != "modal-replay":
            ceilings[0]["covers"].append("eval-sandboxes")
    return {"schema": "tread-launch-pricing/1", "route": route, "rates": rates, "ceilings": ceilings}


@pytest.mark.parametrize(
    "route",
    [
        "modal-eval",
        "modal-rollout",
        "modal-replay",
        "modal-stage-weights",
        "modal-sft",
        "modal-offline-grpo",
        "hf-online-grpo",
    ],
)
@pytest.mark.parametrize("cap", [None, "nan", "inf", "-inf", "0", "-0.01", "not-a-quote"])
def test_execution_refuses_invalid_cap_without_side_effects(route, cap, offline_launcher, monkeypatch, capsys):
    launcher, args = (
        (hf, _hf_args(offline_launcher))
        if route == "hf-online-grpo"
        else (modal_app, _modal_args(route.removeprefix("modal-")))
    )
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(_pricing(route)))
    flags = ["--execute", "--pricing", str(price)]
    if cap is not None:
        flags.extend(["--max-usd", cap])
    with pytest.raises(SystemExit) as error:
        _run_launcher(monkeypatch, launcher, args, *flags)
    assert error.value.code == 2
    assert "--max-usd" in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("route", ["modal-eval", "hf-online-grpo"])
@pytest.mark.parametrize(
    "fault,message",
    [
        ("over-budget", "exceeds"),
        ("missing-price", "--pricing"),
        ("malformed", "JSON"),
        ("duplicate-keys", "duplicate"),
        ("wrong-route", "route"),
        ("wrong-provider", "rate"),
        ("wrong-account", "rate"),
        ("wrong-resource", "rate"),
        ("missing-rate", "rate"),
        ("nonfinite-rate", "usd_per_hour"),
        ("zero-rate", "usd_per_hour"),
        ("invalid-attempts", "attempts"),
        ("unproven-rate", "provenance"),
        ("missing-ceiling", "ceiling"),
        ("wrong-ceiling-scope", "ceiling"),
        ("unproven-ceiling", "t82_evidence"),
        ("invalid-ceiling", "provider_gross_usd"),
        ("unbounded", "timeout"),
        ("missing-account", "workspace|namespace"),
    ],
)
def test_invalid_pricing_never_stages_reads_credentials_or_submits(
    route, fault, message, offline_launcher, monkeypatch, capsys
):
    is_hf = route == "hf-online-grpo"
    launcher, args = (hf, _hf_args(offline_launcher)) if is_hf else (modal_app, _modal_args("eval"))
    payload = _pricing(route)
    rate, ceiling = payload["rates"][0], payload["ceilings"][-1]
    cap = ("0.34" if is_hf else "58.79") if fault == "over-budget" else "20"
    if fault == "wrong-route":
        payload["route"] = "modal-offline-grpo"
    elif fault == "wrong-provider":
        rate["provider"] = "wrong-provider"
    elif fault == "wrong-account":
        rate["account"] = "wrong-account"
    elif fault == "wrong-resource":
        rate["resource"] = "wrong-resource"
    elif fault == "missing-rate":
        payload["rates"].pop()
    elif fault == "nonfinite-rate":
        rate["usd_per_hour"] = float("inf")
    elif fault == "zero-rate":
        rate["usd_per_hour"] = 0
    elif fault == "invalid-attempts":
        rate["attempts"] = True
    elif fault == "unproven-rate":
        rate["provenance"] = ""
    elif fault == "missing-ceiling":
        payload["ceilings"].pop()
    elif fault == "wrong-ceiling-scope":
        ceiling["covers"] = ["unrelated-service"]
    elif fault == "unproven-ceiling":
        ceiling.pop("t82_evidence")
    elif fault == "invalid-ceiling":
        ceiling["provider_gross_usd"] = "NaN"
    elif fault == "unbounded":
        timeout = "--server-timeout" if is_hf else "--startup-timeout"
        args[args.index(timeout) + 1] = "0"
    elif fault == "missing-account":
        flag = "--namespace" if is_hf else "--workspace"
        index = args.index(flag)
        del args[index : index + 2]
    text = json.dumps(payload)
    if fault == "duplicate-keys":
        text = text[:-1] + f',"route":{json.dumps(route)}}}'
    price = offline_launcher.with_name("pricing.json")
    price.write_text("{" if fault == "malformed" else text)
    flags = [] if fault == "missing-price" else ["--pricing", str(price)]
    with pytest.raises(SystemExit) as error:
        _run_launcher(monkeypatch, launcher, args, "--execute", "--max-usd", cap, *flags)
    assert error.value.code == 2
    assert re.search(message, capsys.readouterr().err.splitlines()[-1])


def test_preview_needs_no_pricing_namespace_or_credentials(offline_launcher, monkeypatch, capsys):
    _run_launcher(monkeypatch, modal_app, _modal_args("sft")[:-2])
    modal = json.loads(capsys.readouterr().out)
    assert modal["gpu"] == "B200:2" and modal["cache_volume"] == "tread-hf-cache"
    assert "spend_admission" not in modal
    args = _hf_args(offline_launcher)
    del args[args.index("--namespace") : args.index("--trainer-timeout")]
    _run_launcher(monkeypatch, hf, args)
    jobs = json.loads(capsys.readouterr().out)
    assert [job["alias"] for job in jobs] == ["vllm-1", "trainer"]
    assert all("--namespace" not in job["argv"] for job in jobs)


@pytest.mark.parametrize(
    "family,attempts,cap,flavors,compute",
    [
        ("qwen", 1, "0.35", ["h200", "h200"], "0.30"),
        ("qwen", 2, "0.63", ["h200", "h200"], "0.60"),
        ("gpt-oss", 1, "0.63", ["h200", "h200", "h200x2"], "0.60"),
    ],
)
def test_hf_submits_all_and_only_reserved_jobs_at_cap(
    family, attempts, cap, flavors, compute, offline_launcher, monkeypatch, capsys
):
    payload = _pricing("hf-online-grpo")
    payload["rates"][0]["attempts"] = attempts
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(payload))
    submitted = []
    monkeypatch.setattr(hf.subprocess, "run", lambda argv, **kwargs: submitted.append(argv))
    fake_credentials = dict.fromkeys((hf.GIT_SECRET, *hf.SANDBOX_SECRETS), "offline-fixture")
    monkeypatch.setattr(hf, "os", SimpleNamespace(environ=fake_credentials))
    _run_launcher(
        monkeypatch, hf, _hf_args(offline_launcher, family), "--execute", "--max-usd", cap, "--pricing", str(price)
    )
    receipt = json.loads(capsys.readouterr().out.splitlines()[0])
    assert Decimal(receipt["max_usd"]) == Decimal(receipt["reserved_usd"]) == Decimal(cap)
    assert sum(map(Decimal, receipt["allocations_usd"].values())) == Decimal(compute)
    assert [eval_matrix.option(argv, "--flavor") for argv in submitted] == flavors
    assert [eval_matrix.option(argv, "--timeout") for argv in submitted] == ["61s"] * (len(flavors) - 1) + ["59s"]
    assert all(eval_matrix.option(argv, "--namespace") == "team" for argv in submitted)
    assert all("offline-fixture" not in arg for argv in submitted for arg in argv)


@pytest.mark.parametrize("dependency", ["bucket", "reward", "private-hub"])
def test_hf_paid_dependencies_require_their_own_billing_scope(dependency, offline_launcher, monkeypatch, capsys):
    payload = _pricing("hf-online-grpo")
    price = offline_launcher.with_name("pricing.json")
    args = _hf_args(offline_launcher)
    if dependency == "reward":
        with offline_launcher.open("a") as config:
            config.write("rewards: [{source: whitecircle}]\n")
        calibration = offline_launcher.with_name("calibration.json")
        calibration.write_text("{}")
        monkeypatch.setattr(whitecircle_calibration, "apply_calibration", lambda terms, receipt: None)

        class Deployment(dict):
            def get(self, key, *args):
                pytest.fail("secret read before the reward ceiling was checked")

        monkeypatch.setattr(hf, "os", SimpleNamespace(environ=Deployment(WHITECIRCLE_ENVIRONMENT_ID="env-test")))
        args.extend(["--calibration-receipt", str(calibration)])
        required = _ceiling("whitecircle", "env-test", 0.10, "reward:us")
    elif dependency == "bucket":
        args[args.index("--bucket") + 1] = "storage-owner/data"
        payload["ceilings"][0]["covers"].remove("bucket:team/data")
        required = _ceiling("hf", "storage-owner", 0.10, "bucket:storage-owner/data")
    else:
        args.extend(["--with-hf-secret", "--hub-account", "hub-owner"])
        required = _ceiling("hf", "hub-owner", 0.10, "private-hub:HF_TOKEN")
    price.write_text(json.dumps(payload))
    budget = ["--max-usd", "0.45", "--pricing", str(price)]
    with pytest.raises(SystemExit) as error:
        _run_launcher(monkeypatch, hf, args, "--execute", *budget)
    assert error.value.code == 2
    assert "ceiling" in capsys.readouterr().err.splitlines()[-1]

    payload["ceilings"].append(required)
    price.write_text(json.dumps(payload))
    _run_launcher(monkeypatch, hf, args, *budget)
    receipt = json.loads(capsys.readouterr().out)["spend_admission"]
    assert Decimal(receipt["reserved_usd"]) == Decimal("0.45")


def test_hf_launcher_dispatches_full_view_calibration_receipt(offline_launcher, monkeypatch, capsys):
    with offline_launcher.open("a") as config:
        config.write("rewards: [{source: whitecircle}]\n")
    calibration = offline_launcher.with_name("calibration-full.json")
    calibration.write_text(json.dumps({"schema": "tread-whitecircle-full/1"}))
    called = []
    monkeypatch.setattr(
        hf,
        "os",
        SimpleNamespace(
            environ={
                "WHITECIRCLE_ENVIRONMENT_ID": "env-test",
                "WHITECIRCLE_POLICY_IDS": "pid-1,pid-2",
                "WHITECIRCLE_REGION": "us",
                "WHITECIRCLE_API_KEY": "wc-test",
            }
        ),
    )
    from tread_quant import whitecircle_full  # noqa: PLC0415

    monkeypatch.setattr(whitecircle_full, "apply_full_calibration", lambda terms, rec: called.append(rec["schema"]))
    price = offline_launcher.with_name("pricing.json")
    payload = _pricing("hf-online-grpo")
    payload["ceilings"].append(_ceiling("whitecircle", "env-test", 0.10, "reward:us"))
    price.write_text(json.dumps(payload))
    args = [*_hf_args(offline_launcher), "--calibration-receipt", str(calibration)]
    _run_launcher(monkeypatch, hf, args, "--max-usd", "0.45", "--pricing", str(price))
    receipt = json.loads(capsys.readouterr().out)
    assert called == ["tread-whitecircle-full/1"] and receipt["jobs"]


def test_hf_reservation_never_rounds_down_a_budget_comparison(offline_launcher, monkeypatch, capsys):
    payload = _pricing("hf-online-grpo")
    payload["rates"][0]["usd_per_hour"] = "6.00000000000000000000000000001"
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(payload))
    with pytest.raises(SystemExit) as error:
        _run_launcher(
            monkeypatch,
            hf,
            _hf_args(offline_launcher, "gpt-oss"),
            "--execute",
            "--max-usd",
            "0.63",
            "--pricing",
            str(price),
        )
    assert error.value.code == 2
    assert "exceeds" in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize("source", ["judge", "reward_model"])
def test_hf_refuses_other_external_rewards_before_submission(source, offline_launcher, monkeypatch, capsys):
    with offline_launcher.open("a") as config:
        config.write(f"rewards: [{{source: {source}}}]\n")
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(_pricing("hf-online-grpo")))
    with pytest.raises(SystemExit) as error:
        _run_launcher(
            monkeypatch, hf, _hf_args(offline_launcher), "--execute", "--max-usd", "10", "--pricing", str(price)
        )
    assert error.value.code == 2
    assert "external reward" in capsys.readouterr().err.splitlines()[-1]


@pytest.mark.parametrize(
    "kind,cap",
    [
        ("sft", "32.8"),
        ("offline-grpo", "32.8"),
        ("eval", "58.8"),
        ("rollout", "58.8"),
        ("replay", "65.0"),
        ("stage-weights", "4.2"),
        ("export", "15.6"),
        ("convert-bf16", "15.6"),
        ("merge", "15.6"),
    ],
)
def test_modal_at_cap_binds_real_runtime_bounds_without_creating_volumes(
    kind, cap, offline_launcher, monkeypatch, capsys
):
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(_pricing(f"modal-{kind}")))
    observations = {"volumes": []}

    def volume(name, *, create_if_missing, **kwargs):
        assert create_if_missing is False
        observations["volumes"].append(name)
        return SimpleNamespace(commit=lambda: observations.update(committed=name))

    def function(**kwargs):
        observations["function"] = kwargs

        def decorator(fn):
            def remote(spec, *args):
                observations["remote"] = spec
                if kind == "stage-weights":
                    return fn(spec, *args)

            return SimpleNamespace(remote=remote)

        return decorator

    def sandbox(*args, **kwargs):
        observations["sandbox"] = kwargs
        return SimpleNamespace(tunnels=lambda: {8000: SimpleNamespace(url="offline")}, terminate=lambda: None)

    image = SimpleNamespace()
    image.entrypoint = image.run_commands = image.env = image.add_local_dir = lambda *args, **kwargs: image
    image.pip_install = lambda *args, **kwargs: image
    image.add_local_file = lambda *args, **kwargs: observations.setdefault("engine_files", []).append(args[1]) or image
    api = SimpleNamespace(
        App=lambda name: SimpleNamespace(function=function, run=lambda **kwargs: nullcontext()),
        Volume=SimpleNamespace(from_name=volume),
        Secret=SimpleNamespace(from_name=lambda name, *, required_keys=(): (name, tuple(required_keys))),
        Image=SimpleNamespace(from_registry=lambda name: image, debian_slim=lambda **kwargs: image),
        Sandbox=SimpleNamespace(create=sandbox),
        enable_output=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "modal", api)
    monkeypatch.setattr(modal_app, "stage_checkout", lambda *args, **kwargs: "snapshot")
    monkeypatch.setattr(modal_app, "wait_for_server", lambda *args, **kwargs: None)
    if kind == "stage-weights":

        def download(model, *, revision, cache_dir, token, ignore_patterns):
            assert token is False
            assert model == "Qwen/Qwen3-4B-Instruct-2507"
            assert revision == "cdbee75f17c01a7cc42f958dc650907174af0554"
            assert {"original/*", "metal/*"} <= set(ignore_patterns)
            return f"{cache_dir}/models--{model.replace('/', '--')}/snapshots/{revision}"

        monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    _run_launcher(monkeypatch, modal_app, _modal_args(kind), "--execute", "--max-usd", cap, "--pricing", str(price))
    lines = capsys.readouterr().out.splitlines()
    receipt = json.loads(lines[0])
    assert Decimal(receipt["max_usd"]) == Decimal(receipt["reserved_usd"]) == Decimal(cap)
    assert observations["remote"]["spend_admission"] == receipt
    assert observations["function"]["timeout"] == 3600
    if kind == "stage-weights":
        assert observations["function"].get("gpu") is None
        assert observations["volumes"] == ["tread-hf-cache"]
        assert observations["committed"] == "tread-hf-cache"
        assert "sandbox" not in observations
        assert lines[-1] == (
            "/hf-cache/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554"
        )
        return
    cpu_only = kind in ("eval", "rollout", "replay", "export", "convert-bf16", "merge")
    assert observations["function"]["gpu"] == (None if cpu_only else "B200:2")
    assert observations["volumes"] == ["tread-hf-cache", "tread-runs"]
    assert observations["function"]["nonpreemptible"] is cpu_only
    assert {key: observations["function"][key] for key in ("cpu", "memory")} == {
        "eval": {"cpu": (2, 4), "memory": (4096, 8192)},
        "rollout": {"cpu": (2, 4), "memory": (4096, 8192)},
        "replay": {"cpu": (2, 8), "memory": (8192, 32768)},
        "export": {"cpu": (2, 4), "memory": (8192, 32768)},
        "convert-bf16": {"cpu": (2, 4), "memory": (8192, 32768)},
        "merge": {"cpu": (2, 4), "memory": (8192, 32768)},
    }.get(kind, {"cpu": (2, 16), "memory": (8192, 131072)})
    if kind == "merge":
        argv = observations["remote"]["argv"]
        assert argv[3:5] == ["materialize", "--base"] and "--approved-retention-caps" in argv
        assert argv[argv.index("--out") + 1] == "/outputs/test/blends"
    if kind == "convert-bf16":
        command = observations["remote"]["argv"][-1]
        snapshot = "models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
        assert f"--source /hf-cache/hub/{snapshot} --out /outputs/test/model && " in command
        assert command.endswith("--verify /outputs/test/model")
    if kind in ("eval", "rollout", "replay"):
        assert observations["sandbox"]["timeout"] == 4200
        # The engine sandbox holds no checkout: it receives the reviewed parser at the path its command names.
        assert observations["engine_files"] == ["/workspace/docker/vllm/plugins/gpt_oss_text_tool_parser.py"]
        assert observations["sandbox"]["gpu"] == ("B200" if kind == "replay" else "B200:2")
        assert receipt["accounts"] == [{"provider": "modal", "account": "research", "reserved_usd": cap}]
        assert (
            observations["function"]["secrets"]
            == observations["sandbox"]["secrets"]
            == [("tread-vllm", ("VLLM_API_KEY",))]
        )
        server = 7 if kind == "replay" else 14
        host = (  # replay's evaluator holds one process per shard, so it runs 8 cores and 32 GiB
            {"evaluator-cpu": 12, "evaluator-memory": "9.6"}
            if kind == "replay"
            else {"evaluator-cpu": 6, "evaluator-memory": "2.4"}
        )
        assert {name: Decimal(cost) for name, cost in receipt["allocations_usd"].items()} == {
            "server": server,
            "server-cpu": 14,  # 8 cores x 7/6 h x $1.5
            "server-memory": Decimal("22.4"),  # 64 GiB x 7/6 h x $0.3
            **{name: Decimal(cost) for name, cost in host.items()},
        }
    if kind == "replay":
        assert observations["remote"]["rows_per_source"] == 7 and observations["remote"]["output"] == "/outputs/test"


def test_modal_replay_serves_the_eval_gpt_oss_recipe_and_regenerates_replay_on_the_tunnel(tmp_path, monkeypatch):
    options = {"gpu": "B200", "commit": PIN, "output_name": "rep", "vllm_secret": "tread-vllm"}
    job = modal_app.build_spec("replay", rows_per_source=50, timeout=3600, startup_timeout=600, **options)
    evaluation = modal_app.build_spec(
        "eval",
        model="openai/gpt-oss-20b",
        family="gpt-oss",
        dataset="/outputs/d.jsonl",
        manifest="/outputs/m",
        **options,
    )
    assert job["server_argv"] == evaluation["server_argv"] and job["server_env"] == evaluation["server_env"]
    assert job["gpu"] == "B200" and job["hf_secret"] is None and job["secret_names"] == ["tread-vllm"]
    for fault in (
        {"gpus": 2},
        {"hf_secret": "tread-hub"},
        {"vllm_secret": None},
        {"rows_per_source": 0},
        {"replay_shards": 0},
        {"replay_shards": 17},
        {"replay_abstention_fraction": "3/2"},
        {"replay_source": ["Other/data"]},
        {"replay_source": ["OpenAssistant/oasst1"] * 2},
    ):
        with pytest.raises(ValueError, match="replay needs"):
            modal_app.build_spec("replay", **{"rows_per_source": 50, **options, **fault})
    with pytest.raises(ValueError, match="replay needs"):
        modal_app.build_spec("replay", **options)

    sources = json.loads((modal_app.ROOT / "tread_quant/replay_sources.json").read_text())["sources"]
    assert job["replay_sources"] == [s["hub_id"] for s in sources] and job["replay_shards"] == 1
    downloads, commands = [], []
    output = tmp_path / "rep"
    output.mkdir()

    class FakeProc:
        def __init__(self, argv):
            self.args = argv
            commands.append(argv)
            hub = eval_matrix.option(argv, "--source")
            Path(eval_matrix.option(argv, "--out")).write_text(json.dumps({"item_id": f"replay:{hub}@r:{hub}"}) + "\n")

        def wait(self):
            return 0

    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda hub, **kwargs: downloads.append((hub, kwargs)))
    monkeypatch.setattr(modal_app.subprocess, "Popen", FakeProc)
    modal_app._run_replay({**job, "cwd": str(modal_app.ROOT)}, "https://abc.r1.modal.host", output)
    assert [(hub, kwargs["revision"], kwargs["allow_patterns"]) for hub, kwargs in downloads] == [
        (s["hub_id"], s["revision"], s["files"]) for s in sources
    ]
    assert all(k["repo_type"] == "dataset" and k["token"] is False for _, k in downloads)
    snapshot = "/hf-cache/hub/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee"
    expected = {
        "--track": "ft-gpt-oss",
        "--mode": "generate",
        "--tokenizer": snapshot,
        "--rows-per-source": "50",
        "--base-url": "https://abc.r1.modal.host/v1",
        "--model": eval_matrix.option(job["server_argv"], "--served-model-name"),
        "--api-key-env": "VLLM_API_KEY",
    }
    assert [eval_matrix.option(argv, "--source") for argv in commands] == [s["hub_id"] for s in sources]
    assert {eval_matrix.option(argv, "--shard") for argv in commands} == {"0/1"}
    for argv in commands:
        assert argv[:3] == ["python", "-m", "tread_quant.replay"]
        assert {flag: eval_matrix.option(argv, flag) for flag in expected} == expected
        assert eval_matrix.option(argv, "--abstention-fraction") == "0" and eval_matrix.option(argv, "--seed") == "42"
    merged = (output / "oss-replay.jsonl").read_text().splitlines()
    assert len(merged) == len(sources) and sorted(output.iterdir()) == [output / "oss-replay.jsonl"]

    # A failed source leaves no merged file.
    (output / "oss-replay.jsonl").unlink()
    monkeypatch.setattr(FakeProc, "wait", lambda self: 1 if "NousResearch" in str(self.args) else 0)
    with pytest.raises(subprocess.CalledProcessError):
        modal_app._run_replay({**job, "cwd": str(modal_app.ROOT)}, "https://abc.r1.modal.host", output)
    assert not (output / "oss-replay.jsonl").exists()
    monkeypatch.setattr(FakeProc, "wait", lambda self: 0)

    # A prompt repeated across shards keeps its first row in (source, shard) order; later copies are dropped.
    class SharedPrompt(FakeProc):
        def __init__(self, argv):
            self.args = argv
            out = eval_matrix.option(argv, "--out")
            Path(out).write_text(json.dumps({"item_id": "replay:x@r:same", "part": out}) + "\n")

    monkeypatch.setattr(modal_app.subprocess, "Popen", SharedPrompt)
    modal_app._run_replay({**job, "cwd": str(modal_app.ROOT)}, "https://abc.r1.modal.host", output)
    (row,) = [json.loads(line) for line in (output / "oss-replay.jsonl").read_text().splitlines()]
    assert row["part"].endswith("oss-replay.jsonl.0.0.part")

    price = tmp_path / "pricing.json"
    price.write_text(json.dumps(_pricing("modal-replay")))
    with pytest.raises(ValueError, match="pinned gpt-oss"):
        modal_app.run_modal(
            {**job, "server_argv": [*job["server_argv"], "--trust-remote-code"]},
            cache_volume="tread-hf-cache",
            output_volume="tread-runs",
            root=tmp_path,
            workspace="research",
            max_usd="70",
            pricing=price,
        )


def test_modal_replay_reserves_the_all_in_bound_at_published_modal_rates(tmp_path):
    job = modal_app.build_spec(
        "replay",
        gpu="H100",
        commit=PIN,
        output_name="rep",
        vllm_secret="tread-vllm",
        rows_per_source=50,
        replay_shards=8,
        timeout=7200,
        startup_timeout=900,
    )
    payload = _pricing("modal-replay")
    payload["rates"] = [
        _rate("modal", "research", "H100", "4.29"),
        _rate("modal", "research", "CPU-sandbox", "0.1419"),
        _rate("modal", "research", "MEM-GiB-sandbox", "0.024"),
    ]
    payload["ceilings"][0]["provider_gross_usd"] = 5  # below the compute, so the priced allocations are what binds
    price = tmp_path / "pricing.json"
    price.write_text(json.dumps(payload))
    admission = modal_app._spend_admission(
        job,
        cache_volume="tread-hf-cache",
        output_volume="tread-runs",
        workspace="research",
        hub_account=None,
        max_usd="19.4691",
        pricing=price,
    )
    assert {name: Decimal(cost) for name, cost in admission["allocations_usd"].items()} == {
        "server": Decimal("9.6525"),  # H100 x 2.25 h
        "server-cpu": Decimal("2.5542"),  # 8 sandbox cores x 2.25 h
        "server-memory": Decimal("3.456"),  # 64 GiB x 2.25 h
        "evaluator-cpu": Decimal("2.2704"),  # 8 nonpreemptible cores x 2 h
        "evaluator-memory": Decimal("1.536"),  # 32 GiB x 2 h
    }
    assert Decimal(admission["reserved_usd"]) == Decimal("19.4691")
    payload["rates"].pop()  # a missing memory rate is refused, never priced at zero
    price.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="missing an all-in rate"):
        modal_app._spend_admission(
            job,
            cache_volume="tread-hf-cache",
            output_volume="tread-runs",
            workspace="research",
            hub_account=None,
            max_usd="100",
            pricing=price,
        )


def test_modal_replay_runs_one_process_per_selected_source_and_shard_and_keeps_partials_on_failure(
    tmp_path, monkeypatch
):
    oasst = "OpenAssistant/oasst1"
    options = {"gpu": "H100", "commit": PIN, "output_name": "rep", "vllm_secret": "tread-vllm", "rows_per_source": 642}
    job = modal_app.build_spec("replay", replay_source=[oasst], replay_shards=3, **options)
    assert job["replay_sources"] == [oasst] and job["replay_shards"] == 3
    downloads, commands = [], []
    output = tmp_path / "rep"
    output.mkdir()

    class FakeProc:
        failing = None

        def __init__(self, argv):
            self.args = argv
            commands.append(argv)
            out = Path(eval_matrix.option(argv, "--out"))
            shard = eval_matrix.option(argv, "--shard")
            out.with_name(out.name + ".partial").write_text("accepted\n")  # replay.py keeps it on a shortfall
            if shard != self.failing:
                out.write_text(json.dumps({"item_id": f"replay:{oasst}@r:{shard[0]}"}) + "\n")
                out.with_name(out.name + ".partial").unlink()

        def wait(self):
            return 1 if eval_matrix.option(self.args, "--shard") == self.failing else 0

    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda hub, **kwargs: downloads.append(hub))
    monkeypatch.setattr(modal_app.subprocess, "Popen", FakeProc)
    spec = {**job, "cwd": str(modal_app.ROOT)}
    modal_app._run_replay(spec, "https://abc.r1.modal.host", output)
    assert downloads == [oasst]  # the unselected Hermes source is neither downloaded nor generated
    assert [(eval_matrix.option(a, "--source"), eval_matrix.option(a, "--shard")) for a in commands] == [
        (oasst, "0/3"),
        (oasst, "1/3"),
        (oasst, "2/3"),
    ]
    assert {eval_matrix.option(a, "--rows-per-source") for a in commands} == {"642"}
    assert [line.rsplit(":", 1)[1][:1] for line in (output / "oss-replay.jsonl").read_text().splitlines()] == [
        "0",
        "1",
        "2",
    ]
    assert [p.name for p in output.iterdir()] == ["oss-replay.jsonl"]

    (output / "oss-replay.jsonl").unlink()
    FakeProc.failing = "1/3"
    with pytest.raises(subprocess.CalledProcessError):
        modal_app._run_replay(spec, "https://abc.r1.modal.host", output)
    assert not (output / "oss-replay.jsonl").exists()
    assert (output / "oss-replay.jsonl.0.1.part.partial").read_text() == "accepted\n"

    # Tool abstention caches the pinned Hermes source for its schemas without generating rows from it.
    abstain = {
        **modal_app.build_spec(
            "replay", replay_source=[oasst], replay_abstention_fraction="1", replay_seed=7, **options
        )
    }
    assert abstain["replay_abstention_fraction"] == "1"
    FakeProc.failing = None
    downloads.clear()
    commands.clear()
    shutil.rmtree(output)
    output.mkdir()
    modal_app._run_replay({**abstain, "cwd": str(modal_app.ROOT)}, "https://abc.r1.modal.host", output)
    assert downloads == [oasst, "NousResearch/hermes-function-calling-v1"]
    assert {eval_matrix.option(a, "--source") for a in commands} == {oasst}
    assert {(eval_matrix.option(a, "--abstention-fraction"), eval_matrix.option(a, "--seed")) for a in commands} == {
        ("1", "7")
    }


def test_modal_export_runs_the_pinned_offline_export_on_cpu():
    options = {
        "commit": PIN,
        "output_name": "exp",
        "track": "ft-hf",
        "checkpoint": "/outputs/sft/training/checkpoint-3",
    }
    job = modal_app.build_spec("export", **options)
    assert job["gpu"] is None and job["image"].endswith(":hopper-1.3.0") and job["env"]["HF_HUB_OFFLINE"] == "1"
    assert job["argv"] == [
        *("python", "-m", "scripts.tread.export_checkpoint", "--track", "ft-hf"),
        *("--checkpoint", "/outputs/sft/training/checkpoint-3"),
        *("--base", "Qwen/Qwen3-4B-Instruct-2507", "--base-revision", "cdbee75f17c01a7cc42f958dc650907174af0554"),
        *("--out", "/outputs/exp/model"),
    ]
    for fault in (
        {"track": "other"},
        {"checkpoint": "/tmp/checkpoint-3"},
        {"checkpoint": "/outputs/../tmp/checkpoint-3"},
        {"gpu": "H100"},
        {"hf_secret": "tread-hub"},
    ):
        with pytest.raises(ValueError):
            modal_app.build_spec("export", **{**options, **fault})


def test_modal_export_and_smoke_weights_take_the_warm_start_the_adapter_trained_on():
    options = {"commit": PIN, "output_name": "exp", "track": "ft-gpt-oss", "checkpoint": "/outputs/rl/checkpoint-3"}
    official = "openai/gpt-oss-20b"
    revision = "6cee5e81ee83917806bbde320786a8fb61efebee"
    warm = "/outputs/oss-sft-v3-export/model"
    base_args = lambda job: job["argv"][job["argv"].index("--base") :][:4]  # noqa: E731
    assert base_args(modal_app.build_spec("export", **options)) == ["--base", official, "--base-revision", revision]
    pinned = modal_app.build_spec("export", base=f"{official}@{revision}", **options)
    assert base_args(pinned) == ["--base", official, "--base-revision", revision]
    job = modal_app.build_spec("export", base=warm, **options)
    assert base_args(job) == [
        "--base",
        warm,
        "--base-revision",
        revision,
    ]  # the original Hub revision, not the warm start's
    smoke = {"commit": PIN, "output_name": "s", "track": "ft-gpt-oss", "gpu": "B200", "run": "/outputs/rl", "steps": 3}
    smoke |= {"export": "/outputs/rl-export/model"}
    assert "--base" not in modal_app.build_spec("smoke-weights", **smoke)["argv"]
    assert modal_app.build_spec("smoke-weights", base=warm, **smoke)["argv"][-6:] == [
        *("--export", "/outputs/rl-export/model", "--base", warm, "--out", "/outputs/s/weights.json"),
    ]
    for fault in (
        f"{official}@{'0' * 40}",
        "Qwen/Qwen3-4B-Instruct-2507",
        "/tmp/warm",
        "/outputs/../tmp/warm",
        "relative/warm",
    ):
        with pytest.raises(ValueError, match="--base"):
            modal_app.build_spec("export", base=fault, **options)
        with pytest.raises(ValueError, match="--base"):
            modal_app.build_spec("smoke-weights", base=fault, **smoke)
    with pytest.raises(ValueError, match="--base"):
        modal_app.build_spec("convert-bf16", base=warm, commit=PIN, output_name="c")


def test_modal_merge_select_binds_the_volume_ledger_screens_and_confirmation():
    options = {"commit": PIN, "output_name": "s", "run": "/outputs/b/blends/run.json"}
    argv = modal_app.build_spec("merge", screens=["/outputs/s1.json"], confirmation="/outputs/c.json", **options)[
        "argv"
    ]
    assert argv[-6:] == ["--run", options["run"], "--screens", "/outputs/s1.json", "--confirmation", "/outputs/c.json"]
    for fault in (["/tmp/s1.json"], None):
        with pytest.raises(ValueError, match="merge select"):
            modal_app.build_spec("merge", screens=fault, **options)
    with pytest.raises(ValueError, match="merge needs"):
        modal_app.build_spec("merge", commit=PIN, output_name="m", base="/outputs/b", checkpoint="/tmp/c")


def test_modal_rollout_serves_the_checkpoint_under_its_own_name_and_reads_train_rows_only(tmp_path, monkeypatch):
    volume = tmp_path / "vol"
    export = volume / "export" / "model"
    export.mkdir(parents=True)
    (export / "config.json").write_text("{}")
    (volume / "train.jsonl").write_text("")
    manifest = volume / "train.manifest.jsonl"
    manifest.write_text(json.dumps({"item_id": "a", "split": "train"}) + "\n")
    monkeypatch.setattr(modal_app, "OUTPUTS", str(volume))
    options = {
        "gpu": "H100",
        "commit": PIN,
        "output_name": "rollouts",
        "family": "gpt-oss",
        "vllm_secret": "tread-vllm",
        "model": str(export),
        "dataset": str(volume / "train.jsonl"),
        "manifest": str(manifest),
        "split": "train",
        "samples": 3,
    }
    job = modal_app.build_spec("rollout", **options)
    assert (job["split"], job["seeds"], job["keep_reasoning"], job["prompt"]) == ("train", [0, 1, 2], True, None)
    # The producer the trajectories record is the served checkpoint name, not the shared eval alias.
    assert eval_matrix.option(job["server_argv"], "--served-model-name") == str(export)
    assert modal_app.eval_launch_binding(job)["served_model"] == str(export)
    for tampered in ({"split": "dev"}, {"split": "final"}, {"kind": "smoke-golden"}):
        with pytest.raises(ValueError, match="evaluation launch"):
            modal_app.eval_launch_binding({**job, **tampered})
    with pytest.raises(ValueError, match="evaluation launch"):  # an eval launch cannot be relabelled as a rollout
        modal_app.eval_launch_binding(
            {**modal_app.build_spec("eval", **{**options, "split": "dev", "samples": None}), "split": "train"}
        )
    for fault in (
        {"split": "dev"},
        {"split": "final"},
        {"family": "qwen"},
        {"general": True},
        {"prompt": "tread_quant/prompts/methodology.txt"},
        {"samples": 1},
        {"samples": modal_app.MAX_SAMPLES + 1},
        {"dataset": "tread_quant/data/train.jsonl"},
        {"manifest": "/tmp/train.manifest.jsonl"},
    ):
        with pytest.raises(ValueError, match="rollout|eval|general"):
            modal_app.build_spec("rollout", **{**options, **fault})
    with pytest.raises(ValueError, match="--samples"):
        modal_app.build_spec("eval", **{**options, "split": "dev"})

    commands = []
    (output := tmp_path / "out").mkdir()
    (output / "launch.json").write_text("{}")

    def evaluator(argv, *, env, check):
        option = lambda name: argv[argv.index(name) + 1]  # noqa: E731
        commands.append((argv, env))
        meta = {"type": "meta", "model": option("--model"), "split": option("--split")}
        Path(option("--save_trajectories")).write_text(json.dumps(meta) + "\n")

    monkeypatch.setattr(modal_app.subprocess, "run", evaluator)
    modal_app._run_eval(job, "https://engine", output)
    assert len(commands) == 3
    for seed, (argv, env) in enumerate(commands):
        option = lambda name: argv[argv.index(name) + 1]  # noqa: E731
        assert (option("--split"), option("--model"), option("--num_samples")) == ("train", str(export), "1")
        assert option("--seed") == str(seed) and "seed" not in json.loads(env["HALO_EVAL_EXTRA_BODY"])
        assert "--keep_reasoning" in argv and "--prompt" not in argv
        assert option("--save_trajectories").endswith(f"seed-{seed}.jsonl")
        contract = yaml.safe_load((output / "eval-contract.yaml").read_text())
    # offline GRPO's rollouts must sample the way online GRPO would
    online = yaml.safe_load(Path("tread_quant/configs/grpo-online-gpt-oss-20b-lora.yaml").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(RolloutSamplingArguments)}
    assert contract == {key: online[key] if key in online else defaults[key] for key in contract}
    arm = json.loads((output / "arm.json").read_text())
    assert arm["schema"] == modal_app.ROLLOUT_ARM_SCHEMA not in (modal_app.ARM_SCHEMA, modal_app.GENERAL_ARM_SCHEMA)
    assert arm["producer"] == arm["served_model"] == str(export) and arm["split"] == "train"
    assert arm["checkpoint_pin"] == tree_sha256(export) and arm["seeds"] == [0, 1, 2]
    assert set(arm["trajectories"]) == {"0", "1", "2"}

    # Only train manifests are read, and a trajectory that did not come from this checkpoint is refused.
    manifest.write_text(json.dumps({"item_id": "a", "split": "final"}) + "\n")
    with pytest.raises(ValueError, match="train manifests only"):
        modal_app._run_eval(job, "https://engine", tmp_path / "out")
    manifest.write_text(json.dumps({"item_id": "a", "split": "train"}) + "\n")
    (tmp_path / "bad.jsonl").write_text(
        json.dumps({"type": "meta", "model": "tread-quant-eval", "split": "train"}) + "\n"
    )
    with pytest.raises(ValueError, match="not a train-split trajectory"):
        modal_app._require_producer(tmp_path / "bad.jsonl", str(export))


def test_modal_rollout_preview_is_admitted_on_its_own_route(offline_launcher, monkeypatch, capsys):
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(_pricing("modal-rollout")))
    args = [
        *("rollout", "--gpu", "B200", "--output-name", "rl", "--timeout", "3600", "--workspace", "research"),
        *("--family", "gpt-oss", "--vllm-secret", "tread-vllm", "--model", "/outputs/export/model", "--samples", "4"),
        *("--dataset", "/outputs/train.jsonl", "--manifest", "/outputs/train.manifest.jsonl"),
    ]
    _run_launcher(monkeypatch, modal_app, args, "--max-usd", "70", "--pricing", str(price))
    job = json.loads(capsys.readouterr().out)
    assert (job["kind"], job["split"], job["seeds"]) == ("rollout", "train", [0, 1, 2, 3])
    assert job["spend_admission"]["route"] == "modal-rollout"
    price.write_text(json.dumps(_pricing("modal-eval")))
    with pytest.raises(SystemExit), monkeypatch.context() as patch:  # the eval pricing record cannot admit a rollout
        _run_launcher(patch, modal_app, args, "--max-usd", "70", "--pricing", str(price))


def test_direct_modal_launch_is_also_guarded(offline_launcher):
    job = modal_app.build_spec("sft", gpu="B200", gpus=2, commit=PIN, output_name="test", config="train.yaml")
    with pytest.raises(ValueError, match="--max-usd"):
        modal_app.run_modal(
            job, cache_volume="tread-hf-cache", output_volume="tread-runs", root=offline_launcher.parent
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(
    "gpu,attn,image,flavors,resource,compute",
    [
        ("h200", "eager", "halo:hopper-1.3.0", ["h200", "h200"], "H200", "0.30"),
        (
            "rtx-pro-6000",
            "flash_attention_4",
            "halo:blackwell-1.3.0",
            ["rtx-pro-6000", "rtx-pro-6000"],
            "RTX PRO 6000",
            "0.30",
        ),
    ],
)
def test_hf_gpt_oss_runs_one_trainer_and_one_server_on_the_chosen_gpu(
    gpu, attn, image, flavors, resource, compute, offline_launcher, monkeypatch, capsys
):
    """The v2 topology: one trainer GPU beside one vLLM server, priced per GPU type, the attention kernel patched into
    the runtime config the trainer reads."""
    payload = _pricing("hf-online-grpo")
    payload["rates"][0]["resource"] = resource
    price = offline_launcher.with_name("pricing.json")
    price.write_text(json.dumps(payload))
    submitted = []
    monkeypatch.setattr(hf.subprocess, "run", lambda argv, **kwargs: submitted.append(argv))
    monkeypatch.setattr(hf, "os", SimpleNamespace(environ=dict.fromkeys((hf.GIT_SECRET, *hf.SANDBOX_SECRETS), "x")))
    args = [*_hf_args(offline_launcher, "gpt-oss"), "--gpu", gpu, "--attn-implementation", attn]
    _run_launcher(
        monkeypatch,
        hf,
        args,
        "--trainer-gpus",
        "1",
        "--servers",
        "1",
        "--execute",
        "--max-usd",
        "0.35",
        "--pricing",
        str(price),
    )
    receipt = json.loads(capsys.readouterr().out.splitlines()[0])
    assert sum(map(Decimal, receipt["allocations_usd"].values())) == Decimal(compute)
    assert [eval_matrix.option(argv, "--flavor") for argv in submitted] == flavors
    trainer = submitted[-1]
    assert image in trainer[trainer.index("--") - 1]
    patch = json.loads(next(arg.split("=", 1)[1] for arg in trainer if arg.startswith("TREAD_RL_PATCH=")))
    assert patch == {"attn_implementation": attn}


def test_hf_refuses_fa4_for_gpt_oss_on_hopper_unless_overridden(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "environment_type": "tread_quant",
                "environment_kwargs": {"sandbox_backend": "modal"},
                "model_name_or_path": "/outputs/oss-base-bf16",
                "attn_implementation": "flash_attention_4",
            }
        )
    )
    kwargs = {"root": tmp_path, "family": "gpt-oss", "origin": ORIGIN, "commit": PIN, "group": "g", "bucket": "org/b"}
    with pytest.raises(ValueError, match="has no FlashAttention-4"):
        hf.build_jobs(config, **kwargs)
    jobs = hf.build_jobs(config, attn_implementation="eager", trainer_gpus=1, servers=1, **kwargs)
    assert [job["alias"] for job in jobs] == ["vllm-1", "trainer"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
