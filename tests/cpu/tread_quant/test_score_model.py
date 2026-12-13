"""Exercise the one-model scoring command without a GPU, Docker or the Hub."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest

from scripts.tread import eval_matrix, score_model
from tread_quant.families import get_family
from tread_quant.items import VARIANTS, _digest_id
from tread_quant.store import read_jsonl, write_jsonl


def write_toy_score_bundle(folder, split, pairs):
    family = get_family("signal-timing")
    # Eight ASCII bytes put both TOYfinal and TOYfresh outside the generator's seven-byte seed space.
    first_seed = int.from_bytes(f"TOY{split}".encode(), "big")
    public, records = [], []
    for seed in range(first_seed, first_seed + pairs):
        for variant in VARIANTS:
            item = replace(family.build(seed, variant, "dev"), split=split)
            public.append(item.public_row())
            records.append(item.record())
    folder.mkdir()
    write_jsonl(folder / f"{split}.jsonl", public)
    write_jsonl(folder / f"{split}.manifest.jsonl", records)


def test_cli_requires_model_seed_and_eval_data():
    with pytest.raises(SystemExit) as exc:
        score_model.parse_args(["--model", "team/result", "--seed", "7"])
    assert exc.value.code == 2
    args = score_model.parse_args(["--model", "team/result", "--seed", "7", "--eval-data", "team/final"])
    assert (args.model, args.seed, args.eval_data, args.engine, args.track, args.out, args.evaluator_image) == (
        "team/result",
        7,
        "team/final",
        "auto",
        None,
        None,
        None,
    )
    assert args.split == "final"
    custom = score_model.parse_args(
        [
            "--model",
            "team/result",
            "--seed",
            "7",
            "--eval-data",
            "team/final",
            "--evaluator-image",
            "custom/halo:1.3.0",
        ]
    )
    assert custom.evaluator_image == "custom/halo:1.3.0"
    with pytest.raises(SystemExit):
        score_model.parse_args(["--model", "TOY/model", "--seed", "7", "--eval-data", "TOY/data", "--split", "dev"])
    assert score_model.resolve_track("openai/gpt-oss-20b", None) == "ft-gpt-oss"
    assert score_model.resolve_track("Qwen/Qwen3-4B-Instruct-2507", None) == "ft-hf"
    assert score_model.resolve_track("team/result", "ft-hf") == "ft-hf"
    with pytest.raises(ValueError, match="--track"):
        score_model.resolve_track("team/result", None)


@pytest.mark.parametrize(("family", "parser"), [("gpt-oss", "gpt_oss_text"), ("qwen", "hermes")])
def test_server_commands_use_the_same_family_contract(family, parser, tmp_path):
    model = "org/model"
    native = eval_matrix.build_vllm_command(model, family, port=9001, host="127.0.0.1")
    run = score_model.build_server("vllm", model, family, 9001, tmp_path, tmp_path / "hf")
    assert run.argv == native
    assert run.image is None
    assert native[native.index("--tool-call-parser") + 1] == parser
    assert native[native.index("--max-model-len") + 1] == "20480"
    assert native[native.index("--dtype") + 1] == "bfloat16"
    if family == "gpt-oss":
        assert native[native.index("--chat-template") + 1] == (
            score_model.ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        ).read_text().replace('strftime_now("%Y-%m-%d")', '"2026-12-03"')
        assert native[native.index("--reasoning-parser") + 1] == "openai_gptoss"
        # The reviewed parser from the checkout, not the copy baked into the public image.
        assert native[native.index("--tool-parser-plugin") + 1] == str(
            score_model.ROOT / "docker/vllm/plugins/gpt_oss_text_tool_parser.py"
        )
        assert native[native.index("--reasoning-parser-plugin") + 1] == "/opt/gpt_oss_reasoning_parser.py"
        assert "--generation-config" not in native
    else:
        assert "--chat-template" not in native and "--reasoning-parser" not in native
    compose = score_model.build_server("docker", model, family, 9001, tmp_path, tmp_path / "hf")
    assert compose.image == compose.env["VLLM_IMAGE"] == eval_matrix.VLLM_IMAGE
    assert compose.argv[:4] == ["docker", "compose", "--env-file", "/dev/null"]
    server = compose.override["services"]["vllm-server"]
    plugin = server["command"][server["command"].index("--tool-parser-plugin") + 1] if family == "gpt-oss" else None
    assert plugin == (str(eval_matrix.HARMONY_TOOL_PLUGIN) if family == "gpt-oss" else None)
    assert [v["target"] for v in server.get("volumes", [])] == ([plugin] if plugin else [])
    assert all(
        v["source"] == str(score_model.ROOT / eval_matrix.HARMONY_TOOL_PLUGIN_RELATIVE)
        for v in server.get("volumes", [])
    )
    assert compose.argv[compose.argv.index("-f") + 1] == "docker-compose.vllm.yml"
    assert compose.argv[-1] == "vllm-server"
    assert "--no-build" in compose.argv
    assert compose.env["VLLM_MODEL"] == model
    assert compose.env["VLLM_PORT"] == "9001"
    assert compose.env["VLLM_TOOL_PARSER"] == parser
    service = compose.override["services"]["vllm-server"]
    rendered = [compose.env.get(word[2:-1], word.replace("$$", "$")) for word in service["command"]]
    checkout_plugin = str(score_model.ROOT / eval_matrix.HARMONY_TOOL_PLUGIN_RELATIVE)
    # Only the parser's location differs: the container sees the checkout file at the canonical path.
    assert rendered == [str(eval_matrix.HARMONY_TOOL_PLUGIN) if w == checkout_plugin else w for w in native[2:]]
    assert service["environment"]["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert service["environment"]["HF_TOKEN"] == ""
    assert service["environment"]["VLLM_SERVER_DEV_MODE"] == "0"
    assert compose.cleanup[-1] == "down"
    native_worker = score_model.build_worker_command(run, model, "ft-hf", 3, "http://127.0.0.1:9001", tmp_path, "")
    docker_worker = score_model.build_worker_command(compose, model, "ft-hf", 3, "http://127.0.0.1:9001", tmp_path, "")
    assert native_worker[:5] == [sys.executable, "-B", "-m", "scripts.tread.score_model", "--worker"]
    assert docker_worker[len(compose.cleanup) - 1 :][:6] == [
        "run",
        "--rm",
        "--no-deps",
        "-T",
        "tread-evaluator",
        "python",
    ]
    assert docker_worker[-2] == "/tread-run"


def test_docker_mounts_local_model_read_only(tmp_path):
    model = tmp_path / "local model"
    plan = score_model.build_server("docker", str(model), "qwen", 9001, tmp_path, tmp_path / "hf")
    assert plan.env["VLLM_MODEL"] == "/tread-model"
    assert plan.override["services"]["vllm-server"]["volumes"] == [
        {"type": "bind", "source": str(model), "target": "/tread-model", "read_only": True}
    ]


def test_docker_mounts_hf_cache_root_for_a_snapshot(tmp_path):
    hub = tmp_path / "hub"
    snapshot = hub / "models--org--name" / "snapshots" / "rev"
    (snapshot.parent.parent / "blobs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    plan = score_model.build_server("docker", str(snapshot), "qwen", 9001, tmp_path, tmp_path / "hf")
    assert plan.env["VLLM_MODEL"] == "/tread-model/snapshots/rev"
    assert plan.override["services"]["vllm-server"]["volumes"] == [
        {"type": "bind", "source": str(hub / "models--org--name"), "target": "/tread-model", "read_only": True}
    ]


def test_non_hf_snapshot_directory_is_mounted_itself(tmp_path):
    snapshot = tmp_path / "snapshots" / "rev"
    (tmp_path / "blobs").mkdir()
    snapshot.mkdir(parents=True)
    plan = score_model.build_server("docker", str(snapshot), "qwen", 9001, tmp_path, tmp_path / "hf")
    assert plan.env["VLLM_MODEL"] == "/tread-model"
    assert plan.override["services"]["vllm-server"]["volumes"] == [
        {"type": "bind", "source": str(snapshot), "target": "/tread-model", "read_only": True}
    ]


def test_run_output_cannot_be_inside_checkout(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match="outside the repository"):
        score_model.create_output(alias / "out", tmp_path, root=root)
    with pytest.raises(ValueError, match="outside the repository"):
        score_model.create_output(None, root, root=root)
    assert not (root / "out").exists()
    assert score_model.create_output(None, tmp_path, root=root).parent == tmp_path


def test_environment_strips_tokens_and_disables_telemetry(tmp_path):
    scrubbed = score_model.build_environment(
        {
            "PATH": "/usr/bin",
            "TREAD_EVALUATOR_IMAGE": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            "HF_TOKEN": "sentinel",
            "HF_TOKEN_PATH": "/not-used",
            "HUGGING_FACE_HUB_TOKEN": "sentinel",
            "OPENAI_API_KEY": "sentinel",
            "VLLM_API_KEY": "sentinel",
            "WANDB_API_KEY": "sentinel",
        },
        tmp_path,
    )
    for key in (
        "HF_TOKEN",
        "HF_TOKEN_PATH",
        "HUGGING_FACE_HUB_TOKEN",
        "OPENAI_API_KEY",
        "VLLM_API_KEY",
        "WANDB_API_KEY",
    ):
        assert key not in scrubbed
    assert scrubbed["TREAD_EVALUATOR_IMAGE"] == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert scrubbed["HF_HUB_DISABLE_TELEMETRY"] == scrubbed["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert scrubbed["VLLM_NO_USAGE_STATS"] == "1"
    assert Path(scrubbed["HF_HOME"]).is_relative_to(tmp_path)


def test_shell_uses_interpreter_from_a_clean_path(tmp_path):
    script = score_model.ROOT / "scripts/tread/score_model.sh"
    result = subprocess.run(
        ["bash", str(script), "--help"],
        cwd=tmp_path,
        env={"PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.defpath}"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--eval-data" in result.stdout and "--engine" in result.stdout


def test_engine_preference_and_unavailable_diagnostics(monkeypatch):
    monkeypatch.setattr(score_model.shutil, "which", lambda name, **kw: name if name == "vllm" else None)
    assert score_model.resolve_engine("auto", {}) == "vllm"
    monkeypatch.setattr(score_model.shutil, "which", lambda name, **kw: name if name == "docker" else None)
    monkeypatch.setattr(score_model.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert score_model.resolve_engine("auto", {}) == "docker"

    def bad_daemon(argv, **kwargs):
        if argv[1] == "info":
            raise subprocess.CalledProcessError(1, argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(score_model.subprocess, "run", bad_daemon)
    with pytest.raises(RuntimeError, match=r"vllm.*Docker Compose"):
        score_model.resolve_engine("auto", {})
    monkeypatch.setattr(score_model.shutil, "which", lambda name, **kw: None)
    with pytest.raises(RuntimeError, match=r"vllm.*Docker Compose"):
        score_model.resolve_engine("auto", {})


def test_gpt_oss_auto_falls_back_to_the_halo_vllm_when_the_daemon_is_dead(monkeypatch):
    """A judge host without a working Docker daemon must still score through the image's Halo vLLM."""
    monkeypatch.setattr(
        score_model.shutil, "which", lambda name, **kw: f"/x/{name}" if name in ("docker", "vllm") else None
    )
    monkeypatch.setattr(score_model, "require_halo_vllm", lambda *a, **kw: None)

    def dead_daemon(argv, **kwargs):
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(score_model.subprocess, "run", dead_daemon)
    assert score_model.resolve_engine("auto", {"PATH": "/x"}, "gpt-oss") == "vllm"
    with pytest.raises(RuntimeError, match=r"vllm.*Docker Compose"):
        score_model.resolve_engine("docker", {"PATH": "/x"}, "gpt-oss")


def test_gpt_oss_auto_picks_docker_on_host_and_falls_back_to_vllm_without_docker(tmp_path, monkeypatch):
    # On a Docker host with working Compose, gpt-oss auto prefers Docker even if vllm is also on PATH.
    monkeypatch.setattr(
        score_model.shutil, "which", lambda name, **kw: f"/x/{name}" if name in ("docker", "vllm") else None
    )
    monkeypatch.setattr(score_model.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    assert score_model.resolve_engine("auto", {"PATH": "/x"}, "gpt-oss") == "docker"

    # When Docker times out or errors with OSError, gpt-oss auto falls back to verified Halo vLLM.
    monkeypatch.setattr(score_model, "require_halo_vllm", lambda *a, **kw: None)
    for exc in (subprocess.TimeoutExpired(["docker", "info"], 15), PermissionError("docker.sock denied")):
        monkeypatch.setattr(score_model.subprocess, "run", lambda *a, _e=exc, **kw: (_ for _ in ()).throw(_e))
        assert score_model.resolve_engine("auto", {"PATH": "/x"}, "gpt-oss") == "vllm"

    # Inside a public Halo container (no docker binary at all), gpt-oss auto falls back cleanly to verified Halo vLLM.
    monkeypatch.setattr(score_model.shutil, "which", lambda name, **kw: f"/x/{name}" if name == "vllm" else None)
    monkeypatch.setattr(score_model.subprocess, "run", lambda *a, **kw: pytest.fail("must not invoke absent docker"))
    assert score_model.resolve_engine("auto", {"PATH": "/x"}, "gpt-oss") == "vllm"

    # Without docker, stock unpatched vLLM on PATH is still rejected before loading a model.
    vllm = tmp_path / "vllm"
    vllm.write_text(f"#!{sys.executable}\nraise AssertionError('must not launch vLLM')\n")
    vllm.chmod(0o755)
    monkeypatch.setattr(score_model.shutil, "which", lambda name, **kw: str(vllm) if name == "vllm" else None)
    monkeypatch.setattr(score_model, "require_halo_vllm", eval_matrix.require_halo_vllm)
    monkeypatch.setattr(eval_matrix, "HALO_VLLM_SOURCE_CHECK", tmp_path / "missing.py")
    with pytest.raises(RuntimeError, match="stock vLLM ignores the Harmony Jinja template"):
        score_model.resolve_engine("auto", {"PATH": str(tmp_path)}, "gpt-oss")


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("9.0\n", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
        ("9.0\n9.0\n", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
        ("8.9\n", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
        ("10.0\n", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"),
        ("10.3\n", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"),
        ("12.0\n", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"),
        ("", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
        ("N/A\n", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
    ],
)
def test_evaluator_image_detects_gpu_arch_with_pinned_halo_tags(stdout, expected, monkeypatch):
    seen = []

    def fake_smi(argv, **kwargs):
        seen.append(argv)
        return SimpleNamespace(stdout=stdout, returncode=0)

    monkeypatch.setattr(score_model.subprocess, "run", fake_smi)
    assert score_model.EVALUATOR_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert score_model.resolve_evaluator_image(None, {}) == expected
    assert seen == [["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]]


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("nvidia-smi"),
        subprocess.CalledProcessError(1, ["nvidia-smi"]),
        subprocess.TimeoutExpired(["nvidia-smi"], 10),
    ],
)
def test_evaluator_image_falls_back_to_pinned_hopper_when_nvidia_smi_unavailable(error, monkeypatch):
    monkeypatch.setattr(score_model.subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(error))
    assert score_model.resolve_evaluator_image(None, {}) == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def test_evaluator_image_precedence_and_build_server_wiring(tmp_path, monkeypatch):
    monkeypatch.setattr(score_model.subprocess, "run", lambda *a, **kw: pytest.fail("override must bypass nvidia-smi"))
    env = {score_model.EVALUATOR_IMAGE_ENV: "registry.example/halo:env-pin"}
    assert score_model.resolve_evaluator_image(None, env) == "registry.example/halo:env-pin"
    assert score_model.resolve_evaluator_image("registry.example/halo:cli-pin", env) == "registry.example/halo:cli-pin"
    with pytest.raises(ValueError, match="--evaluator-image"):
        score_model.resolve_evaluator_image("   ", env)

    # Blank env var behaves as unset and falls through to GPU auto-detection.
    monkeypatch.setattr(score_model.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="12.0\n", returncode=0))
    assert (
        score_model.resolve_evaluator_image(None, {score_model.EVALUATOR_IMAGE_ENV: "  "})
        == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    )

    default_plan = score_model.build_server("docker", "org/model", "gpt-oss", 9001, tmp_path, tmp_path / "hf")
    assert (
        default_plan.override["services"]["tread-evaluator"]["image"] == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    )
    custom_plan = score_model.build_server(
        "docker",
        "org/model",
        "gpt-oss",
        9001,
        tmp_path,
        tmp_path / "hf",
        evaluator_image="public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    )
    assert (
        custom_plan.override["services"]["tread-evaluator"]["image"]
        == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    )
    with pytest.raises(ValueError, match="evaluator_image"):
        score_model.build_server(
            "docker", "org/model", "gpt-oss", 9001, tmp_path, tmp_path / "hf", evaluator_image=" "
        )


@pytest.mark.parametrize(
    ("extra_argv", "env_override", "smi_cap", "expected"),
    [
        ([], None, "9.0\n", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"),
        ([], None, "10.0\n", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"),
        ([], "registry.example/halo:from-env", "10.0\n", "registry.example/halo:from-env"),
        (
            ["--evaluator-image", "registry.example/halo:from-cli"],
            "registry.example/halo:from-env",
            "10.0\n",
            "registry.example/halo:from-cli",
        ),
    ],
)
def test_main_passes_resolved_evaluator_image_to_docker_plan(
    extra_argv, env_override, smi_cap, expected, tmp_path, monkeypatch
):
    source, out = tmp_path / "TOY-final", tmp_path / "out"
    write_toy_score_bundle(source, "final", 1)
    out.mkdir()
    captured = {}

    def fake_run(argv, **kwargs):
        if argv[0] == "nvidia-smi":
            return SimpleNamespace(stdout=smi_cap, returncode=0)
        raise AssertionError(f"unexpected subprocess.run: {argv}")

    def fake_serve(plan, worker, endpoint, output, env):
        captured["image"] = plan.override["services"]["tread-evaluator"]["image"]
        (output / "seed-7.score.json").write_text('{"schema":"tread-score/1"}\n', encoding="utf-8")

    monkeypatch.setattr(score_model, "resolve_engine", lambda *_: "docker")
    monkeypatch.setattr(score_model, "checkout_receipt", lambda *_: {"schema": "tread-eval-run/1", "commit": "0" * 40})
    monkeypatch.setattr(score_model.subprocess, "run", fake_run)
    monkeypatch.setattr(score_model, "run_server", fake_serve)
    if env_override is None:
        monkeypatch.delenv(score_model.EVALUATOR_IMAGE_ENV, raising=False)
    else:
        monkeypatch.setenv(score_model.EVALUATOR_IMAGE_ENV, env_override)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_model.py",
            "--model",
            "openai/gpt-oss-20b",
            "--seed",
            "7",
            "--eval-data",
            str(source / "final.jsonl"),
            "--out",
            str(out),
            *extra_argv,
        ],
    )
    score_model.main()
    assert captured["image"] == expected


def test_path_gpt_oss_refuses_stock_vllm_before_loading_a_model(tmp_path, monkeypatch):
    vllm = tmp_path / "vllm"
    vllm.write_text(f"#!{sys.executable}\nraise AssertionError('must not launch vLLM')\n")
    vllm.chmod(0o755)
    source_check = tmp_path / "patch_vllm_source.py"
    reasoning_plugin = tmp_path / "reasoning.py"
    reasoning_plugin.touch()
    monkeypatch.setattr(eval_matrix, "HARMONY_REASONING_PLUGIN", reasoning_plugin)
    monkeypatch.setattr(eval_matrix, "HALO_VLLM_SOURCE_CHECK", source_check)
    env = {"PATH": str(tmp_path)}
    with pytest.raises(RuntimeError, match="stock vLLM ignores the Harmony Jinja template"):
        score_model.resolve_engine("vllm", env, "gpt-oss")
    source_check.write_text("raise SystemExit('unpatched source')\n")
    with pytest.raises(RuntimeError, match="stock vLLM ignores the Harmony Jinja template"):
        score_model.resolve_engine("vllm", env, "gpt-oss")
    source_check.write_text("import sys\nassert sys.argv[1:] == ['--verify']\n")
    assert score_model.resolve_engine("vllm", env, "gpt-oss") == "vllm"


@pytest.mark.parametrize("engine", ["vllm", "docker"])
def test_failed_worker_stops_server(engine, tmp_path, monkeypatch):
    plan = score_model.build_server(engine, "org/model", "qwen", 9001, tmp_path, tmp_path / "hf")
    receipt = {"arm_receipts": {"model": {}}}
    score_model.save_receipt(tmp_path, receipt)
    monkeypatch.setattr(score_model, "record_served_arm", lambda *args: None)
    process = SimpleNamespace(pid=123)
    stopped = []
    cleaned = []
    monkeypatch.setattr(score_model.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(score_model, "wait_for_server", lambda *a, **kw: None)
    monkeypatch.setattr(score_model, "stop_server", stopped.append)

    def run(argv, **kwargs):
        if argv == plan.cleanup:
            cleaned.append(argv)
            return None
        raise subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(score_model.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        score_model.run_server(
            plan, ["python", "worker"], "http://127.0.0.1:9001", tmp_path, {"HF_HUB_CACHE": str(tmp_path / "hf")}
        )
    assert stopped == [process]
    assert cleaned == ([plan.cleanup] if engine == "docker" else [])


@pytest.mark.parametrize("split", ["final", "fresh"])
def test_public_bundle_download_requests_one_anonymous_snapshot(split, tmp_path, monkeypatch):
    source = tmp_path / "TOY-snapshot"
    out = tmp_path / "out"
    source.mkdir()
    out.mkdir()
    for name in ("final.jsonl", "final.manifest.jsonl", "fresh.jsonl", "fresh.manifest.jsonl"):
        (source / name).write_text(name)
    revision = "a" * 40
    calls = []

    def download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(source)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    score_model.stage_eval_data(f"TOY/scores@{revision}", out, split)
    assert calls == [
        (
            "TOY/scores",
            {
                "repo_type": "dataset",
                "token": False,
                "revision": revision,
                "allow_patterns": [f"{split}.jsonl", f"{split}.manifest.jsonl"],
            },
        )
    ]
    assert {path.read_text() for path in out.iterdir()} == {f"{split}.jsonl", f"{split}.manifest.jsonl"}


@pytest.mark.parametrize("source", ["TOY", "TOY/input", "TOY/final.jsonl", "TOY/fresh.manifest.jsonl"])
def test_fresh_staging_rejects_partial_pair_and_wrong_filename(source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    empty = tmp_path / "out"
    empty.mkdir()
    folder = tmp_path / "TOY"
    folder.mkdir()
    for name in ("final.jsonl", "final.manifest.jsonl", "fresh.manifest.jsonl"):
        (folder / name).touch()
    (folder / "input").mkdir()
    (folder / "input/fresh.jsonl").touch()
    (folder / "input/final.manifest.jsonl").touch()
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: pytest.fail("not a Hub dataset"))
    with pytest.raises(ValueError):
        score_model.stage_eval_data(source, empty, "fresh")
    assert not list(empty.iterdir())


def test_explicit_fresh_split_is_not_a_matched_matrix(tmp_path):
    with pytest.raises(ValueError, match="matrix split"):
        eval_matrix.build_matrix(
            base_model="TOY/base",
            trained_model="TOY/candidate",
            family="qwen",
            dataset=tmp_path / "fresh.jsonl",
            manifest=tmp_path / "fresh.manifest.jsonl",
            output=tmp_path / "matrix",
            split="fresh",
        )


@pytest.fixture(scope="module", params=["final", "fresh"])
def toy_score_pair(request, tmp_path_factory):
    split = request.param
    source = tmp_path_factory.mktemp(f"TOY-{split}-preflight") / "bundle"
    write_toy_score_bundle(source, split, 1)
    return split, source


@pytest.mark.parametrize(
    "fault",
    (
        "other-split",
        "other-item-id",
        "other-pair-id",
        "other-public-id",
        "duplicate-public-id",
        "missing-public-row",
        "empty",
        "empty-family",
        "wrong-variant",
        "string-seed",
    ),
)
def test_worker_rejects_unmatched_bundle_before_evaluation(toy_score_pair, fault, tmp_path, monkeypatch):
    split, source = toy_score_pair
    records = list(read_jsonl(source / f"{split}.manifest.jsonl"))
    rows = list(read_jsonl(source / f"{split}.jsonl"))
    second = records[-1]
    seed = second["seed"]
    other = "final" if split == "fresh" else "fresh"
    if fault == "other-split":
        second["split"] = other
    elif fault == "string-seed":
        second["seed"] = str(seed)
    elif fault == "empty-family":
        second["family"] = ""
    elif fault == "wrong-variant":
        second["variant"] = "TOY-unknown"
    family, variant = second["family"], second["variant"]
    second["item_id"] = _digest_id("tq", family, other if fault == "other-item-id" else split, seed, variant)
    second["pair_id"] = _digest_id("tqp", family, other if fault == "other-pair-id" else split, seed)
    rows[-1]["item_id"] = second["item_id"]
    if fault == "other-public-id":
        rows[-1]["item_id"] = _digest_id("tq", "signal-timing", other, seed, VARIANTS[-1])
    elif fault == "duplicate-public-id":
        rows[-1] = rows[0]
    elif fault == "missing-public-row":
        rows.pop()
    elif fault == "empty":
        records.clear()
        rows.clear()
    (tmp_path / eval_matrix.RECEIPT_FILE).write_text(json.dumps({"split": split, "arm_receipts": {"model": {}}}))
    write_jsonl(tmp_path / f"{split}.manifest.jsonl", records)
    write_jsonl(tmp_path / f"{split}.jsonl", rows)
    monkeypatch.setattr(get_family("signal-timing"), "build", lambda *a: pytest.fail("built a world before preflight"))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("invalid bundle reached evaluator"))
    with pytest.raises(ValueError):
        score_model.run_worker("TOY/model", "ft-hf", 17, "unused", tmp_path)


def test_local_bundle_and_worker_score_one_json_line(tmp_path, monkeypatch, capsys):
    source, out = tmp_path / "TOY-score-final", tmp_path / "out"
    write_toy_score_bundle(source, "final", 2)
    out.mkdir()
    manifest = out / "final.manifest.jsonl"
    records = list(read_jsonl(source / manifest.name))
    assert len(records) == 4

    actual_run = score_model.subprocess.run

    def eval_run(argv, **kwargs):
        if argv[0] == "git":
            return actual_run(argv, **kwargs)
        env = kwargs["env"]
        options = dict(zip(argv[2::2], argv[3::2], strict=True))
        assert options["--split"] == "final" and options["--num_samples"] == "1"
        assert options["--api_key"] == "EMPTY"
        assert json.loads(env["HALO_EVAL_EXTRA_BODY"]) == {} and options["--seed"] == "17"
        assert json.loads(options["--env_kwargs"])["manifest"] == str(manifest)
        assert Path(options["--training_config"]).is_file()
        rows = [
            {
                "type": "meta",
                "env_type": "tread_quant",
                "split": "final",
                "num_samples": 1,
                "max_turns": int(options["--max_turns"]),
            }
        ]
        for i, row in enumerate(records):
            rows.append(
                {
                    "type": "episode",
                    "id": row["item_id"],
                    "sample_index": 0,
                    "done": True,
                    "truncated": False,
                    "info": {
                        "completed": True,
                        "episode_invalid": i == 1,
                        "tread_quant_verdict": {
                            "family": row["family"],
                            "variant": row["variant"],
                            "reward": int(i == 2),
                        },
                    },
                }
            )
        write_jsonl(options["--save_trajectories"], rows)

    def serve(plan, worker, endpoint, output, env):
        assert worker[-1] == ""
        score_model.run_worker(worker[-6], worker[-5], int(worker[-4]), endpoint, output)

    monkeypatch.setattr(score_model.subprocess, "run", eval_run)
    monkeypatch.setattr(score_model, "run_server", serve)
    monkeypatch.setattr(score_model, "resolve_engine", lambda *_: "vllm")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_model.py",
            "--model",
            "team/my-model",
            "--track",
            "ft-hf",
            "--seed",
            "17",
            "--eval-data",
            str(source / "final.jsonl"),
            "--out",
            str(out),
        ],
    )
    score_model.main()
    line = capsys.readouterr().out
    assert (source / "final.jsonl").read_bytes() == (out / "final.jsonl").read_bytes()
    assert line == (out / "seed-17.score.json").read_text()
    assert len(line.splitlines()) == 1
    assert json.loads(line) == {
        "schema": "tread-score/1",
        "model": "team/my-model",
        "seed": 17,
        "track": "ft-hf",
        "split": "final",
        "n_valid": 3,
        "n_pass": 1,
        "n_infra_invalid": 1,
        "success": 1 / 3,
        "trap": 1 / 2,
        "twin": 0,
    }
    summary = json.loads((out / "seed-17.summary.json").read_text())
    assert summary["schema"] == "tread-eval-summary/1"
    assert summary["end_reasons"] == [
        {
            "arm": "model",
            "seed": 17,
            "final_answer": 3,
            "output_budget_exhausted": 0,
            "turn_cap": 0,
            "invalid_or_error": 1,
        }
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
