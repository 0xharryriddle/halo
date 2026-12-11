"""Exercise the runbook entry points without loading model weights, training or making network calls."""

import argparse
import importlib
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
from copy import deepcopy
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers.training_args
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.environments.episodes.messages import Message, Trajectory
from scripts.tread import export_checkpoint, score_model
from scripts.tread import launch_hf_online_grpo as hf_launch
from scripts.tread.eval_matrix import option
from tests.common.repo import REPO_ROOT
from tests.cpu.config.test_examples_parse import parser_for
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant import generate, offline_rows, traces
from tread_quant.budgets import load_budget_preregistration
from tread_quant.families import FAMILIES
from tread_quant.gate_policy import tree_sha256
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY, TreadQuantEnvironment
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import Grade, Probe
from tread_quant.runner import script_digest
from tread_quant.store import build_item, read_jsonl, write_jsonl

REVISION = "1" * 40
BASE = "Qwen/Qwen3-4B-Instruct-2507"


@pytest.fixture
def qwen_tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=(REPO_ROOT / "jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja").read_text(),
    )


def _write_full(path, tokenizer, *, model_type="qwen3", quantized=False):
    path.mkdir(parents=True)
    config = {"model_type": model_type}
    if quantized:
        config["quantization_config"] = {"quant_method": "mxfp4"}
    (path / "config.json").write_text(json.dumps(config))
    tokenizer.save_pretrained(path)
    save_file({"fake.weight": torch.ones(1, dtype=torch.bfloat16)}, path / "model.safetensors")


def _write_adapter(path, base, revision, *, peft_type="LORA"):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(base), "revision": revision, "peft_type": peft_type})
    )
    save_file({"fake.lora_A.weight": torch.ones(1)}, path / "adapter_model.safetensors")


@pytest.fixture
def dense_checkpoint(tmp_path, qwen_tokenizer, monkeypatch):
    base = tmp_path / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / REVISION
    checkpoint = tmp_path / "checkpoint-5"
    _write_full(base, qwen_tokenizer)
    _write_adapter(checkpoint, BASE, REVISION)
    qwen_tokenizer.save_pretrained(checkpoint)
    (checkpoint / "trainer_state.json").write_text("{}")
    seen = []

    def snapshot(repo, **kw):
        assert repo == BASE and kw == {
            "revision": REVISION,
            "local_files_only": True,
            "ignore_patterns": export_checkpoint.BASE_SNAPSHOT_IGNORE,
        }
        return str(base)

    def merge(*, adapter_dir, output_dir, streaming, trust_remote_code):
        assert adapter_dir == str(checkpoint) and streaming and not trust_remote_code
        seen.append(adapter_dir)
        _write_full(Path(output_dir), qwen_tokenizer)

    # Offline mode is read once at import (HF_HUB_OFFLINE); the export refuses to run online.
    monkeypatch.setattr(export_checkpoint, "is_offline_mode", lambda: True)
    monkeypatch.setattr(export_checkpoint, "snapshot_download", snapshot)
    monkeypatch.setattr(export_checkpoint, "merge_peft_adapter", merge)
    return base, checkpoint, seen


def _export_args(checkpoint, output, *, track="ft-hf", base=BASE, revision=REVISION):
    return [
        "--track",
        track,
        "--checkpoint",
        str(checkpoint),
        "--base",
        str(base),
        "--base-revision",
        revision,
        "--out",
        str(output),
    ]


def test_dense_export_validates_then_calls_halo_merge(dense_checkpoint, tmp_path):
    _, checkpoint, merges = dense_checkpoint
    out = tmp_path / "export"
    args = _export_args(checkpoint, out)
    assert export_checkpoint.main([*args, "--check-only"]) == 0
    assert not out.exists() and not merges
    assert export_checkpoint.main(args) == 0
    assert merges == [str(checkpoint)]
    assert not (out / "adapter_config.json").exists()
    assert json.loads((out / export_checkpoint.RECEIPT).read_text()) == {
        "track": "ft-hf",
        "base_model": BASE,
        "base_revision": REVISION,
    }


@pytest.mark.parametrize(
    "failure",
    ["bad-pin", "wrong-base", "wrong-revision", "torn", "weights", "index", "tokenizer", "template", "occupied"],
)
def test_export_refuses_mismatches_before_writing(dense_checkpoint, tmp_path, capsys, failure, qwen_tokenizer):
    base, checkpoint, merges = dense_checkpoint
    out = tmp_path / "export"
    revision = REVISION
    if failure == "bad-pin":
        revision, message = "main", "full lowercase"
    elif failure == "wrong-base":
        _write_adapter(checkpoint, "other/model", REVISION)
        message = "adapter base/revision does not match"
    elif failure == "wrong-revision":
        _write_adapter(checkpoint, BASE, None)
        message = "adapter base/revision does not match"
    elif failure == "torn":
        (checkpoint / "trainer_state.json").unlink()
        message = "missing trainer_state.json"
    elif failure == "weights":
        (checkpoint / "adapter_model.safetensors").unlink()
        message = "missing or empty adapter_model.safetensors"
    elif failure == "index":
        (base / "model.safetensors.index.json").write_text('{"weight_map":{"fake.weight":"missing.safetensors"}}')
        message = "missing.safetensors"
    elif failure == "template":
        qwen_tokenizer.chat_template = "{{ messages[0].content }}"
        qwen_tokenizer.save_pretrained(checkpoint)
        message = "chat template does not match"
    elif failure == "tokenizer":
        qwen_tokenizer.add_tokens(["unique-added-token"])
        qwen_tokenizer.save_pretrained(checkpoint)
        message = "tokenizer differs"
    else:
        out.mkdir()
        message = "must be a new directory"
    with pytest.raises(SystemExit) as error:
        export_checkpoint.main(_export_args(checkpoint, out, revision=revision))
    assert error.value.code == 2 and message in capsys.readouterr().err
    assert not merges and not (out / export_checkpoint.RECEIPT).exists()


def test_oss_export_uses_halo_folded_weights_and_checks_local_warm_start(tmp_path, monkeypatch, qwen_tokenizer):
    oss = "openai/gpt-oss-20b"
    base = tmp_path / "models--openai--gpt-oss-20b" / "snapshots" / REVISION
    checkpoint = tmp_path / "checkpoint-5"
    _write_full(base, qwen_tokenizer, model_type="gpt_oss", quantized=True)
    qwen_tokenizer.chat_template = traces.HARMONY_TEMPLATE.read_text()
    _write_full(checkpoint, qwen_tokenizer, model_type="gpt_oss")
    for name in ("trainer_state.json", "resume_adapter.json"):
        (checkpoint / name).write_text("{}")
    _write_adapter(checkpoint / "resume_adapter", oss, REVISION, peft_type="HALO_MIXED_LORA")
    monkeypatch.setattr(export_checkpoint, "is_offline_mode", lambda: True)
    monkeypatch.setattr(export_checkpoint, "snapshot_download", lambda *args, **kwargs: str(base))
    monkeypatch.setattr(export_checkpoint, "merge_peft_adapter", lambda **kw: pytest.fail(str(kw)))
    warm = tmp_path / "warm"
    assert export_checkpoint.main(_export_args(checkpoint, warm, track="ft-gpt-oss", base=oss)) == 0
    assert (warm / "model.safetensors").read_bytes() == (checkpoint / "model.safetensors").read_bytes()
    assert not (warm / "resume_adapter").exists()
    assert "warm_start" not in json.loads((warm / export_checkpoint.RECEIPT).read_text())
    _write_adapter(checkpoint / "resume_adapter", warm, None, peft_type="HALO_MIXED_LORA")
    final = tmp_path / "final"
    with pytest.raises(ValueError, match="warm start's base revision"):
        export_checkpoint.export_checkpoint("ft-gpt-oss", checkpoint, str(warm), "2" * 40, final, check_only=True)
    assert export_checkpoint.main(_export_args(checkpoint, final, track="ft-gpt-oss", base=warm)) == 0
    assert (final / "model.safetensors").is_file()
    # The export names the exact warm start it was folded onto, by path and content.
    assert json.loads((final / export_checkpoint.RECEIPT).read_text())["warm_start"] == {
        "path": str(warm),
        "tree_sha256": tree_sha256(warm),
    }


def _episode(item, reward=1):
    script = "def verified():\n    return 1"
    return {
        "type": "episode",
        "id": item.item_id,
        "done": True,
        "truncated": False,
        "info": {
            ITEM_KEY: item.item_id,
            "producer": "frozen-sft",
            VERDICT_KEY: {
                "family": item.family,
                "variant": item.variant,
                "reward": reward,
                "solution": script_digest(script),
                "oracle_sha256": oracle_digest(),
                **(
                    {
                        "stage": {
                            "committed": True,
                            "denied": [],
                            "script_sha256": script_digest(script),
                            "fit": json.dumps(item.truth.fit),
                            "fit_sha256": script_digest(json.dumps(item.truth.fit)),
                        }
                    }
                    if item.output.staged
                    else {}
                ),
                "probes": {"contract": "pass", "claim": "pass" if reward else "fail"},
            },
        },
        "messages": [
            {"role": "user", "content": item.prompt},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call-test",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "solution.py", "content": script}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "name": "write_file",
                "tool_call_id": "call-test",
                "content": "tool observation that must never appear in the targets or the final answer",
            },
            {"role": "assistant", "content": "Verified final answer."},
        ],
    }


def _refresh_args(path, manifest, tok, output, report):
    return [
        "refresh",
        "--track",
        "ft-hf",
        "--tokenizer",
        str(tok),
        "--trajectories",
        str(path),
        "--manifest",
        str(manifest),
        "--out",
        str(output),
        "--report",
        str(report),
    ]


@pytest.fixture
def refresh_train_manifest(tmp_path):
    path = tmp_path / "manifest.jsonl"
    write_jsonl(
        path,
        (build_item(f.name, "train", 0, f.variants[0]).record() for f in FAMILIES.values() if not f.protected),
    )
    return path


def test_refresh_reuses_render_and_refuses_bad_rows(
    tmp_path, monkeypatch, qwen_tokenizer, capsys, refresh_train_manifest
):
    train = build_item("signal-timing", "train", 0, "trap")
    dev = build_item("signal-timing", "dev", 0, "trap")
    final = build_item("signal-timing", "final", 0, "trap", salt="test-runbook")
    manifest, path = refresh_train_manifest, tmp_path / "rollout.jsonl"
    write_jsonl(manifest, [*read_jsonl(manifest), dev.record(), final.record()])
    tok = tmp_path / "tokenizer"
    _write_full(tok, qwen_tokenizer)
    bad = _episode(train)
    bad["messages"][0]["content"] = "mismatched train identity"
    # Quoting a tool reply is not a mask leak (f60a3c6e): this row is now only a duplicate.
    invalid_mask = _episode(train)
    invalid_mask["messages"][-1]["content"] = invalid_mask["messages"][2]["content"]
    cut = _episode(train)
    cut["messages"][1]["untrainable"] = True
    good = _episode(train)
    over_budget = deepcopy(good)
    over_budget["messages"][-1]["content"] = "x" * 2048
    write_jsonl(
        path,
        [
            {"type": "meta", "split": "train"},
            bad,
            cut,
            invalid_mask,
            over_budget,
            good,
            deepcopy(good),
            _episode(dev),
            _episode(final),
            _episode(train, 0),
            _episode(train, True),
        ],
    )
    monkeypatch.setattr(traces, "build_executor", lambda *a: SimpleNamespace(confined=True))
    graded = []

    def grade(executor, solution, item, family, **kwargs):
        assert executor.confined and item.item_id == train.item_id and "return 1" in solution
        graded.append(item.item_id)
        return Grade(item.item_id, script_digest(solution), {"contract": Probe("pass"), "claim": Probe("pass")})

    monkeypatch.setattr(traces, "grade", grade)
    out, report = tmp_path / "sft.jsonl", tmp_path / "report.json"
    argv = _refresh_args(path, manifest, tok, out, report)
    with pytest.raises(SystemExit) as error:
        traces.main(argv)
    data = json.loads(report.read_text())
    assert error.value.code == 2 and not out.exists()
    assert data["verdict"] == "skip" and data["rows_kept_after_lineage_bound"] == 1
    assert len(graded) == 1
    assert data["budget_drops"] == {"max_turns": 0, "rollout_max_tokens": 1, "rollout_max_episode_tokens": 0}
    assert data["drops"] == {
        "trajectory does not carry its manifest prompt": 1,
        "episode contains an untrainable turn": 1,
        "episode exceeded frozen generation budget": 1,
        "duplicate solution or per-item cap reached": 2,
        "item is on the dev split, not train": 1,
        "item is on the final split, not train": 1,
        "verdict reward 0": 2,
    }
    capsys.readouterr()
    write_jsonl(path, [{"type": "meta", "split": "locked"}, good])
    with pytest.raises(SystemExit) as error:
        traces.main(argv)
    assert error.value.code == 2 and "refresh verdict: skip" in capsys.readouterr().err
    assert json.loads(report.read_text())["drops"] == {"trajectory file is on the locked split, not train": 1}
    assert not out.exists()


def test_refresh_refuses_missing_wrong_track_and_unconfined_input(
    tmp_path, qwen_tokenizer, capsys, refresh_train_manifest
):
    manifest, path = refresh_train_manifest, tmp_path / "not-found.jsonl"
    tok, out, report = tmp_path / "tok", tmp_path / "out", tmp_path / "report"
    _write_full(tok, qwen_tokenizer)
    argv = _refresh_args(path, manifest, tok, out, report)
    with pytest.raises(SystemExit, match="2"):
        traces.main(argv)
    assert "not-found.jsonl" in capsys.readouterr().err
    path.touch()
    with pytest.raises(SystemExit, match="2"):
        traces.main([*argv, "--grader", "local"])
    assert "unconfined" in capsys.readouterr().err
    argv[argv.index("ft-hf")] = "ft-gpt-oss"
    with pytest.raises(SystemExit, match="2"):
        traces.main(argv)
    assert "must be a local gpt_oss snapshot" in capsys.readouterr().err
    assert not out.exists() and not report.exists()


def test_rollout_capture_and_offline_group_cli_are_train_only(tmp_path, capsys):
    train = build_item("signal-timing", "train", 0, "trap")
    dev = build_item("signal-timing", "dev", 0, "trap")
    path, out = tmp_path / "manifest.jsonl", tmp_path / "offline.jsonl"
    write_jsonl(path, [train.record(), dev.record()])
    runs = tmp_path / "rollouts"
    env = TreadQuantEnvironment(
        manifest=str(path),
        sandbox=WorkdirSandbox(),
        grader_backend="local",
        allow_unconfined_grader=True,
        train_trajectory_dir=str(runs),
    )
    try:
        for item, reward in ((train, 1), (train, 0), (dev, 1)):
            episode = _episode(item, reward)
            trajectory = Trajectory(
                messages=[Message.from_dict(m) for m in episode["messages"]],
                info=episode["info"],
                done=True,
                total_reward=0.25,
            )
            trajectory.messages[-1].thinking = "Retain valid reasoning."
            env.rollout_metrics(trajectory)
    finally:
        env.close()
    (captured,) = list(runs.glob("rollout-*.jsonl"))
    meta, *episodes = read_jsonl(captured)
    assert meta["split"] == "train" and [e["id"] for e in episodes] == [train.item_id] * 2
    assert episodes[0]["messages"][-1]["thinking"] == "Retain valid reasoning."
    report = tmp_path / "offline.report.json"
    args = [
        "--trajectories",
        str(captured),
        "--manifest",
        str(path),
        "--producer",
        "frozen-sft",
        "--report",
        str(report),
        "--out",
        str(out),
    ]
    (group,) = offline_rows.build([captured], [path])
    assert group["rewards"] == [1, 0]
    with pytest.raises(SystemExit, match="2"):
        offline_rows.main(args)
    assert "skip" in capsys.readouterr().err and not out.exists()
    receipt = json.loads(report.read_text())
    assert receipt["mixed_groups"] == 1 and receipt["by_family"] == {"signal-timing": 1}


def test_gpt_oss_fa4_config_cannot_launch_on_hf_hopper():
    with pytest.raises(ValueError, match="H200 \\(Hopper\\) has no FlashAttention-4"):
        hf_launch.build_jobs(
            REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-lora.yaml",
            family="gpt-oss",
            origin="https://github.com/org/private.git",
            commit=REVISION,
            group="oss",
            bucket="org/runs",
        )


def test_score_offline_rejects_remote_model_and_blocks_pulls(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys, "argv", ["score_model", "--offline", "--model", BASE, "--seed", "0", "--eval-data", str(tmp_path)]
    )
    monkeypatch.setattr(
        score_model, "resolve_engine", lambda *args: pytest.fail("must reject before probing an engine")
    )
    with pytest.raises(SystemExit, match="needs a local checkpoint"):
        score_model.main()
    plan = score_model.build_server("docker", str(tmp_path), "qwen", 8000, tmp_path, tmp_path, offline=True)
    for service in plan.override["services"].values():
        assert service["pull_policy"] == "never" and service["environment"]["HF_HUB_OFFLINE"] == "1"


class _ParserCaptured(Exception):
    def __init__(self, parser):
        self.parser = parser


def _parse_module(module, args, monkeypatch):
    """Use the live CLI parser without reaching its post-parse work."""
    real = argparse.ArgumentParser.parse_args

    def capture(parser, *a, **kw):
        raise _ParserCaptured(parser)

    with monkeypatch.context() as m:
        m.setattr(sys, "argv", [module.__name__, *args])
        m.setattr(argparse.ArgumentParser, "parse_args", capture)
        with pytest.raises(_ParserCaptured) as caught:
            (getattr(module, "parse_args", None) or module.main)()
    return real(caught.value.parser, args)


@cache
def _help(command):
    executable = shutil.which(command[0])
    assert executable is not None, f"{command[0]} required for offline CLI contract check"
    result = subprocess.run(
        [executable, *command[1:], "--help"], cwd=REPO_ROOT, check=True, capture_output=True, text=True, timeout=90
    )
    return set(re.findall(r"(?<![\w-])--?[A-Za-z][\w-]*", result.stdout))


def _assert_flags(command, args):
    flags = {arg.split("=", 1)[0] for arg in args if arg.startswith("-")}
    assert flags <= _help(tuple(command)), (command, flags - _help(tuple(command)))


def _runbook_commands():
    document = (REPO_ROOT / "tread_quant/RUNBOOK.md").read_text()
    for block in re.findall(r"^```bash\n(.*?)^```\s*$", document, re.MULTILINE | re.DOTALL):
        for line in block.replace("\\\n", "").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                argv = shlex.split(line.replace("$'<|im_start|>assistant\\n'", "'<|im_start|>assistant\\n'"))
                while re.match(r"^[A-Z_][A-Z0-9_]*=", argv[0]):
                    argv.pop(0)
                if argv[-1] == "&":  # a background job, e.g. the spend proxy beside the eval it caps
                    argv.pop()
                yield line, argv


def test_runbook_training_servers_use_the_frozen_eval_window():
    window = load_budget_preregistration().raise_rule.serving_window
    servers = [
        next(word.partition("=")[2] for word in shlex.split(line) if word.startswith("VLLM_EXTRA_ARGS="))
        for line, argv in _runbook_commands()
        if argv[:2] == ["docker", "compose"] and "up" in argv and "vllm-server" in argv
    ]
    assert [int(option(shlex.split(args), "--max-model-len")) for args in servers] == [window] * 3


@pytest.fixture
def scratch_recipes(tmp_path, monkeypatch, qwen_tokenizer):
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    configs = {f"${{HALO_SCRATCH}}/{stem}-refresh.yaml": tmp_path / f"{stem}-refresh.yaml" for stem in ("oss", "qwen")}
    for track, output in zip(traces.TRACKS, configs.values(), strict=True):
        spec = traces.TRACKS[track]
        warm = tmp_path / track
        _write_full(warm, qwen_tokenizer, model_type=spec.model_type)
        args = [
            "refresh-config",
            "--track",
            track,
            "--dataset",
            str(dataset),
            "--warm-start",
            str(warm),
            "--out",
            str(output),
        ]
        if not (dataset / "dataset_dict.json").exists():
            with pytest.raises(SystemExit, match="2"):
                traces.main(args)
            assert not output.exists()
            (dataset / "dataset_dict.json").write_text('{"splits":["train","test"]}')
        assert traces.main(args) == 0
        values = parser_for("sft.py").load_values([str(output)])
        assert values["dataset"] == [str(dataset)] and values["model_name_or_path"] == str(warm)
    return {
        "$OSS_ONLINE_CFG": REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-lora.yaml",
        "$QWEN_ONLINE_CFG": REPO_ROOT / "tread_quant/configs/grpo-online-qwen3-4b-lora.yaml",
        "$ROUND_TWO_CFG": REPO_ROOT / "tread_quant/configs/grpo-offline-qwen3-4b-lora.yaml",
        **{key.replace("${HALO_SCRATCH}", "$HALO_SCRATCH"): value for key, value in configs.items()},
    }


def test_every_runbook_command_names_a_real_entrypoint_and_flags(monkeypatch, scratch_recipes):
    monkeypatch.chdir(REPO_ROOT)
    commands = list(_runbook_commands())
    assert len(commands) >= 61, "runbook command scan cannot be empty or skip major stages"
    trained, modules, tool_calls = set(), set(), set()
    dev_plan = Path("tread_quant/configs/dev-panels.yaml")
    dev_outputs = []
    for line, argv in commands:
        try:
            if argv[:3] == ["python", "-m", "torch.distributed.run"]:
                script_index = next(i for i, arg in enumerate(argv) if arg.startswith("scripts/"))
                _assert_flags([sys.executable, "-m", "torch.distributed.run"], argv[3:script_index])
                argv = ["python", *argv[script_index:]]
            if argv[0] == "python":
                if argv[1].startswith("scripts/training/"):
                    script = Path(argv[1]).relative_to("scripts/training").as_posix()
                    config = scratch_recipes.get(argv[2], Path(argv[2]))
                    assert (REPO_ROOT / argv[1]).is_file() and config.is_file()
                    args = [str(config), *argv[3:]]
                    parser = parser_for(script)
                    parser.parse_dict(parser.load_values(args))
                    trained.add(script)
                    continue
                if argv[1] == "-m":
                    module_name, args = argv[2], argv[3:]
                    spec = importlib.util.find_spec(module_name)
                    assert spec is not None and spec.origin and Path(spec.origin).is_file()
                    if spec.submodule_search_locations:
                        module_name += ".__main__"
                else:
                    assert Path(argv[1]).is_file()
                    module_name, args = ".".join(Path(argv[1]).with_suffix("").parts), argv[2:]
                numeric = {
                    "TEACHER_ITEMS": "2",
                    "TEACHER_USD": "1",
                    "SCREEN_USD": "1",
                    "OSS_OFFLINE_STEPS": "1",
                    "MODAL_SMOKE_USD": "1",
                    "INPUT_PRICE": "2",
                    "OUTPUT_PRICE": "3",
                    "OSS_REPLAY_ROWS": "2",
                    "QWEN_REPLAY_ROWS": "2",
                    "SEED": "0",
                    "WARM_SEED": "0",
                    "CONFIRM_SEED": "1",
                    "TRACK": "ft-hf",
                    "SOURCE_STAGE": "warm-start",
                    "PANEL": "dev",
                    "WHITECIRCLE_REGION": "eu",
                }
                module = importlib.import_module(module_name)
                args = [arg for arg in args if arg not in {"&", "&&", ";", "|"}]
                parsed = _parse_module(module, [numeric.get(arg.removeprefix("$"), arg) for arg in args], monkeypatch)
                if module_name == "tread_quant.generate" and parsed.split == "final":
                    assert parsed.plan == Path("tread_quant/configs/final-split.yaml")
                    assert parsed.admit and parsed.backend == "bwrap" and parsed.start in (None, 0)
                    assert parsed.family is None and parsed.panel is None
                    module.load_final_split(parsed.plan)
                elif module_name == "tread_quant.generate" and parsed.split == "dev":
                    assert parsed.plan == dev_plan and parsed.admit and parsed.backend == "bwrap"
                    assert parsed.start is None and parsed.family is None and not parsed.salt
                    dev_outputs.append((parsed.panel, parsed.out))
                modules.add(module_name)
            elif argv[0] == "bash":
                assert Path(argv[1]).is_file()
                _assert_flags(argv[:2], argv[2:])
                tool_calls.add(tuple(argv[:2]))
            elif argv[:2] == ["docker", "compose"]:
                i = next(i for i, word in enumerate(argv) if word in {"up", "down"})
                assert Path(argv[argv.index("-f") + 1]).is_file()
                _assert_flags(argv[:2], argv[2:i])
                _assert_flags([*argv[:2], argv[i]], argv[i + 1 :])
                tool_calls.add(tuple(argv[:2]))
            elif argv[0] == "hf":
                i = 3 if argv[1] == "jobs" else 2
                _assert_flags(argv[:i], argv[i:])
                tool_calls.add(tuple(argv[:i]))
            elif argv[:2] == ["git", "show"]:
                assert len(argv) == 5 and argv[3] == ">" and argv[2].endswith(":competition/submission.yaml")
                tool_calls.add(tuple(argv[:2]))
            else:
                pytest.fail(f"unrecognized command: {line}")
        except (AssertionError, SystemExit, ValueError) as exc:
            pytest.fail(f"{line}\n{exc}")
    assert [panel for panel, _ in dev_outputs] == list(generate.load_dev_panels(dev_plan))
    assert len({out for _, out in dev_outputs}) == len(dev_outputs)
    assert trained == {"sft.py", "grpo/environmental.py", "grpo/offline.py"}
    assert {"scripts.tread.export_checkpoint", "tread_quant.traces", "tread_quant.general.summary"} <= modules
    assert "scripts.tread.dev_budget" in modules
    assert ("bash", "scripts/tread/score_model.sh") in tool_calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
