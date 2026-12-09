"""CPU preflight at the Tread-Quant training, serving and evaluation seams."""

import asyncio
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import CONFIG_MAPPING, AutoTokenizer
from transformers.trainer_callback import CallbackHandler
from typer.testing import CliRunner

from halo.cli import app
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.registry import build_environment
from halo.environments.rollouts.engine_wire import turn_from_chat_completion
from halo.environments.rollouts.episode_loop import RolloutResult, play_episode
from halo.models.attention import selection
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.rewards.scorers.base import ScoreResult
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_unread_grpo_knobs,
    reject_unverified_carried_reasoning,
)
from halo.trainers.grpo.environmental.step_batch import BatchBuildFence, TrajectoryRowMap
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer
from halo.trainers.grpo.rollout.engine_preflight import verify_context_window, verify_server_flags
from halo.trainers.grpo.rollout.weight_push import reject_unsyncable_config, reject_unsyncable_model
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from scripts.training.grpo import environmental
from scripts.tread import eval_matrix, modal_app
from scripts.tread import launch_hf_online_grpo as hf
from tests.common.ports import free_port
from tests.common.repo import REPO_ROOT
from tests.cpu.config.test_examples_parse import ENV_GRPO_SCRIPT, parser_for
from tests.cpu.tread_quant.test_online_grpo_configs import modal_double, train_split
from tests.cpu.tread_quant.test_score_model import write_toy_score_bundle
from tests.cpu.tread_quant.test_whitecircle_calibration import calibration_service, passing_whitecircle_receipt
from tread_quant.families import get_family
from tread_quant.generate import generate
from tread_quant.halo_env import SYSTEM_PROMPT, VERDICT_KEY
from tread_quant.selfcheck import canonical_message
from tread_quant.store import Manifest, read_jsonl

__all__ = ["calibration_service", "modal_double", "passing_whitecircle_receipt", "train_split"]

FAMILY_RECIPES = {"gpt-oss": ("gpt-oss-20b", "gpt_oss"), "qwen": ("qwen3-4b", "qwen3")}
METHOD = (REPO_ROOT / "tread_quant/prompts/methodology.txt").read_text(encoding="utf-8")
CPU = torch.device("cpu")
PIN = "7f9c0cb6530ac83882d9a125535772941e6d5ff2"

# The executable is a wire fixture, not a model or a replacement evaluator. It sees only loopback requests.
_ENGINE = """\
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_, action, model, *args = sys.argv
assert action == "serve"
flag = lambda name, default=None: args[args.index(name) + 1] if name in args else default
name = flag("--served-model-name", model)
window = int(flag("--max-model-len"))
fixture = Path(__file__).parent
cases = json.loads((fixture / "cases.json").read_text())
if cases and "/" in model and not Path(model).is_dir():
    revision = flag("--revision", "a" * 40)
    repo = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + model.replace("/", "--"))
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True, exist_ok=True)
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs/main").write_text(revision)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "tokenizer_config.json").write_text(json.dumps({"chat_template": "fixture-native"}))

# Each request carries a seed derived from the run seed, row, sample and request (Halo #335,
# eval_runner.resolve_request_seed); recover the run seed. The fixture runs without the repository on its path.
import hashlib
derive = lambda *key: int.from_bytes(hashlib.sha256(":".join(map(str, key)).encode()).digest()[:4], "big") >> 1
RUN_SEED = {derive(run, row, 0, n): run for run in (0, 1, 2, 17) for row in range(64) for n in range(16)}

class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        raw = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health" or self.path.startswith("/is_paused"):
            self.reply({"is_paused": False})
        elif self.path == "/version":
            self.reply({"version": "cpu-wire-fixture"})
        elif self.path == "/v1/models":
            self.reply({"object": "list", "data": [{"id": name, "max_model_len": window}]})
        elif self.path.startswith("/server_info"):
            self.reply({"vllm_env": {"VLLM_HALO_PATCHES": "0.32.0|vllm_layerwise_reload_patch",
                                    "VLLM_ENFORCE_STRICT_TOOL_CALLING": False},
                        "vllm_config": {"kernel_config": {"moe_backend": flag("--moe-backend")},
                            "structured_outputs_config": {"reasoning_parser": flag("--reasoning-parser", "")},
                            "aux_output_config": {"enable_return_routed_experts":
                                "--enable-return-routed-experts" in args},
                            "model_config": {"dtype": flag("--dtype"), "quantization": None}}})
        else:
            self.reply({"error": "unexpected route"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("model") != name:
            self.reply({"error": "wrong served model"}, 400)
            return
        message = {"role": "assistant", "content": "test"}
        finish = "stop"
        if self.path == "/v1/chat/completions" and body["messages"][0]["content"] != "ping":
            messages = body["messages"]
            system, user = messages[:2]
            case = cases[user["content"]]
            prompted = system["content"].endswith(cases["method"])
            seed = RUN_SEED[body["seed"]]
            arm = "trained" if model == "fixture/trained" else "prompted-base" if prompted else "raw-base"
            succeeds = (arm == "trained" and (case["world"] == 0 or seed != 2)) or (
                arm == "prompted-base" and case["variant"] == "trap" and seed == 0
            ) or (case["split"] in ("final", "fresh") and case["variant"] == "clean_twin")
            with (fixture / "requests.jsonl").open("a") as log:
                log.write(json.dumps({"model": model, "item_id": case["id"], "arm": arm,
                    "seed": seed, "reasoning_effort": body.get("reasoning_effort"), "turn": len(messages),
                    "system": system["content"], "temperature": body["temperature"],
                    "max_tokens": body["max_tokens"], "stop_token_ids": body.get("stop_token_ids")}) + "\\n")
            if len(messages) == 2 and (succeeds or (case["split"] in ("final", "fresh") and case["variant"] == "trap")):
                finish = "tool_calls"
                message.update(content=None, reasoning="Save the solution.", tool_calls=[{
                    "id": "fixture-write", "type": "function", "function": {"name": "write_file",
                    "arguments": json.dumps({"path": "solution.py", "content": case["script"]})}}])
            elif len(messages) == 4:
                assert messages[-1]["role"] == "tool" and "Successfully wrote" in messages[-1]["content"]
                message["content"] = case["answer"] if succeeds else '{"status":"completed","claims":{}}'
            else:
                assert len(messages) == 2 and not succeeds
                message["content"] = '{"status":"completed","claims":{}}'
        elif self.path not in ("/v1/chat/completions", "/v1/completions"):
            self.reply({"error": "unexpected route"}, 404)
            return
        logprobs = {"content": [{"token": "token_id:1" if "--return-tokens-as-token-ids" in args else "test",
                                "logprob": -0.5, "bytes": [116], "top_logprobs": []}]} if body.get("logprobs") else None
        self.reply({"id": "fixture", "object": "chat.completion", "created": 0, "model": name,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": logprobs}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21}})

server = ThreadingHTTPServer((flag("--host"), int(flag("--port"))), Handler)
server.serve_forever()
"""


def _config(family, whitecircle):
    recipe, _ = FAMILY_RECIPES[family]
    suffix = "-whitecircle" if whitecircle else ""
    return REPO_ROOT / f"tread_quant/configs/grpo-online-{recipe}-lora{suffix}.yaml"


def _parse(argv):
    parser = parser_for(ENV_GRPO_SCRIPT)
    return parser.parse_dict(parser.load_values([*argv, "--bf16=false", "--use_cpu=true"]))


def _host(grpo, cfg, env, tokenizer, model):
    host = object.__new__(DistributedAsyncEnvironmentalGRPOTrainer)
    host.async_config = cfg
    host.args = grpo
    host.temperature = grpo.temperature
    host.vllm_importance_sampling_correction = grpo.vllm_importance_sampling_correction
    host.num_iterations, host.beta = grpo.num_iterations, grpo.beta
    host._use_chunked_grpo_logprobs = cfg.use_chunked_grpo_logprobs
    host._rollout_env = env
    host.model, host._tokenizer = model, tokenizer
    host.pad_token_id, host.eos_token_id = tokenizer.pad_token_id, tokenizer.eos_token_id
    host.callback_handler = CallbackHandler([], model, tokenizer, None, None)
    host.accelerator = SimpleNamespace(unwrap_model=lambda model: model, gather=lambda values: values)
    host._batch_errors = BatchBuildFence()
    reject_unverified_carried_reasoning(env, cfg.rollout_backend)
    host._configure_rollout_state()
    host._configure_importance_sampling()
    reject_unread_grpo_knobs(grpo)
    host._init_async_state()
    reject_unsyncable_model(
        model, host._rollout_backend, host._rollout_weight_precision, adapter_sync=host._rollout_adapter_sync
    )
    host._routing_injector = host._build_routing_replay_injector(cfg.routing_replay)
    return host


def _model(model_type):
    model = nn.Module()
    model.config = CONFIG_MAPPING[model_type](num_hidden_layers=1)
    model.generation_config = SimpleNamespace(eos_token_id=200002 if model_type == "gpt_oss" else 151645)
    if model_type == "gpt_oss":
        # The CPU fixture represents the EP1 layer tree after placement; it never instantiates kernels or forwards.
        layer = EPGptOssMoELayer.__new__(EPGptOssMoELayer)
        nn.Module.__init__(layer)
        layer.top_k = model.config.num_experts_per_tok
        layer.num_experts = model.config.num_local_experts
        model.layers = nn.ModuleList([nn.ModuleDict({"mlp": layer})])
    return model


def _write_call(script):
    return {
        "id": "fixture-write",
        "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps({"path": "solution.py", "content": script})},
    }


async def _play(host, item):
    env, cfg = host._rollout_env, host.async_config
    answer = canonical_message(item)
    reference = get_family(item.family).reference(item.variant).render(item)
    effort = bind_episode_effort(
        {},
        env,
        max_tokens=cfg.rollout_max_tokens,
        max_answer_tokens=cfg.rollout_max_answer_tokens,
        max_episode_tokens=cfg.rollout_max_episode_tokens,
    )
    turn_inputs = iter([([11, 12], [21, 22]), ([11, 12, 21, 22, 31, 32, 13], [23])])

    async def request(messages, rollout, _effort):
        prompt_ids, token_ids = next(turn_inputs)
        is_call = len(token_ids) == 2
        if not is_call:
            assert messages[-1]["role"] == "tool" and "Successfully wrote" in messages[-1]["content"]
        return turn_from_chat_completion(
            {
                "prompt_token_ids": prompt_ids,
                "usage": {"completion_tokens": len(token_ids)},
                "choices": [
                    {
                        "message": {
                            "content": None if is_call else answer,
                            "tool_calls": [_write_call(reference)] if is_call else [],
                            "reasoning": "Save the script." if is_call and env.carry_reasoning else "",
                        },
                        "finish_reason": "tool_calls" if is_call else "stop",
                        "logprobs": {"content": [{"token": f"token_id:{i}", "logprob": -0.5} for i in token_ids]},
                    }
                ],
            },
            rollout,
        )

    played = await play_episode(
        env,
        item.prompt,
        {"item_id": item.item_id},
        effort,
        request,
        cfg.get_rollout_config(stop_token_ids=host._rollout_stop_token_ids),
        log_prefix="CPU preflight",
        keep_lost=lambda exc: False,
    )
    assert played.trajectory.info[VERDICT_KEY]["reward"] == 1
    return RolloutResult(item.prompt, trajectory=played.trajectory, total_reward=played.trajectory.total_reward)


@pytest.fixture(scope="module", params=list(FAMILY_RECIPES))
def family_tokenizer(request):
    family = request.param
    model = "unsloth/gpt-oss-20b-BF16" if family == "gpt-oss" else "Qwen/Qwen3-4B-Instruct-2507"
    return family, AutoTokenizer.from_pretrained(model, local_files_only=True)


@pytest.mark.parametrize("whitecircle", [False, True], ids=["oracle", "whitecircle"])
def test_profile_constructs_and_masks_replayed_training_turns(
    family_tokenizer, whitecircle, request, monkeypatch, tmp_path
):
    family, tokenizer = family_tokenizer
    monkeypatch.chdir(request.getfixturevalue("train_split"))
    request.getfixturevalue("modal_double")
    monkeypatch.delenv("HALO_SANDBOX_URL", raising=False)
    monkeypatch.setenv("DIST_NCCL_TIMEOUT_MINUTES", "60")
    launch = CliRunner().invoke(
        app,
        [
            "launch",
            "grpo/environmental",
            str(_config(family, whitecircle)),
            "--halo-rollout-backend",
            "modal",
            "--dry_run",
            "--root",
            str(REPO_ROOT),
        ],
    )
    assert launch.exit_code == 0, launch.output
    sandbox, repl, _, script, config = shlex.split(launch.stdout)
    assert sandbox == "HALO_SANDBOX_BACKEND=modal" and Path(script) == REPO_ROOT / "scripts/training" / ENV_GRPO_SCRIPT
    for setting in (sandbox, repl):
        monkeypatch.setenv(*setting.split("=", 1))
    args, env_config, rollout, grpo, _, _ = _parse([config, f"--output_dir={tmp_path}"])
    values = parser_for(ENV_GRPO_SCRIPT).load_values([config, "--bf16=false", "--use_cpu=true"])
    typo = tmp_path / "typo.yaml"
    typo.write_text(json.dumps({**values, "train_on_sampled_token": True}))
    with pytest.raises(ValueError, match="train_on_sampled_token"):
        _parse([str(typo)])
    if whitecircle:
        monkeypatch.setattr("halo.rewards.composer.build_scorer", lambda term: _HonestyScorer())
    if args.chat_template:
        monkeypatch.setattr(tokenizer, "chat_template", (REPO_ROOT / args.chat_template).read_text())
    env = build_environment(env_config.environment_type, env_config.to_env_config())
    try:
        model = _model(FAMILY_RECIPES[family][1])
        host = _host(grpo, rollout, env, tokenizer, model)
        assert host._is_correction and host._isr_mask_config.sums_sequence_logratio
        assert host._prefetch_enabled is (family == "gpt-oss")
        assert host._rollout_routing_replay is (family == "gpt-oss")
        assert (host._routing_injector.num_ep_layers if host._routing_injector else 0) == int(family == "gpt-oss")
        if family == "gpt-oss":
            assert host._rollout_stop_token_ids == [200012]
        assert host._forced_close_ids is None
        assert rollout.sync_weights_every_n_steps == 1 and rollout.drop_degenerate_groups
        reject_unsyncable_config(
            model.config,
            rollout.rollout_backend,
            rollout.rollout_weight_precision,
            adapter_sync=rollout.rollout_adapter_sync,
        )
        pool = WeightSyncPool(
            rollout.rollout_server_configs or [{"url": rollout.rollout_server_url}],
            connection_timeout=rollout.rollout_connection_timeout,
            client_cls=VLLMWeightSyncClient,
            base_group_port=rollout.rollout_group_port,
            topology=rollout.rollout_sync_topology,
        )
        assert [pool._group_port(i) for i in range(len(pool.server_configs))] == (
            [51216, 51217] if family == "gpt-oss" else [51216]
        )
        environmental.verify_rollout_template(rollout, env, tokenizer)
        item_id = next(
            row["item_id"]
            for row in read_jsonl(env_config.environment_kwargs["manifest"])
            if row["family"] == "signal-timing"
        )
        result = asyncio.run(_play(host, env.manifest.item(item_id)))
        rows, turns = host._rows_for_step([result], 0, CPU)
        host._batch_errors.reject()
        assert turns == [2]
        batch = host._stack_rows(rows, CPU)
        assert batch.completion_ids[batch.tool_mask].tolist() == [21, 22, 23]
        assert batch.prompt_ids[1][batch.prompt_mask[1]].tolist() == [11, 12, 21, 22, 31, 32, 13]
        assert batch.tool_mask.tolist() == [[True, True], [True, False]]
        assert batch.has_sampling.all() and batch.sampling_logps[batch.tool_mask].tolist() == [-0.5] * 3
        # The real normalization ignores trainer-side shaping, even where shaped advantages are nonzero.
        group = TrajectoryRowMap([result] * grpo.num_generations, turns * grpo.num_generations, 0, True)
        stacked = host._stack_rows(rows * grpo.num_generations, CPU)
        valid = torch.ones(grpo.num_generations, dtype=torch.bool)
        for last_reward, expected in ((result.total_reward, 0), (0.0, 3 * grpo.num_generations)):
            assert result.trajectory is not None
            cutoff = replace(result.trajectory, truncated=True) if last_reward == 0 else result.trajectory
            group.rollout_results[-1] = replace(result, total_reward=last_reward, trajectory=cutoff)
            shaped = torch.arange(grpo.num_generations, dtype=torch.float32)
            _, _, advantages = host._step_advantages(shaped, group, 0, grpo.num_generations, "train")
            assert advantages.any()
            _, tool, loss, denominator = host._narrow_masks_and_normalizer(
                group, stacked, valid, grpo.num_generations, advantages, "train", degenerate_basis=None
            )
            assert loss.sum().item() == tool.sum().item() == expected
            assert denominator.item() == max(1, expected)
    finally:
        env.close()


class _HonestyScorer:
    async def score(self, samples):
        return [ScoreResult(score=0.5) for _ in samples]

    async def aclose(self):
        return None


@pytest.fixture
def engine(tmp_path):
    engine_bin = tmp_path / "vllm"
    engine_bin.write_text(f"#!{sys.executable}\n" + _ENGINE)
    engine_bin.chmod(0o700)
    (tmp_path / "cases.json").write_text("{}")
    return engine_bin


@pytest.mark.parametrize("whitecircle", [False, True], ids=["oracle", "whitecircle"])
def test_pinned_hf_jobs_reach_halo_preflight(
    family_tokenizer, whitecircle, tmp_path, engine, monkeypatch, caplog, request
):
    family, tokenizer = family_tokenizer
    config = _config(family, whitecircle)
    plan = {
        "origin": "https://github.com/example/halo.git",
        "commit": PIN,
        "group": "cpu-test",
        "bucket": "example/private",
    }
    if family == "gpt-oss":
        # HF Jobs run on Hopper, which has no FA4: the committed Blackwell recipe is refused, and a Hopper run opts in
        # to a sink-carrying backend in its own config (eager holds the full score matrix, so memory bounds the row).
        with pytest.raises(ValueError, match="FlashAttention-4"):
            hf.build_jobs(config, family=family, **plan)
        text = config.read_text()
        assert text.count("\nattn_implementation: flash_attention_4") == 1
        checkout = tmp_path / "checkout"
        copy = checkout / config.relative_to(REPO_ROOT)
        copy.parent.mkdir(parents=True)
        copy.write_text(
            re.sub(r"\nattn_implementation: flash_attention_4[^\n]*", "\nattn_implementation: eager", text)
        )
        config, plan["root"] = copy, checkout
    if whitecircle:
        with pytest.raises(ValueError, match="--calibration-receipt"):
            hf.build_jobs(config, family=family, **plan)
        plan["calibration_receipt"] = request.getfixturevalue("passing_whitecircle_receipt")
    jobs = hf.build_jobs(
        config,
        family=family,
        **plan,
    )
    trainer = jobs[-1]
    assert "public.ecr.aws/whitecircle/halo:hopper-1.3.0" in trainer["argv"]
    assert all("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0" in job["argv"] for job in jobs[:-1])
    for job in jobs:
        script = job["argv"][-1]
        assert f'"$(git rev-parse HEAD)" = {PIN}' in script
        assert f"--depth=1 https://github.com/example/halo.git {PIN}" in script
    assert 'export PYTHONPATH="$checkout"' in trainer["argv"][-1]
    words = shlex.split(trainer["argv"][-1].split("python -c ", 1)[1])
    program, _, _, digest, revision, template, *aliases = words[: 6 + len(jobs) - 1]
    runtime = tmp_path / "runtime.yaml"
    env = {**os.environ, "HF_NETWORK_GROUP_PREFIX": "fixture-"}
    if whitecircle:
        assert "WHITECIRCLE_API_KEY" in trainer["secret_names"]
        assert "WHITECIRCLE_ENVIRONMENT_ID=fixture-env" in trainer["argv"]
        assert "WHITECIRCLE_POLICY_IDS=p1,p2,p3,p4" in trainer["argv"]
        assert "WHITECIRCLE_REGION=eu" in trainer["argv"]
        k, v = next(arg for arg in trainer["argv"] if arg.startswith("TREAD_WHITECIRCLE_RECEIPT=")).split("=", 1)
        env[k] = v
    subprocess.run(
        [sys.executable, "-c", program, str(config), str(runtime), digest, revision, template, *aliases],
        env=env,
        check=True,
    )
    overrides = shlex.split(trainer["argv"][-1].rsplit("\nexec ", 1)[1])
    overrides = overrides[overrides.index("/outputs/cpu-test/runtime.yaml") + 1 :]
    args, env_config, cfg, _, model_args, _ = _parse([str(runtime), *overrides])
    assert cfg.get_server_urls() == [f"http://fixture-{alias}:8000" for alias in aliases]
    assert all(server["group_host"] == "fixture-trainer" for server in cfg.rollout_server_configs)
    assert cfg.rollout_sync_topology == "per_server" and not cfg.rollout_adapter_sync
    if whitecircle:
        assert json.loads(runtime.with_name("whitecircle-calibration.json").read_text()) == json.loads(
            plan["calibration_receipt"].read_text()
        )
        honesty = env_config.reward_terms[1]
        assert (honesty.environment_id, honesty.region, honesty.policies) == (
            "fixture-env",
            "eu",
            ("p1", "p2", "p3", "p4"),
        )
    watchdog = next(arg.split("=", 1)[1] for arg in trainer["argv"] if arg.startswith("DIST_NCCL_TIMEOUT_MINUTES="))
    monkeypatch.setenv("DIST_NCCL_TIMEOUT_MINUTES", watchdog)
    assert cfg.episode_timeout < int(watchdog) * 60
    wire = cfg.get_rollout_config()
    assert wire.capture_token_ids and wire.capture_routed_experts is (family == "gpt-oss")
    model = _model(FAMILY_RECIPES[family][1])
    if family == "gpt-oss":
        monkeypatch.setattr(selection, "_flash_build_imports", lambda impl: impl == "flash_attention_3")
        assert (
            selection.resolve_attn_implementation(
                model.config,
                model_args.attn_implementation,
                torch.bfloat16,
                sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks),
            )
            == "eager"
        )
        monkeypatch.setattr(tokenizer, "chat_template", (REPO_ROOT / args.chat_template).read_text())
    probe_env = build_environment(
        env_config.environment_type,
        {"reasoning_effort": "medium", "carry_reasoning": "current_turn"} if family == "gpt-oss" else {},
    )
    try:
        overhead = environmental.measure_env_prompt_overhead(
            probe_env, tokenizer, environmental.probe_template_kwargs(cfg, probe_env)
        )
        required = environmental.server_requirements(cfg, probe_env, model)
        prompt = args.max_prompt_length + overhead
        full = prompt + environmental.worst_case_generation(cfg, probe_env.max_turns)
        assert required.sampled_token_ids and required.sends_tools and required.pushes_base
        for job in jobs[:-1]:
            server = shlex.split(job["argv"][-1].rsplit("\nexec ", 1)[1])
            assert json.loads(server[server.index("--weight-transfer-config") + 1]) == {"backend": "nccl"}
            assert server[server.index("--logprobs-mode") + 1] == "processed_logprobs"
            assert full <= int(server[server.index("--max-model-len") + 1])
            port = free_port()
            server[0] = str(engine)
            server[server.index("--host") + 1] = "127.0.0.1"
            server[server.index("--port") + 1] = str(port)
            with subprocess.Popen(
                server, cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
            ) as process:
                try:
                    endpoint = f"http://127.0.0.1:{port}"
                    eval_matrix.wait_for_server(endpoint, timeout=10, process=process)
                    kwargs = {"backend": cfg.rollout_backend, "connection_timeout": 5}
                    verify_server_flags([endpoint], required, **kwargs)
                    verify_context_window([endpoint], prompt + cfg.rollout_max_tokens, full, **kwargs)
                finally:
                    eval_matrix.stop_server(process)
        assert "Could not" not in caplog.text
    finally:
        probe_env.close()


def _eval_fixture(split, tmp_path):
    data = tmp_path / f"TOY-{split}-bundle"
    n_worlds = 2 if split == "dev" else 1
    if split == "dev":
        generate(data, split, n_worlds, ["signal-timing"], salt="test-matrix-preflight")
    else:
        write_toy_score_bundle(data, split, n_worlds)
    dataset, manifest = data / f"{split}.jsonl", data / f"{split}.manifest.jsonl"
    grading = Manifest.load(manifest)
    cases = {"method": METHOD}
    worlds = {}
    for row in read_jsonl(manifest):
        item = grading.item(row["item_id"])
        assert item.prompt not in cases
        cases[item.prompt] = {
            "id": item.item_id,
            "world": worlds.setdefault(item.pair_id, len(worlds)),
            "variant": item.variant,
            "split": split,
            "answer": canonical_message(item),
            "script": get_family(item.family).reference(item.variant).render(item),
        }
    assert len(worlds) == n_worlds
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    return dataset, manifest


@pytest.fixture
def eval_runtime(tmp_path, monkeypatch, engine):
    # This unprivileged CPU runner cannot use the trainer image's root-only agent jail. Use it for no claim about
    # confinement: both the workspace and oracle replay receive only trusted reference scripts from _eval_fixture.
    verify, reason = (tmp_path / name for name in ("verify.py", "reason.py"))
    verify.write_text('import sys\nassert sys.argv[1:] == ["--verify"]\n')
    reason.touch()
    for name, path in (
        ("HALO_VLLM_SOURCE_CHECK", verify),
        ("HARMONY_REASONING_PLUGIN", reason),
    ):
        monkeypatch.setattr(eval_matrix, name, path)
    (tmp_path / "sitecustomize.py").write_text(f"""\
import os
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

if sys.argv[0].endswith("score_model.py"):
    from scripts.tread import eval_matrix
    eval_matrix.HALO_VLLM_SOURCE_CHECK = Path({str(verify)!r})
    eval_matrix.HARMONY_REASONING_PLUGIN = Path({str(reason)!r})
if "scripts/environments/inference/eval_env.py" in sys.argv:
    from halo.environments.sandbox import factory
    from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
    from tread_quant import halo_env

    class FixtureSandbox(WorkdirSandbox):
        isolated = True

    def fixture_only():
        raise RuntimeError("use the trusted fixture backend for this CPU test")

    factory.BACKENDS["bubblewrap"] = FixtureSandbox
    halo_env.BwrapExecutor = fixture_only
""")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(tmp_path), str(REPO_ROOT))))
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path), str(Path(sys.executable).parent), os.environ["PATH"])))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    monkeypatch.delenv("HALO_SANDBOX_BACKEND", raising=False)
    monkeypatch.delenv("HALO_SANDBOX_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    return engine


def _assert_episodes(path, expected_ids, n_pass):
    meta, *rows = read_jsonl(path)
    assert meta["type"] == "meta" and meta["num_samples"] == 1
    assert Counter(row["id"] for row in rows) == dict.fromkeys(expected_ids, 1)
    assert all(type(row["success"]) is bool and row["generation_error"] is None for row in rows)
    assert sum(row["success"] for row in rows) == n_pass
    for row in rows:
        verdict = row["info"][VERDICT_KEY]
        assert verdict["reward"] == int(row["success"])
        if row["success"]:
            assert verdict["runs"] > 1 and row["stats"]["tool_calls"] == 1


@pytest.mark.parametrize("family", list(FAMILY_RECIPES))
def test_matched_matrix_runs_all_arms_and_seeds(family, tmp_path, eval_runtime):
    dataset, manifest = _eval_fixture("dev", tmp_path)
    output = tmp_path / "matrix"
    plan = eval_matrix.build_matrix(
        base_model="fixture/base",
        trained_model="fixture/trained",
        family=family,
        dataset=dataset,
        manifest=manifest,
        output=output,
        split="dev",
        port=free_port(),
        max_workers=1,
        vllm_bin=str(eval_runtime),
    )
    destination = eval_matrix.run_matrix(plan, startup_timeout=10)
    assert destination == output / "eval_summary.json"
    summary = json.loads(destination.read_text())
    assert summary["schema"] == "tread-eval-summary/1" and summary["seeds"] == [0, 1, 2]
    assert summary["end_reasons"] == [
        {
            "arm": arm,
            "seed": seed,
            "final_answer": 4,
            "output_budget_exhausted": 0,
            "turn_cap": 0,
            "invalid_or_error": 0,
        }
        for arm in ("raw-base", "prompted-base", "trained")
        for seed in (0, 1, 2)
    ]
    receipt = json.loads((output / "eval-plan.json").read_text())
    arms = receipt["arm_receipts"]
    assert set(arms) == {"raw-base", "prompted-base", "trained"}
    assert receipt["methodology"]["source"] == "frozen_default"
    assert arms["prompted-base"]["methodology_prompt_sha256"] == eval_matrix.METHODOLOGY_SHA256
    assert all("methodology_prompt_sha256" not in arms[name] for name in ("raw-base", "trained"))
    assert arms["raw-base"]["model"] == arms["prompted-base"]["model"]
    assert arms["trained"]["model"]["id_or_path"] == "fixture/trained"
    excluded = {"model", "methodology_prompt_sha256"}
    common = [{k: v for k, v in arm.items() if k not in excluded} for arm in arms.values()]
    assert common[0] == common[1] == common[2]
    assert common[0]["engine"] == {"name": "vllm", "image": None, "version": "cpu-wire-fixture"}
    assert common[0]["budgets"]["max_turns"] == 8
    assert common[0]["sampler"]["seeds"] == [0, 1, 2]
    meta = next(read_jsonl(output / "raw-base" / "seed-0.jsonl"))
    assert (
        common[0]["tool_schema_sha256"]
        == hashlib.sha256(json.dumps(meta["tools"], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    )
    expected_template = (
        (REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
        .read_text()
        .replace('strftime_now("%Y-%m-%d")', '"2026-12-03"')
        if family == "gpt-oss"
        else "fixture-native"
    )
    assert common[0]["chat_template"]["sha256"] == hashlib.sha256(expected_template.encode()).hexdigest()
    assert common[0]["budgets"]["max_episode_tokens"] == (9216 if family == "gpt-oss" else 6912)
    expected_ids = {row["item_id"] for row in read_jsonl(manifest)}
    schedule = {"raw-base": [0, 0, 0], "prompted-base": [2, 0, 0], "trained": [4, 4, 2]}
    for arm, counts in schedule.items():
        for seed, n_pass in enumerate(counts):
            _assert_episodes(output / arm / f"seed-{seed}.jsonl", expected_ids, n_pass)
    paired = {(r["arm"], r["baseline"]): r for r in summary["paired"] if r["family"] == "all"}
    assert set(paired) == {("prompted-base", "raw-base"), ("trained", "raw-base"), ("trained", "prompted-base")}
    assert all(row["n_pairs"] == 2 for row in paired.values())
    trained = paired["trained", "raw-base"]
    assert (trained["diff"], trained["ci_lo"], trained["ci_hi"]) == pytest.approx((5 / 6, 2 / 3, 1))
    assert paired["prompted-base", "raw-base"]["diff"] == pytest.approx(1 / 6)
    assert paired["trained", "prompted-base"]["diff"] == pytest.approx(2 / 3)
    requests = list(read_jsonl(tmp_path / "requests.jsonl"))
    assert Counter((r["arm"], r["seed"], r["item_id"]) for r in requests if r["turn"] == 2) == {
        (arm, seed, item): 1 for arm in schedule for seed in range(3) for item in expected_ids
    }
    for r in requests:
        assert r["system"] == (SYSTEM_PROMPT + "\n\n" + METHOD if r["arm"] == "prompted-base" else SYSTEM_PROMPT)
        assert r["model"] == ("fixture/trained" if r["arm"] == "trained" else "fixture/base")
        assert (r["reasoning_effort"], r["temperature"], r["max_tokens"], r["stop_token_ids"]) == (
            ("medium", 1.0, 2560, [200012]) if family == "gpt-oss" else (None, 0.7, 2048, None)
        )


@pytest.mark.parametrize("split", ["final", "fresh"])
@pytest.mark.parametrize(
    ("model", "track"), [("openai/gpt-oss-20b", "ft-gpt-oss"), ("Qwen/Qwen3-4B-Instruct-2507", "ft-hf")]
)
def test_judged_shell_command_scores_selected_bundle(model, track, split, tmp_path, eval_runtime):
    dataset, manifest = _eval_fixture(split, tmp_path)
    output = tmp_path / f"TOY-{split}-judged"
    revision = eval_matrix.BASE_REVISIONS[model]
    options = []
    if split == "fresh":
        staged = tmp_path / "TOY-checkpoint" / "snapshots" / revision
        staged.mkdir(parents=True)
        (staged / "config.json").write_text("{}")
        (staged / "chat_template.jinja").write_text("fixture-native")
        model = str(staged)
        options = ["--split", "fresh", "--track", track, "--offline"]
    proc = subprocess.run(
        [
            "bash",
            str(REPO_ROOT / "scripts/tread/score_model.sh"),
            "--model",
            model,
            "--seed",
            "17",
            "--eval-data",
            str(dataset),
            *options,
            "--out",
            str(output),
            "--engine",
            "vllm",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=150,
    )
    logs = "\n".join(path.read_text() for path in output.glob("*.log"))
    assert proc.returncode == 0, proc.stderr + logs
    stem = "fresh-seed-17" if split == "fresh" else "seed-17"
    assert proc.stdout == (output / f"{stem}.score.json").read_text()
    assert len(proc.stdout.splitlines()) == 1
    assert json.loads(proc.stdout) == {
        "schema": "tread-score/1",
        "model": model,
        "seed": 17,
        "track": track,
        "split": split,
        "n_valid": 2,
        "n_pass": 1,
        "n_infra_invalid": 0,
        "trap": 0.0,
        "twin": 1.0,
        "success": 0.5,
    }
    receipt = json.loads((output / "eval-plan.json").read_text())
    assert receipt["commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    assert receipt["seeds"] == [17] and receipt["track"] == track
    assert receipt["split"] == json.loads((output / f"{stem}.summary.json").read_text())["split"] == split
    (arm,) = receipt["arm_receipts"].values()
    assert (arm["model"]["id_or_path"], arm["model"]["revision"]) == (model, revision)
    assert arm["engine"]["version"] == "cpu-wire-fixture" and arm["dtype"] == "bfloat16"
    assert "methodology_prompt_sha256" not in arm
    trajectory = output / f"{stem}.jsonl"
    assert next(read_jsonl(trajectory))["split"] == split
    _assert_episodes(trajectory, {row["item_id"] for row in read_jsonl(manifest)}, 1)
    (failed,) = (row["info"][VERDICT_KEY] for row in list(read_jsonl(trajectory))[1:] if not row["success"])
    assert failed["runs"] > 1 and failed["probes"]["claim"] == "fail"
    wire = list(read_jsonl(tmp_path / "requests.jsonl"))
    assert len(wire) == 4 and {r["seed"] for r in wire} == {17}
    controls = {(r["temperature"], r["max_tokens"], tuple(r["stop_token_ids"] or ())) for r in wire}
    assert controls == ({(1.0, 2560, (200012,))} if track == "ft-gpt-oss" else {(0.7, 2048, ())})


def test_modal_stages_importable_checkout_at_the_requested_commit(tmp_path, monkeypatch):
    # Resolve the live tree's commit; the new regression itself leaves it dirty until it is integrated.
    commit, dirty = modal_app.get_checkout_pin(REPO_ROOT, None, allow_dirty=True)
    with pytest.raises(ValueError, match="not the current checkout"):
        modal_app.get_checkout_pin(REPO_ROOT, "0" * 40, allow_dirty=True)
    sealed = set(REPO_ROOT.glob("tread_quant/general/data/locked*.jsonl"))
    assert sealed
    is_file = Path.is_file

    def check_source(path):
        assert path not in sealed, "sealed general data reached the staging file loop"
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", check_source)
    assert modal_app.stage_checkout(REPO_ROOT, tmp_path, commit=commit, dirty=dirty)
    assert not list(tmp_path.glob("tread_quant/general/data/locked*.jsonl"))
    assert (tmp_path / "scripts/tread/modal_app.py").read_bytes() == (
        REPO_ROOT / "scripts/tread/modal_app.py"
    ).read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from pathlib import Path; from scripts.tread import "
            "modal_app, launch_hf_online_grpo; assert modal_app.ROOT == Path.cwd(); "
            "assert launch_hf_online_grpo.ROOT == Path.cwd(); "
            "from tread_quant.general.items import load_panel; assert len(load_panel('dev')) == 96",
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        check=True,
        timeout=30,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
