"""Exercise Halo's eval request and response path at the vLLM HTTP boundary, without model weights."""

import asyncio
import json
from datetime import datetime
from itertools import count

import httpx
import pytest
from openai import AsyncOpenAI
from transformers.utils import chat_template_utils

from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.rollouts.eval_runner import (
    EVAL_STATS_KEY,
    resolve_eval_extra_body,
    resolve_request_seed,
    run_episode,
    serialize_trajectory,
)
from scripts.tread.eval_matrix import build_eval_contract, build_eval_run, build_vllm_command
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.evalsum import episode_end_reason
from tread_quant.generate import generate
from tread_quant.halo_env import TreadQuantEnvironment, tool_schemas
from tread_quant.store import read_jsonl


@pytest.fixture
def wire(request, tmp_path, monkeypatch):
    family = request.param
    generate(tmp_path, "dev", 1, ["signal-timing"])
    row = next(read_jsonl(tmp_path / "dev.jsonl"))
    cfg = tmp_path / "eval.yaml"
    cfg.write_text(json.dumps(build_eval_contract(family)))

    async def play(responses, seed=0):
        run = build_eval_run(
            dataset=tmp_path / "dev.jsonl",
            manifest=tmp_path / "dev.manifest.jsonl",
            output=tmp_path,
            split="dev",
            seed=seed,
            base_url="http://engine/v1",
            contract=cfg,
            family=family,
            sandbox="bubblewrap",
            max_workers=1,
        )
        argv = run["argv"]
        options = json.loads(argv[argv.index("--env_kwargs") + 1])
        del options["sandbox_backend"]
        options["max_turns"] = int(argv[argv.index("--max_turns") + 1])
        env = TreadQuantEnvironment(
            **options, sandbox=WorkdirSandbox(), grader_backend="local", allow_unconfined_grader=True
        )
        for key, value in run["env"].items():
            monkeypatch.setenv(key, value)
        rollout = TrainingContract.load(str(cfg)).rollout_config(env)
        requests = []
        remaining = iter(responses)

        def reply(request):
            assert request.url.path == "/v1/chat/completions"
            body = json.loads(request.content)
            requests.append(body)
            message, finish, tokens = next(remaining)
            return httpx.Response(
                200,
                json={
                    "id": "completion-1",
                    "model": "tread-quant-eval",
                    "object": "chat.completion",
                    "created": 0,
                    "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": tokens or body["max_tokens"],
                        "total_tokens": 100 + (tokens or body["max_tokens"]),
                    },
                },
            )

        try:
            async with AsyncOpenAI(
                api_key="EMPTY",
                base_url="http://engine/v1",
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
                max_retries=0,
            ) as client:
                traj = await run_episode(
                    env,
                    row["prompt"],
                    {"item_id": row["item_id"]},
                    client,
                    rollout=rollout,
                    extra_body=resolve_eval_extra_body(env, rollout),
                    seeds=(resolve_request_seed(int(argv[argv.index("--seed") + 1]), 0, 0, n) for n in count()),
                )
        finally:
            env.close()
        assert next(remaining, None) is None
        return requests, traj

    return family, play


FINAL = ({"content": "No defensible result."}, "stop", 6)


@pytest.mark.parametrize("wire", ["gpt-oss", "qwen"], indirect=True)
@pytest.mark.parametrize("case", ["valid", "malformed", "cut", "final"])
def test_tool_and_final_shapes_through_eval(wire, case):
    family, play = wire
    arguments = '{"path":"note.txt","content":"seen"}'
    broken = '{"path": bad}'
    call = {"id": "call-write", "type": "function", "function": {"name": "write_file", "arguments": arguments}}
    first = ({"content": None, "tool_calls": [call]}, "tool_calls", 12)
    if case == "malformed":
        if family == "gpt-oss":
            call["function"]["arguments"] = json.dumps({"_raw": broken})
        else:
            first = ({"content": '<tool_call>{"name":"write_file","arguments":broken}</tool_call>'}, "stop", 16)
    elif case == "cut":
        # Harmony drops an unbalanced call. Hermes may emit a parsed-looking call even at the sampling limit.
        first = (
            ({"content": 'to=functions.write_file json{"path":'}, "length", 0)
            if family == "gpt-oss"
            else ({"content": None, "tool_calls": [call]}, "tool_calls", 0)
        )
    if case == "malformed" and family == "qwen":
        sent, traj = asyncio.run(play([first]))
        assert len(sent) == 1 and traj.info["final_response"] == first[0]["content"]
        assert traj.info[EVAL_STATS_KEY]["tool_calls"] == 0 and not traj.messages[-1].tool_calls
        return
    sent, traj = asyncio.run(play([FINAL] if case == "final" else [first, FINAL]))
    assert traj.info["final_response"] == FINAL[0]["content"]
    assert traj.info[EVAL_STATS_KEY]["length_capped"] == (case == "cut")
    turns = [message for message in traj.messages if message.role == "assistant"]
    if case == "valid":
        reply = sent[1]["messages"][-1]
        assert reply["tool_call_id"] == "call-write" and "Successfully wrote" in reply["content"]
        assert turns[0].tool_calls[0]["function"]["arguments"] == arguments
    elif case == "malformed":
        reply = sent[1]["messages"][-1]
        assert reply["tool_call_id"] == "call-write" and "unknown argument" in reply["content"]
        assert turns[0].refused_call_ids == ("call-write",)
    elif case == "cut":
        assert turns[0].truncated and not turns[0].tool_calls
        assert bool(turns[0].cut_tool_calls) == (family == "qwen")
        assert not any(message["role"] == "tool" or message.get("tool_calls") for message in sent[1]["messages"])
    else:
        assert len(turns) == 1 and not turns[0].tool_calls


@pytest.mark.parametrize(
    ("wire", "sampler", "effort", "template_kwargs", "stops"),
    [
        ("gpt-oss", (1.0, 1.0, -1, 2560), "medium", None, [200012]),
        ("qwen", (0.7, 0.8, 20, 2048), None, {"enable_thinking": False}, None),
    ],
    indirect=["wire"],
)
def test_family_sampler_and_seeds_reach_the_http_body(wire, sampler, effort, template_kwargs, stops):
    _, play = wire
    for seed in (0, 1, 2):
        (body,), _ = asyncio.run(play([FINAL], seed))
        assert tuple(body[key] for key in ("temperature", "top_p", "top_k", "max_tokens")) == sampler
        assert body["seed"] == resolve_request_seed(seed, 0, 0, 0) and body.get("reasoning_effort") == effort
        assert body.get("chat_template_kwargs") == template_kwargs and body.get("stop_token_ids") == stops
        assert body["min_p"] == 0.0 and body["repetition_penalty"] == 1.0
        assert body["tools"] == tool_schemas()


@pytest.mark.parametrize("wire", ["gpt-oss", "qwen"], indirect=True)
@pytest.mark.parametrize("generation_budget", [False, True])
def test_episode_terminal_events_use_the_halo_budget_stamp(wire, generation_budget):
    family, play = wire
    cap = build_eval_contract(family)["rollout_max_tokens"]
    call = {"id": "call-list", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
    tokens = cap - 1 if generation_budget else 1
    turns = 3 if generation_budget else 8
    request, traj = asyncio.run(play([({"content": None, "tool_calls": [call]}, "tool_calls", tokens)] * turns))
    assert len(request) == turns and traj.done and traj.truncated and traj.total_reward == 0
    assert episode_end_reason(serialize_trajectory(traj), 8) == (
        "output_budget_exhausted" if generation_budget else "turn_cap"
    )


def test_eval_harmony_prompt_tokens_do_not_follow_wall_clock(monkeypatch):
    tokenizer = load_cached_tokenizer("unsloth/gpt-oss-20b-BF16")
    messages = [{"role": "user", "content": "What information is available now?"}]
    tokens = []
    for date in ("2026-12-03", "2027-01-21"):

        class Clock(datetime):
            @classmethod
            def now(cls):
                return cls.fromisoformat(date)

        monkeypatch.setattr(chat_template_utils, "datetime", Clock)
        argv = build_vllm_command("org/model", "gpt-oss", port=8000, host="127.0.0.1")
        template = argv[argv.index("--chat-template") + 1]
        text = tokenizer.apply_chat_template(
            messages,
            chat_template=template,
            add_generation_prompt=True,
            tokenize=False,
        )
        assert "Current date: 2026-12-03" in text
        tokens.append(tokenizer.encode(text, add_special_tokens=False))
    assert tokens[0] == tokens[1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
