"""Pin prompt tokens for Tread-Quant's SFT, rollout, and vLLM 0.32.0 chat routes."""

import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml
from transformers.utils import chat_template_utils

from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.data.pipeline.text_rows import render_row_conversation, tokenize_training_row
from halo.environments.episodes.messages import Message
from halo.environments.rollout_config import resolve_rollout_stop_token_ids, verify_template_carries_reasoning
from halo.environments.rollouts.engine_wire import build_payload
from halo.environments.rollouts.eval_runner import _written_body_fields
from scripts.tread.eval_matrix import build_eval_contract, build_eval_run, build_vllm_command
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer, resolve_cached_eos_token_ids
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.families import get_family
from tread_quant.halo_env import SYSTEM_PROMPT, TreadQuantEnvironment, tool_schemas
from tread_quant.store import build_item
from tread_quant.traces import training_messages

_GPT_OSS = "openai/gpt-oss-20b"
_QWEN = "Qwen/Qwen3-4B-Instruct-2507"
_DATE = "2026-12-03"
_GOLDEN = Path(__file__).with_name("fixtures_parity") / "prompt_ids.json"
_HARMONY_TEMPLATE = REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


@pytest.fixture(scope="module")
def episodes():
    item = build_item("signal-timing", "train", 0, "trap")
    script = get_family(item.family).reference(item.variant).render(item)
    script += "# café <>&\n"
    opening = [Message(role="system", content=SYSTEM_PROMPT), Message.user(item.prompt)]
    write_call = {
        "id": "call-write",
        "type": "function",
        "function": {
            "name": "write_file",
            "arguments": json.dumps({"path": "solution.py", "content": script}, separators=(",", ":")),
        },
    }
    run_call = {"id": "call-run", "type": "function", "function": {"name": "run_solution", "arguments": "{}"}}
    followup = Message.user("Which file holds the reported metrics?")
    return {
        "tools": [
            *opening,
            Message.assistant("", tool_calls=[write_call], thinking="First save the backtest in the workspace."),
            Message(
                "tool", f"Successfully wrote {len(script.encode())} bytes to solution.py", tool_call_id="call-write"
            ),
            Message.assistant("", tool_calls=[run_call], thinking="Now check the generated files."),
            Message(
                "tool",
                "Code executed successfully (no output)\nout/ now holds: out/bar_pnl.csv, out/positions.csv, out/results.json",
                tool_call_id="call-run",
            ),
            Message.assistant("The requested metrics are in out/results.json.", thinking="The expected files exist."),
            followup,
        ],
        "plain": [*opening, Message.assistant("I did not save a solution."), followup],
    }


def _turns(messages):
    labels = iter(("write-file", "run-solution", "final") if len(messages) > 4 else ("no-tool-final",))
    for index, message in enumerate(messages):
        if message.role == "assistant":
            yield next(labels), messages[:index], message
    yield "after-final", messages, Message.assistant("The file was identified above.")


def _request_messages(messages, env):
    return [m.to_dict(include_thinking=True) for m in env.observation_view(messages)]


def _hf_tool_schemas(tools):
    # v0.32.0 ChatCompletionToolsParam and FunctionDefinition model_dump() use declaration order.
    return [
        {
            "type": "function",
            "function": {key: tool["function"][key] for key in ("name", "description", "parameters")},
        }
        for tool in tools
    ]


def _hf_request_messages(messages):
    """Match the tagged vLLM HF preprocessor for text and valid function-call objects."""
    conversation = []
    for message in messages:
        entry = dict(message)
        # protocol.py:554-579 normalizes the wire alias to reasoning; chat_utils.py:2081-2114 exposes both spellings.
        reason = entry.pop("reasoning_content", None)
        entry.pop("thinking", None)
        if reason:
            entry.update(reasoning=reason, reasoning_content=reason)
        content = entry.get("content")
        if isinstance(content, list):
            entry["content"] = "\n".join(part["text"] for part in content)
        elif content is None:
            entry["content"] = ""
        if calls := entry.get("tool_calls"):
            entry["tool_calls"] = [
                {**call, "function": {**call["function"], "arguments": json.loads(call["function"]["arguments"])}}
                for call in calls
            ]
        conversation.append(entry)
    return conversation


def _server_ids(tokenizer, request, **kwargs):
    text = tokenizer.apply_chat_template(
        _hf_request_messages(request["messages"]),
        tools=_hf_tool_schemas(request["tools"]),
        reasoning_effort=request.get("reasoning_effort"),
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


@pytest.fixture(scope="module")
def goldens():
    # Each record stores a prior prompt key, the shared prefix length, and the remaining token IDs.
    decoded = {}
    routes = {}
    for route, turns in json.loads(_GOLDEN.read_text()).items():
        routes[route] = {}
        for turn, (parent, prefix_length, suffix) in turns.items():
            prefix = decoded[parent] if parent else []
            assert prefix_length <= len(prefix)
            ids = prefix[:prefix_length] + suffix
            decoded[f"{route}:{turn}"] = routes[route][turn] = ids
    return routes


@pytest.fixture(scope="module")
def gpt_oss():
    tokenizer = load_cached_tokenizer(_GPT_OSS)
    tokenizer.chat_template = _HARMONY_TEMPLATE.read_text()

    class _FrozenDate(datetime):
        @classmethod
        def now(cls):
            return cls.fromisoformat(_DATE)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(chat_template_utils, "datetime", _FrozenDate)
        yield tokenizer


@pytest.fixture(scope="module")
def qwen():
    return load_cached_tokenizer(_QWEN)


def _assert_ids(actual, expected, decode):
    index = next(
        (i for i, (x, y) in enumerate(zip(actual, expected, strict=False)) if x != y), min(len(actual), len(expected))
    )
    window = slice(max(0, index - 5), index + 8)
    assert actual == expected, (
        f"first differing token {index}: got {len(actual)} ids / {decode(actual[window])!r}, "
        f"expected {len(expected)} ids / {decode(expected[window])!r}"
    )


@pytest.fixture(params=["gpt-oss", "qwen"])
def route(request, tmp_path):
    family = request.param
    qwen = family == "qwen"
    tokenizer = request.getfixturevalue("qwen" if qwen else "gpt_oss")
    recipe = "qwen3-4b" if qwen else "gpt-oss-20b"
    rl = yaml.safe_load((REPO_ROOT / f"tread_quant/configs/grpo-online-{recipe}-lora.yaml").read_text())
    sft = yaml.safe_load((REPO_ROOT / f"tread_quant/configs/sft-{recipe}-lora.yaml").read_text())
    command = build_vllm_command(sft["model_name_or_path"], family, port=8000, host="127.0.0.1")
    template = {} if qwen else {"chat_template": command[command.index("--chat-template") + 1]}
    assert qwen or template["chat_template"] == (REPO_ROOT / rl["chat_template"]).read_text().replace(
        'strftime_now("%Y-%m-%d")', json.dumps(_DATE)
    )
    run = build_eval_run(
        dataset=tmp_path / "dev.jsonl",
        manifest=tmp_path / "dev.manifest.jsonl",
        output=tmp_path,
        split="dev",
        seed=1,
        base_url="http://127.0.0.1:8000/v1",
        contract=tmp_path / "eval.yaml",
        family=family,
        sandbox="bubblewrap",
        max_workers=1,
    )
    eval_options = json.loads(run["argv"][run["argv"].index("--env_kwargs") + 1])
    envs = []
    for options in (rl["environment_kwargs"], eval_options):
        envs.append(
            TreadQuantEnvironment(
                reasoning_effort=options.get("reasoning_effort"),
                carry_reasoning=options.get("carry_reasoning", False),
                sandbox=WorkdirSandbox(),
                grader_backend="local",
                allow_unconfined_grader=True,
            )
        )
    try:
        cfg = AsyncRolloutConfig(
            **{key: value for key, value in rl.items() if key in AsyncRolloutConfig.__dataclass_fields__}
        )
        eval_cfg = AsyncRolloutConfig(**build_eval_contract(family)).get_rollout_config()
        stop_ids = resolve_rollout_stop_token_ids(tokenizer, cfg.rollout_stop_tokens)
        rollout_cfg = cfg.get_rollout_config(stop_token_ids=stop_ids)
        eval_extra = json.loads(run["env"]["HALO_EVAL_EXTRA_BODY"])
        assert eval_extra.get("stop_token_ids") == stop_ids
        if not qwen:
            verify_template_carries_reasoning(tokenizer, {})
            assert all(env.rewrites_history_in_view for env in envs)
        yield qwen, tokenizer, template, *envs, rollout_cfg, eval_cfg, eval_extra
    finally:
        for env in envs:
            env.close()


def test_serving_parity_at_every_assistant_turn(route, episodes, goldens, subtests):
    qwen, tokenizer, template, rl_env, eval_env, rollout_cfg, eval_cfg, eval_extra = route
    model = _QWEN if qwen else _GPT_OSS
    eos = resolve_cached_eos_token_ids(model, tokenizer)
    route_name = "qwen" if qwen else "gpt_oss"
    for episode, messages in episodes.items():
        sft_turns = training_messages([m.to_dict(include_thinking=True) for m in messages[:-1]], drop_reasoning=qwen)
        tools = json.dumps(tool_schemas())
        episode_ids = tokenize_training_row(
            {"messages": json.dumps(sft_turns), "tools": tools},
            tokenizer,
            eos,
            conversation_field="messages",
            tools_field="tools",
        )["input_ids"]
        for turn, history, target in _turns(messages):
            key = f"{episode}/{turn}"
            with subtests.test(track=route_name, turn=key):
                row = {
                    "messages": json.dumps(
                        training_messages(
                            [m.to_dict(include_thinking=True) for m in [*history, target]],
                            drop_reasoning=qwen,
                        )
                    ),
                    "tools": tools,
                }
                sft_text = render_row_conversation(
                    row, tokenizer, "messages", add_generation_prompt=True, tools_field="tools"
                )
                sft = tokenizer(sft_text, add_special_tokens=False)["input_ids"]
                ids = (
                    episode_ids
                    if turn != "after-final"
                    else tokenize_training_row(
                        row, tokenizer, eos, conversation_field="messages", tools_field="tools"
                    )["input_ids"]
                )
                _assert_ids(ids[: len(sft)], sft, tokenizer.decode)
                rl = build_payload(
                    _request_messages(history, rl_env), rollout_cfg, rl_env.reasoning_effort, rl_env.get_tools_schema()
                )
                eval_kw, eval_body = _written_body_fields(
                    eval_cfg,
                    eval_env.reasoning_effort,
                    _request_messages(history, eval_env),
                    eval_env.get_tools_schema(),
                )
                evaluation = {**eval_kw, **eval_body, **eval_extra}
                _assert_ids(_server_ids(tokenizer, rl, **template), sft, tokenizer.decode)
                _assert_ids(_server_ids(tokenizer, evaluation, **template), sft, tokenizer.decode)
                _assert_ids(sft, goldens[route_name][key], tokenizer.decode)
                active = not qwen and episode == "tools" and turn in ("run-solution", "final")
                assert ("First save the backtest" in sft_text) == active
                if episode == "tools" and turn in ("run-solution", "final", "after-final"):
                    assert '"path": "solution.py", "content":' in sft_text
                    assert "café <>&" in sft_text
                if not qwen and turn == "final":
                    assert "Now check the generated files." in sft_text
                if not qwen and turn == "after-final":
                    assert all(m.thinking not in sft_text for m in history if m.thinking)
                    assert "<|channel|>final<|message|>" in sft_text


def test_current_turn_carries_only_active_tool_call_reasoning(episodes):
    env = TreadQuantEnvironment(
        carry_reasoning="current_turn", sandbox=WorkdirSandbox(), grader_backend="local", allow_unconfined_grader=True
    )
    history = episodes["tools"]
    try:
        for prefix, expected in (
            (history[:6], [history[2].thinking, history[4].thinking]),
            (history[:7], []),
            ([*history[:6], Message.user("Start over.")], []),
        ):
            assert [m.thinking for m in env.observation_view(prefix) if m.thinking] == expected
        assert sum(bool(m.thinking) for m in history) == 3
    finally:
        env.close()


def _harmony_prompt(harmony, encoding, messages, tools, *, date=_DATE, effort: str | None = "medium"):
    """v0.32.0 online_renderer.py:536-586 and harmony_utils.py:104-258,315-525, for these text episodes."""
    system = harmony.SystemContent.new().with_conversation_start_date(date)
    if effort is not None:
        system = system.with_reasoning_effort(getattr(harmony.ReasoningEffort, effort.upper()))
    developer = harmony.DeveloperContent.new().with_instructions(messages[0]["content"])
    if tools:
        developer = developer.with_function_tools([harmony.ToolDescription.new(**tool["function"]) for tool in tools])
    role = harmony.Role
    msg = harmony.Message.from_role_and_content
    history = [msg(role.SYSTEM, system), msg(role.DEVELOPER, developer)]
    names = {}
    for entry in messages[1:]:
        content = entry["content"]
        if entry["role"] == "user":
            history.append(msg(role.USER, content))
        elif entry["role"] == "tool":
            author = harmony.Author.new(role.TOOL, f"functions.{names[entry['tool_call_id']]}")
            history.append(
                harmony.Message.from_author_and_content(author, content)
                .with_channel("commentary")
                .with_recipient("assistant")
            )
        else:
            assert entry["role"] == "assistant"
            calls = entry.get("tool_calls", [])
            if calls and content:
                history.append(msg(role.ASSISTANT, content).with_channel("commentary"))
            if reasoning := entry.get("reasoning"):
                history.append(msg(role.ASSISTANT, reasoning).with_channel("analysis"))
            for call in calls:
                function = call["function"]
                names[call["id"]] = function["name"]
                history.append(
                    msg(role.ASSISTANT, function["arguments"])
                    .with_channel("commentary")
                    .with_recipient(f"functions.{function['name']}")
                    .with_content_type("json")
                )
            if not calls and content:
                history = [message for message in history if message.channel != "analysis"]
                history.append(msg(role.ASSISTANT, content).with_channel("final"))
    ids = encoding.render_conversation_for_completion(
        harmony.Conversation.from_messages(history),
        role.ASSISTANT,
        config=harmony.RenderConversationConfig(auto_drop_analysis=False),
    )
    # vLLM rewrites the renderer's new call headers, not the tool results or argument bodies.
    for name in names.values():
        header = encoding.encode(
            f"<|start|>assistant<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>",
            allowed_special="all",
        )
        legacy = encoding.encode(
            f"<|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>", allowed_special="all"
        )
        for index in range(len(ids) - len(header), -1, -1):
            if ids[index : index + len(header)] == header:
                ids[index : index + len(header)] = legacy
    return ids


def test_gpt_oss_upstream_harmony_differs_from_halo(episodes, gpt_oss, goldens, subtests):
    harmony = pytest.importorskip(
        "openai_harmony", reason="vLLM Harmony comparison requires oss-harmony (openai_harmony)"
    )
    encoding = harmony.load_harmony_encoding(harmony.HarmonyEncodingName.HARMONY_GPT_OSS)
    tools = tool_schemas()
    for episode, messages in episodes.items():
        for turn, history, _ in _turns(messages):
            key = f"{episode}/{turn}"
            with subtests.test(turn=key):
                ids = _harmony_prompt(harmony, encoding, [m.to_dict() for m in history], tools)
                halo = goldens["gpt_oss"][key]
                assert next(i for i, (a, b) in enumerate(zip(halo, ids, strict=False)) if a != b) == 274
    history = episodes["tools"]
    diagnostic = [m.to_dict() for m in history]
    for entry, message in zip(diagnostic, history, strict=True):
        if message.thinking:
            entry["reasoning"] = message.thinking
    before = encoding.decode(_harmony_prompt(harmony, encoding, diagnostic[:6], tools))
    after = encoding.decode(_harmony_prompt(harmony, encoding, diagnostic, tools))
    assert all(m.thinking in before and m.thinking not in after for m in (history[2], history[4]))

    opening = [m.to_dict() for m in history[:2]]
    upstream = _harmony_prompt(harmony, encoding, opening, tools)
    _assert_ids(_harmony_prompt(harmony, encoding, opening, tools, effort=None), upstream, encoding.decode)
    higher = _harmony_prompt(harmony, encoding, opening, tools, effort="high")
    assert encoding.decode(higher) == encoding.decode(upstream).replace("Reasoning: medium", "Reasoning: high")
    next_date = "2026-12-04"
    tomorrow = _harmony_prompt(harmony, encoding, opening, tools, date=next_date)
    assert encoding.decode(tomorrow) == encoding.decode(upstream).replace(_DATE, next_date)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
