"""The teacher's paid path is guarded and its replay passes through Halo's real episode and SFT paths."""

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from threading import Barrier, Lock

import httpx
import pytest
from datasets import load_from_disk
from openai import OpenAI
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from tests.common.repo import REPO_ROOT
from tests.cpu.tread_quant import test_traces
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.families import get_family
from tread_quant.generate import generate
from tread_quant.halo_env import SYSTEM_PROMPT, TreadQuantEnvironment, tool_schemas
from tread_quant.openai_compat import RequestLimit, SpendMeter
from tread_quant.selfcheck import canonical_message
from tread_quant.store import read_jsonl, write_jsonl
from tread_quant.teacher import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    TEACHER_MAX_EPISODE_TOKENS,
    TEACHER_MAX_TURN_TOKENS,
    OpenAITransport,
    ReplayTransport,
    TeacherAbort,
    TeacherOptions,
    bare_string_parameter,
    collect,
    select_items,
)
from tread_quant.traces import ANALYSIS_CONTENT, TRACKS, TraceRenderer, build, bundle, render_check

qwen_tokenizer_dir = test_traces.qwen_tokenizer_dir  # shared pytest fixture


@pytest.fixture(scope="module")
def tokenizer_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("teacher-tokenizer")
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: index for index, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|return|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|start|>", "<|end|>", "<|call|>", "<|channel|>", "<|message|>"],
    )
    tokenizer.chat_template = (REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    tokenizer.save_pretrained(path)
    (path / "config.json").write_text('{"model_type":"gpt_oss"}')
    (path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|call|>")]})
    )
    return path


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("teacher-data")
    generate(out, "train", 1, ["signal-timing"])
    return out / "train.manifest.jsonl"


def _reply(
    *, content=None, calls=None, reasoning: str | None = "Work from the supplied inputs.", key="reasoning_content"
):
    return {
        "id": "fixture",
        "object": "chat.completion",
        "created": 0,
        "model": DEFAULT_MODEL,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if calls else "stop",
                "message": {"role": "assistant", "content": content, "tool_calls": calls, key: reasoning},
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
    }


def _call(call_id, name, **args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _env(dataset, sandbox=None):
    return TreadQuantEnvironment(
        manifest=str(dataset),
        grader_backend="local",
        allow_unconfined_grader=True,
        sandbox=sandbox or WorkdirSandbox(),
    )


def _replay(tmp_path, records):
    path = tmp_path / "replay.jsonl"
    write_jsonl(path, records)
    return ReplayTransport(path)


def test_replay_accepts_only_oracle_pass_and_renders_harmony(dataset, tokenizer_dir, qwen_tokenizer_dir, tmp_path):
    items = select_items(dataset, max_items=2)
    family = get_family(items[0].family)
    good = family.reference(items[0].variant).render(items[0])
    bad = family.mutants_for(items[1].variant)[0].render(items[1])
    tool_reasoning = "  First inspect how this series aligns signals and returns.\n"
    transport = _replay(
        tmp_path,
        [
            _reply(calls=[_call("write", "write_file", path="solution.py", content=good)], reasoning=tool_reasoning),
            _reply(calls=[_call("run", "run_solution")]),
            _reply(content=canonical_message(items[0]), reasoning="Confirm the lagged calculation.", key="reasoning"),
            _reply(calls=[_call("bad", "write_file", path="solution.py", content=bad)]),
            _reply(content=canonical_message(items[1])),
        ],
    )
    out = tmp_path / "out"
    funnel = collect(transport, _env(dataset), items, out, TeacherOptions(tokenizer=tokenizer_dir))
    assert (
        funnel
        == json.loads((out / "teacher_funnel.json").read_text())
        == {
            "schema": "tread-teacher-funnel/1",
            "model": DEFAULT_MODEL,
            "base_url_host": "api.tokenfactory.nebius.com",
            "attempted": 2,
            "api_errors": 0,
            "missing_reasoning": 0,
            "graded": 2,
            "passed": 1,
            "accepted": 1,
            "input_tokens": 500,
            "output_tokens": 125,
            "est_usd": 0.0,
            "by_family": {"signal-timing": {"attempted": 2, "passed": 1, "accepted": 1}},
        }
    )
    logs = list(read_jsonl(out / "teacher_episodes.jsonl"))
    assert [row["status"] for row in logs] == ["accepted", "oracle_failed"]
    assert logs[0]["raw_reasoning"][0] == {"reasoning_content": tool_reasoning}
    assert logs[0]["raw_reasoning"][2] == {"reasoning": "Confirm the lagged calculation."}
    rows, report = build(
        [out / "teacher_traces.jsonl"], [dataset], per_item=1, grader_backend="local", allow_unconfined_grader=True
    )
    assert report["drops"] == {} and report["rows_kept"] == 1
    (row,) = rows
    assert row["messages"][:2] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": items[0].prompt},
    ]
    assert row["tools"] == json.dumps(tool_schemas())
    assert row["messages"][2]["content"] == ""
    assert row["messages"][2]["thinking"] == tool_reasoning.strip()
    assert ANALYSIS_CONTENT not in row["messages"][2]
    assert row["messages"][-1]["thinking"] == "Confirm the lagged calculation."
    assert (
        render_check(
            rows,
            str(tokenizer_dir),
            str(REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"),
            "<|start|>assistant",
            packing=False,
        )["problems"]
        == {}
    )

    row_path = tmp_path / "rows.jsonl"
    write_jsonl(row_path, rows)
    spec = TRACKS["ft-gpt-oss"]
    renderer = TraceRenderer(str(tokenizer_dir), spec.chat_template, spec.marker, spec.packing)
    before, before_labels = renderer.render({"messages": row["messages"], "tools": row["tools"]})
    for track, tokenizer, drop in (("ft-gpt-oss", tokenizer_dir, False), ("ft-hf", qwen_tokenizer_dir, True)):
        target = tmp_path / track
        bundle([row_path], target, 0, drop, tokenizer=tokenizer, min_replay_share=0)
        (bundled,) = list(load_from_disk(target)["train"])
        bundled["messages"] = json.loads(bundled["messages"])
        if drop:
            assert all(not m["content"] for m in bundled["messages"] if m.get("tool_calls"))
            assert not any(tool_reasoning in m["content"] for m in bundled["messages"] if m["role"] == "assistant")
            assert not any("thinking" in m or "reasoning_content" in m for m in bundled["messages"])
            assert bundled["messages"][-1]["content"] == row["messages"][-1]["content"]
            qwen = TRACKS[track]
            assert render_check([bundled], str(tokenizer), qwen.chat_template, qwen.marker)["problems"] == {}
        else:
            after, after_labels = renderer.render(bundled)
            assert after == before and after_labels.tolist() == before_labels.tolist()
            assert renderer.tokenizer.decode(after).encode() == renderer.tokenizer.decode(before).encode()


def test_probe_missing_reasoning_aborts_before_next_call(dataset, tokenizer_dir, tmp_path):
    transport = _replay(
        tmp_path,
        [_reply(content="Wrong."), _reply(content="Wrong again.", reasoning=" \n "), _reply(content="Do not reach.")],
    )
    out = tmp_path / "out"
    with pytest.raises(TeacherAbort, match="reasoning.*response 2"):
        collect(
            transport,
            _env(dataset),
            select_items(dataset),
            out,
            TeacherOptions(tokenizer=tokenizer_dir, concurrency=4),
        )
    stats = json.loads((out / "teacher_funnel.json").read_text())
    assert (stats["attempted"], stats["graded"], stats["input_tokens"], stats["missing_reasoning"]) == (2, 1, 200, 1)


def test_budget_refuses_to_dispatch_even_first_request(dataset, tokenizer_dir, tmp_path):
    transport = _replay(tmp_path, [_reply(calls=[_call("files", "list_files")]), _reply(content="Do not reach.")])
    out = tmp_path / "out"
    with pytest.raises(TeacherAbort, match="budget"):
        collect(
            transport,
            _env(dataset),
            select_items(dataset),
            out,
            TeacherOptions(
                tokenizer=tokenizer_dir,
                max_usd=Decimal("0.0001"),
                price_in_per_m=Decimal(1),
                price_out_per_m=Decimal(1),
            ),
        )
    stats = json.loads((out / "teacher_funnel.json").read_text())
    assert (stats["input_tokens"], stats["output_tokens"], stats["est_usd"], stats["accepted"]) == (
        0,
        0,
        0.0,
        0,
    )


@pytest.mark.parametrize("family", ["corporate-actions", "timestamp-alignment", "purged-cross-validation"])
def test_protected_family_refused(dataset, family):
    with pytest.raises(ValueError, match="held out"):
        select_items(dataset, families=[family])


def test_dev_refused_before_rebuilding_items(dataset, tmp_path):
    with pytest.raises(ValueError, match="train split"):
        select_items(dataset, split="dev")
    generate(tmp_path, "dev", 1, ["signal-timing"])
    with pytest.raises(ValueError, match="train split"):
        select_items(tmp_path / "dev.manifest.jsonl")


def test_paid_transport_counts_retries_and_does_not_expose_error_body(
    dataset, tokenizer_dir, tmp_path, caplog, monkeypatch
):
    secret = "fixture-key-should-not-appear"
    monkeypatch.setenv("FIXTURE_TEACHER_KEY", secret)
    monkeypatch.setattr("tread_quant.teacher.sleep", lambda _: None)
    expected = iter([429, 503, 401])

    def respond(request):
        assert request.headers["Authorization"] == f"Bearer {secret}"
        body = json.loads(request.content)
        assert body["model"] == DEFAULT_MODEL and body["reasoning_effort"] == "medium"
        assert body["messages"][0]["content"] == SYSTEM_PROMPT and body["tools"] == tool_schemas()
        assert body["n"] == 1 and body["stream"] is False
        assert secret not in request.content.decode()
        return httpx.Response(next(expected), json={"error": {"message": secret}})

    http = httpx.Client(transport=httpx.MockTransport(respond))
    sandbox = WorkdirSandbox()
    monkeypatch.setattr(sandbox, "isolated", True)
    out = tmp_path / "out"
    options = TeacherOptions(
        tokenizer=tokenizer_dir,
        max_usd=Decimal(1),
        price_in_per_m=Decimal(1),
        price_out_per_m=Decimal(1),
        api_key_env="FIXTURE_TEACHER_KEY",
    )
    env = _env(dataset, sandbox)
    monkeypatch.setattr(env.grader, "confined", True)
    with OpenAI(base_url=DEFAULT_BASE_URL, api_key=secret, max_retries=0, http_client=http) as sdk:
        with pytest.raises(TeacherAbort, match="401") as failure:
            collect(OpenAITransport(sdk), env, select_items(dataset), out, options)
    stats = json.loads((out / "teacher_funnel.json").read_text())
    assert (stats["attempted"], stats["api_errors"], stats["input_tokens"]) == (1, 3, 0)
    assert stats["unconfirmed_usd_reserved"] == float(Decimal(3 * (131_072 + TEACHER_MAX_TURN_TOKENS)) / 1_000_000)
    (attempt,) = read_jsonl(out / "teacher_episodes.jsonl")
    assert attempt["api_retries"] == 2
    assert not sandbox.opened
    assert secret not in str(failure.value) + caplog.text
    assert all(secret not in path.read_text() for path in out.iterdir())


def test_later_missing_reasoning_on_a_tool_turn_never_becomes_training_data(dataset, tokenizer_dir, tmp_path):
    item = select_items(dataset, max_items=1)[0]
    script = get_family(item.family).reference(item.variant).render(item)
    write = _reply(calls=[_call("write", "write_file", path="solution.py", content=script)])
    answer = _reply(content=canonical_message(item), reasoning=None)
    options = TeacherOptions(tokenizer=tokenizer_dir, probe_responses=1)
    for case in ("a", "b"):
        (tmp_path / case).mkdir()
    # A tool-call turn without analysis means the provider dropped reasoning: the win is not training data.
    bare_tool = _reply(calls=[_call("check", "run_solution")], reasoning=None)
    stats = collect(
        _replay(tmp_path / "a", [write, bare_tool, answer]), _env(dataset), [item], tmp_path / "out-a", options
    )
    assert (stats["graded"], stats["passed"], stats["accepted"]) == (1, 1, 0)
    # A final answer may carry no analysis.
    stats = collect(_replay(tmp_path / "b", [write, answer]), _env(dataset), [item], tmp_path / "out-b", options)
    assert (stats["graded"], stats["passed"], stats["accepted"], stats["missing_reasoning"]) == (1, 1, 1, 1)


def test_an_empty_turn_and_its_nudge_are_dropped_from_a_recovered_win(dataset, tokenizer_dir, tmp_path):
    item = select_items(dataset, max_items=1)[0]
    script = get_family(item.family).reference(item.variant).render(item)
    replies = [
        _reply(calls=[_call("write", "write_file", path="solution.py", content=script)]),
        _reply(content=None, reasoning="Thinking without acting."),
        _reply(content=canonical_message(item)),
    ]
    out = tmp_path / "out"
    stats = collect(_replay(tmp_path, replies), _env(dataset), [item], out, TeacherOptions(tokenizer=tokenizer_dir))
    assert stats["accepted"] == 1
    _, saved = read_jsonl(out / "teacher_traces.jsonl")
    assert saved["dropped_empty_turns"] == [4]
    texts = [m.get("content") or "" for m in saved["messages"]]
    assert not any(text.startswith("Your previous turn") for text in texts)
    assert sum(m["role"] == "assistant" for m in saved["messages"]) == 2


def test_cli_dry_run_without_key(dataset, tokenizer_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    out = tmp_path / "cli-out"
    replay = Path(__file__).parent / "fixtures_teacher/no_solution.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/tread/generate_teacher_traces.py",
            "--dry_run",
            "--replay",
            str(replay),
            "--trusted_local_replay",
            "--out_dir",
            str(out),
            "--manifest",
            str(dataset),
            "--tokenizer",
            str(tokenizer_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    (episode,) = read_jsonl(out / "teacher_episodes.jsonl")
    assert episode["status"] == "oracle_failed"
    assert list(read_jsonl(out / "teacher_traces.jsonl")) == [{"type": "meta", "model": DEFAULT_MODEL}]


def test_at_most_four_attempts_per_item(dataset, tokenizer_dir, tmp_path):
    transport = _replay(tmp_path, [_reply(content="No solution saved.")] * 4)
    out = tmp_path / "out"
    stats = collect(
        transport,
        _env(dataset),
        select_items(dataset, max_items=1),
        out,
        TeacherOptions(tokenizer=tokenizer_dir, attempts_per_item=4),
    )
    assert (stats["attempted"], stats["graded"], stats["accepted"]) == (4, 4, 0)
    assert [rec["attempt"] for rec in read_jsonl(out / "teacher_episodes.jsonl")] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="attempts_per_item"):
        TeacherOptions(tokenizer=tokenizer_dir, attempts_per_item=5).validate(live=False)


def test_turn_cap_matches_environment(dataset, tokenizer_dir, tmp_path):
    cap = TreadQuantEnvironment.DEFAULT_MAX_TURNS
    transport = _replay(tmp_path, [_reply(calls=[_call(f"ls{i}", "list_files")]) for i in range(cap)])
    out = tmp_path / "out"
    stats = collect(
        transport, _env(dataset), select_items(dataset, max_items=1), out, TeacherOptions(tokenizer=tokenizer_dir)
    )
    (episode,) = read_jsonl(out / "teacher_episodes.jsonl")
    assert (episode["status"], episode["turns"], stats["accepted"]) == ("incomplete", cap, 0)


@pytest.mark.parametrize("finish", ["answer", "tool"])
def test_teacher_caps_requests_and_keeps_a_complete_episode_at_the_storage_ceiling(
    dataset, tokenizer_dir, tmp_path, finish
):
    (item,) = select_items(dataset, max_items=1)
    script = get_family(item.family).reference(item.variant).render(item)
    last = (
        _reply(content=canonical_message(item)) if finish == "answer" else _reply(calls=[_call("more", "list_files")])
    )
    turn, episode_cap = TEACHER_MAX_TURN_TOKENS, TEACHER_MAX_EPISODE_TOKENS
    tail = episode_cap - 3 * turn  # the fourth turn's cap is the episode remainder, not a full turn
    replies = iter(
        [
            (_reply(calls=[_call("save", "write_file", path="solution.py", content=script)]), turn),
            (_reply(calls=[_call("ls", "list_files")]), turn),
            (_reply(calls=[_call("look", "list_files")]), turn),
            (_reply(calls=[_call("check", "run_solution")]), tail - 10),
            (last, 10),
        ]
    )
    caps = []

    class Fixture:
        live = False

        def complete(self, **request):
            caps.append(request["max_completion_tokens"])
            reply, completion = next(replies)
            return {**reply, "usage": {"prompt_tokens": 100, "completion_tokens": completion}}

    out = tmp_path / "out"
    result = collect(Fixture(), _env(dataset), [item], out, TeacherOptions(tokenizer=tokenizer_dir))
    assert caps == [turn] * 3 + [tail, 10]
    assert result["output_tokens"] == TEACHER_MAX_EPISODE_TOKENS == 9_216
    (episode,) = read_jsonl(out / "teacher_episodes.jsonl")
    assert episode["status"] == ("accepted" if finish == "answer" else "incomplete")
    _, *saved = read_jsonl(out / "teacher_traces.jsonl")
    assert len(saved) == (1 if finish == "answer" else 0)
    if saved:
        assert saved[0]["stats"]["completion_tokens"] == episode_cap


class _ConcurrentFixture:
    live = False

    def __init__(self, *, overlap, maximum=False):
        self.overlap = overlap
        self.maximum = maximum
        self.pending = 0
        self.peak = 0
        self.requests = 0
        self.lock = Lock()
        self.barrier = Barrier(2, timeout=10)

    def complete(self, **request):
        with self.lock:
            self.requests += 1
            ordinal = self.requests
            self.pending += 1
            self.peak = max(self.peak, self.pending)
        try:
            if ordinal <= 3:
                assert self.pending == 1
            elif self.overlap and ordinal <= 5:
                self.barrier.wait()
            response = _reply(content="No solution saved.")
            if self.maximum:
                response["usage"] = {"prompt_tokens": 100, "completion_tokens": request["max_completion_tokens"]}
            return response
        finally:
            with self.lock:
                self.pending -= 1


def test_concurrent_maximum_usage_is_reserved_before_dispatch(tokenizer_dir, tmp_path):
    data = tmp_path / "data"
    generate(data, "train", 4, ["signal-timing"])
    manifest = data / "train.manifest.jsonl"
    transport = _ConcurrentFixture(overlap=True, maximum=True)
    cap = Decimal(5 * (100 + TEACHER_MAX_TURN_TOKENS)) / 1_000_000
    options = TeacherOptions(
        tokenizer=tokenizer_dir,
        concurrency=4,
        prompt_token_bound=100,
        max_usd=cap,
        price_in_per_m=Decimal(1),
        price_out_per_m=Decimal(1),
    )
    out = tmp_path / "maxed"
    with pytest.raises(TeacherAbort, match="budget"):
        collect(transport, _env(manifest), select_items(manifest), out, options)
    funnel = json.loads((out / "teacher_funnel.json").read_text())
    assert transport.requests == 5 and transport.peak == 2
    assert funnel["est_usd"] == float(cap)
    episodes = list(read_jsonl(out / "teacher_episodes.jsonl"))
    assert len(episodes) == funnel["attempted"]
    assert sum(e["input_tokens"] for e in episodes) == funnel["input_tokens"] == 500
    assert sum(e["output_tokens"] for e in episodes) == funnel["output_tokens"] == 5 * TEACHER_MAX_TURN_TOKENS


def test_requests_withheld_after_a_budget_stop_report_the_budget():
    meter = SpendMeter(Decimal("0.001"), {}, "secret", "Teacher")
    limit = RequestLimit(1000, 1000, Decimal(1), Decimal(1))
    with pytest.raises(TeacherAbort, match="budget cannot cover"):
        meter._reserve(limit)
    with pytest.raises(TeacherAbort, match=r"already stopped \(Teacher budget cannot cover"):
        meter._reserve(limit)


def test_concurrent_fixture_has_same_funnel_as_serial_replay(tokenizer_dir, tmp_path):
    data = tmp_path / "data"
    generate(data, "train", 3, ["signal-timing"])
    manifest = data / "train.manifest.jsonl"
    items = select_items(manifest)
    per_item = {}
    ordered = []
    for item in items:
        family = get_family(item.family)
        script = family.reference(item.variant).render(item)
        replies = [
            _reply(calls=[_call("write", "write_file", path="solution.py", content=script)]),
            _reply(calls=[_call("list", "list_files")]),
            _reply(content=canonical_message(item)),
        ]
        per_item[item.prompt] = replies
        ordered.extend(replies)

    class PerItemFixture(_ConcurrentFixture):
        def complete(self, **request):
            super().complete(**request)
            messages = request["messages"]
            prompt = next(m["content"] for m in messages if m["role"] == "user")
            return per_item[prompt][sum(m["role"] == "assistant" for m in messages)]

    serial = collect(
        _replay(tmp_path, ordered), _env(manifest), items, tmp_path / "serial", TeacherOptions(tokenizer=tokenizer_dir)
    )
    transport = PerItemFixture(overlap=True)
    parallel = collect(
        transport, _env(manifest), items, tmp_path / "parallel", TeacherOptions(tokenizer=tokenizer_dir, concurrency=2)
    )
    assert serial == parallel
    assert parallel["accepted"] == parallel["attempted"] == len(items)
    assert transport.peak == 2 and transport.requests == len(ordered)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_a_passing_episode_with_a_bare_source_argument_is_kept_with_canonical_history(
    dataset, tokenizer_dir, tmp_path
):
    (item,) = select_items(dataset, max_items=1)
    script = get_family(item.family).reference(item.variant).render(item)
    bare = {"id": "probe", "type": "function", "function": {"name": "run_python", "arguments": "print(1 + 1)"}}
    replies = iter(
        [
            _reply(calls=[bare]),
            _reply(calls=[_call("save", "write_file", path="solution.py", content=script)]),
            _reply(calls=[_call("check", "run_solution")]),
            _reply(content=canonical_message(item)),
        ]
    )

    class Fixture:
        live = False

        def complete(self, **request):
            return {**next(replies), "usage": {"prompt_tokens": 100, "completion_tokens": 10}}

    out = tmp_path / "out"
    collect(Fixture(), _env(dataset), [item], out, TeacherOptions(tokenizer=tokenizer_dir))
    (episode,) = read_jsonl(out / "teacher_episodes.jsonl")
    assert episode["status"] == "accepted"
    _, saved = read_jsonl(out / "teacher_traces.jsonl")
    (call,) = next(m for m in saved["messages"] if m.get("tool_calls"))["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"code": "print(1 + 1)"}
    assert saved["argument_repairs"] == [{"message": 2, "tool": "run_python", "original": "print(1 + 1)"}]


def test_bare_string_parameter_matches_the_environment_rule_for_every_tool(dataset):
    env = _env(dataset)
    try:
        for schema in env.get_tools_schema():
            name = schema["function"]["name"]
            required = [p for p in env.registry.get(name).parameters if p.required]
            expected = required[0].name if len(required) == 1 and required[0].type == "string" else None
            assert bare_string_parameter(schema) == expected, name
        assert bare_string_parameter({"function": {"name": "run_python", "parameters": {}}}) is None
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
