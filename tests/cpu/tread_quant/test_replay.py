"""Local licensed-source adapters, deterministic replay and mocked native student generation."""

import json
from pathlib import Path

import httpx
import pytest
from openai import OpenAI

from tests.cpu.tread_quant.test_teacher import tokenizer_dir as tokenizer_dir
from tests.cpu.tread_quant.test_traces import qwen_tokenizer_dir as qwen_tokenizer_dir
from tread_quant.replay import SOURCES_PATH, build_replay, main, validate_source
from tread_quant.store import read_jsonl, write_jsonl
from tread_quant.teacher import OpenAITransport
from tread_quant.traces import ANALYSIS_CONTENT, MAX_SFT_TOKENS, TRACKS, render_check

FIXTURES = Path(__file__).with_name("fixtures_replay")


@pytest.fixture
def sources():
    general, tools = json.loads(SOURCES_PATH.read_text())["sources"]
    return [(general, FIXTURES / "oasst.jsonl"), (tools, FIXTURES / "hermes.json")]


def test_dataset_keeps_native_tool_results_and_deduplicates(tmp_path, sources, qwen_tokenizer_dir):
    opts = {"track": "ft-hf", "tokenizer": qwen_tokenizer_dir, "rows_per_source": 2, "seed": 17}
    rows, report = build_replay(sources, **opts)
    assert build_replay(sources, **opts) == (rows, report)
    assert len(rows) == 3
    assert [(r["kept"], r["drops"]) for r in report.values()] == [(2, {}), (1, {"duplicate prompt": 1})]
    tool = rows[-1]
    assert json.loads(tool["tools"])[0]["function"]["name"] == "lookup_weather"
    user, action, result, final = tool["messages"]
    assert user["role"] == "user" and result["role"] == "tool"
    assert result["tool_call_id"] == action["tool_calls"][0]["id"]
    assert final["content"] == "Bring an umbrella early; skies should clear by evening."
    assert tool["attribution"]["license"] == "apache-2.0" and tool["source"].endswith(sources[1][0]["revision"])
    out = tmp_path / "cli.jsonl"
    args = ["--track", "ft-hf", "--tokenizer", str(qwen_tokenizer_dir), "--rows-per-source", "1", "--out", str(out)]
    for source, path in sources:
        args.extend(["--local", source["hub_id"], str(path)])
    assert main(args) == 0
    assert len(list(read_jsonl(out))) == 2


def test_gpt_oss_regenerates_every_assistant_turn_with_reasoning(sources, tokenizer_dir):
    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        assert body["model"] == TRACKS["ft-gpt-oss"].model
        assert body["seed"] == 42 and body["reasoning_effort"] == "medium"
        last = body["messages"][-1]
        msg = {"role": "assistant", "content": None, "reasoning_content": "Find the needed data."}
        if body.get("tools") and last["role"] == "user":
            msg["tool_calls"] = [
                {
                    "type": "function",
                    "id": "generated_call",
                    "function": {
                        "name": "lookup_weather",
                        "arguments": '{"city": "Fairview"}',
                    },
                }
            ]
            finish = "tool_calls"
        else:
            if last["role"] == "tool":
                assert last["tool_call_id"] == "generated_call"
                previous = body["messages"][-2]
                assert previous["reasoning"] == "Find the needed data."
                assert previous["content"] == "" and ANALYSIS_CONTENT not in previous
            msg["content"] = "The base student's new answer."
            finish = "stop"
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", http_client=http, max_retries=0) as client,
    ):
        rows, report = build_replay(
            sources, track="ft-gpt-oss", tokenizer=tokenizer_dir, rows_per_source=1, transport=OpenAITransport(client)
        )
    assert len(bodies) == 3
    assert [r["kept"] for r in report.values()] == [1, 1]
    assert ANALYSIS_CONTENT not in rows[-1]["messages"][1]
    assert rows[-1]["messages"][1]["content"] == ""
    assert rows[-1]["messages"][1]["thinking"] == "Find the needed data."
    assert all(r["messages"][-1]["content"] == "The base student's new answer." for r in rows)
    assert all(r["messages"][-1]["thinking"] == "Find the needed data." for r in rows)
    spec = TRACKS["ft-gpt-oss"]
    assert render_check(rows, str(tokenizer_dir), spec.chat_template, spec.marker, spec.packing)["problems"] == {}


@pytest.mark.parametrize(
    ("change", "problem"), [({"license": "cc-by-nc-4.0"}, "license"), ({"gated": "auto"}, "Gated")]
)
def test_replay_refuses_disallowed_licenses_and_gated_sources(sources, change, problem):
    with pytest.raises(ValueError, match=problem):
        validate_source(sources[0][0] | change)


def test_replay_drops_rows_over_the_track_token_limit(tmp_path, sources, qwen_tokenizer_dir):
    source, original = sources[0]
    records = list(read_jsonl(original))[:2]
    records[0]["text"] = "a" * MAX_SFT_TOKENS
    path = tmp_path / "long.jsonl"
    write_jsonl(path, records)
    rows, report = build_replay([(source, path)], track="ft-hf", tokenizer=qwen_tokenizer_dir, rows_per_source=1)
    assert rows == []
    (result,) = report.values()
    assert result["drops"] == {"row too long": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
