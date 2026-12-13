"""Local licensed-source adapters, deterministic replay and mocked native student generation."""

import argparse
import json
from pathlib import Path

import httpx
import pytest
from openai import OpenAI
from transformers import AutoTokenizer

from tests.cpu.tread_quant.test_teacher import tokenizer_dir as _teacher_tokenizer_dir
from tests.cpu.tread_quant.test_traces import qwen_tokenizer_dir as _qwen_tokenizer_dir
from tread_quant import replay
from tread_quant.budgets import load_budget_preregistration
from tread_quant.replay import SOURCES_PATH, _MeteredTransport, build_replay, main, validate_source
from tread_quant.row_audit import audit_rows
from tread_quant.store import read_jsonl, write_jsonl
from tread_quant.teacher import OpenAITransport, TeacherAbort
from tread_quant.traces import ANALYSIS_CONTENT, MAX_SFT_TOKENS, TRACKS, render_check

FIXTURES = Path(__file__).with_name("fixtures_replay")
tokenizer_dir = _teacher_tokenizer_dir
qwen_tokenizer_dir = _qwen_tokenizer_dir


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


def test_dataset_drops_answers_that_refuse_because_of_offered_tools(tmp_path, sources, qwen_tokenizer_dir):
    lines = (FIXTURES / "oasst.jsonl").read_text().splitlines()
    lines[1] = lines[1].replace("Call it The Seed Ledger.", "None of the provided functions can be used for this.")
    path = tmp_path / "oasst.jsonl"
    path.write_text("\n".join(lines) + "\n")
    opts = {"track": "ft-hf", "tokenizer": qwen_tokenizer_dir, "rows_per_source": 2, "seed": 17}
    rows, report = build_replay([(sources[0][0], path), sources[1]], **opts)
    general = next(iter(report.values()))
    assert (general["kept"], general["drops"]) == (1, {"tool refusal": 1})
    assert all("provided functions" not in m["content"] for r in rows for m in r["messages"])


def test_abstention_offers_hermes_tools_without_a_call_and_is_audited(tmp_path, sources, qwen_tokenizer_dir):
    opts = {"track": "ft-hf", "tokenizer": qwen_tokenizer_dir, "rows_per_source": 2, "seed": 17}
    plain, _ = build_replay(sources, **opts)
    rows, report = build_replay(sources, **opts, abstention_fraction=0.5)
    assert build_replay(sources, **opts, abstention_fraction="0.5") == (rows, report)
    general, tool = sources[0][0], sources[1][0]
    assert [r["abstention"] for r in report.values()] == [1, 0]
    first, abstained, hermes = rows
    assert "stratum" not in first and first["tools"] is None
    # Only the schema and provenance change: same prompt ID, same human answer, no call.
    assert abstained["item_id"] == plain[1]["item_id"] and abstained["messages"] == plain[1]["messages"]
    assert not any(m["role"] == "tool" or m.get("tool_calls") for m in abstained["messages"])
    assert json.loads(abstained["tools"])[0]["function"]["name"] == "lookup_weather"
    tag = f"replay:{tool['hub_id']}@{tool['revision']}"
    assert abstained["stratum"] == "tool-abstention" and abstained["tools_from"]["source"] == tag
    assert abstained["attribution"] == plain[1]["attribution"] and abstained["source"].startswith(
        f"replay:{general['hub_id']}"
    )
    assert hermes == plain[2] and plain[1]["tools"] is None
    path = tmp_path / "abstention.jsonl"
    write_jsonl(path, rows)
    audit = audit_rows(path, [], seed=1, grader=None)
    assert audit["verdict"] == "pass" and audit["strata"] == {
        "licensed_replay": 2,
        "licensed_replay/tool-abstention": 1,
    }
    for tamper in (
        lambda r: r["messages"].append({"role": "assistant", "content": "", "tool_calls": [{"id": "x"}]}),
        lambda r: r.update(tools_from={"source": r["source"], "upstream_id": "x"}),
        lambda r: r.update(tools=None),
    ):
        bad = json.loads(json.dumps(abstained))
        tamper(bad)
        write_jsonl(path, [bad])
        assert audit_rows(path, [], seed=1, grader=None)["verdict"] == "block"


def test_abstention_fraction_must_be_a_share(sources, qwen_tokenizer_dir):
    opts = {"track": "ft-hf", "tokenizer": qwen_tokenizer_dir, "rows_per_source": 1}
    with pytest.raises(ValueError, match="within"):
        build_replay(sources, **opts, abstention_fraction=2)


def test_gpt_oss_abstention_keeps_only_turns_answered_without_a_tool_call(
    tmp_path, sources, tokenizer_dir, monkeypatch
):
    # The Hermes schemas come from the pinned cache when only the general source is selected.
    monkeypatch.setattr(replay, "snapshot_download", lambda *args, **kwargs: FIXTURES / "hermes.json")
    offered = []

    def respond(request):
        body = json.loads(request.content)
        offered.append(body["tools"])
        msg = {"role": "assistant", "content": None, "reasoning_content": "analysisNo tool is needed."}
        finish = "stop"
        if "garden" in body["messages"][0]["content"]:
            msg["tool_calls"] = [
                {"type": "function", "id": "c", "function": {"name": "lookup_weather", "arguments": "{}"}}
            ]
            finish = "tool_calls"
        else:
            msg["content"] = "A drinking tumbler."
        return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": msg}]})

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", http_client=http, max_retries=0) as client,
    ):
        rows, report = build_replay(
            [sources[0]],
            track="ft-gpt-oss",
            tokenizer=tokenizer_dir,
            rows_per_source=2,
            transport=OpenAITransport(client),
            abstention_fraction=1,
        )
    (report,) = report.values()
    assert (report["kept"], report["abstention"]) == (1, 1)
    assert report["drops"] == {"student called a tool the turn did not need": 1}
    assert len(offered) == 2 and all(tools[0]["function"]["name"] == "lookup_weather" for tools in offered)
    (row,) = rows
    assert row["stratum"] == "tool-abstention" and row["replay_mode"] == "generate"
    assert json.loads(row["tools"])[0]["function"]["name"] == "lookup_weather"
    assert row["messages"][-1]["content"] == "A drinking tumbler."
    assert not any(m["role"] == "tool" or m.get("tool_calls") for m in row["messages"])
    path = tmp_path / "abstention.jsonl"
    write_jsonl(path, rows)
    assert audit_rows(path, [], seed=1, grader=None)["strata"] == {"licensed_replay/tool-abstention": 1}


def test_gpt_oss_regenerates_every_assistant_turn_with_reasoning(sources, tokenizer_dir):
    bodies = []
    budget = load_budget_preregistration().families["gpt-oss"]

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        assert body["model"] == TRACKS["ft-gpt-oss"].model
        assert body["seed"] == 42 and body["reasoning_effort"] == "medium"
        last = body["messages"][-1]
        # The harmony-disabled server's reasoning parser keeps the analysis channel word in front of the text.
        msg = {"role": "assistant", "content": None, "reasoning_content": "analysisFind the needed data."}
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
    assert all(0 < body["max_completion_tokens"] <= budget.rollout_max_tokens for body in bodies)
    assert [r["kept"] for r in report.values()] == [1, 1]
    assert ANALYSIS_CONTENT not in rows[-1]["messages"][1]
    assert rows[-1]["messages"][1]["content"] == ""
    assert rows[-1]["messages"][1]["thinking"] == "Find the needed data."
    assert all(r["messages"][-1]["content"] == "The base student's new answer." for r in rows)
    assert all(r["messages"][-1]["thinking"] == "Find the needed data." for r in rows)
    spec = TRACKS["ft-gpt-oss"]
    assert render_check(rows, str(tokenizer_dir), spec.chat_template, spec.marker, spec.packing)["problems"] == {}


def test_replay_limits_the_request_to_remaining_context(tmp_path, sources, tokenizer_dir):
    window = min(load_budget_preregistration().raise_rule.serving_window, MAX_SFT_TOKENS)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    empty_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}], add_generation_prompt=True, tokenize=False
    )
    overhead = len(tokenizer(empty_prompt, add_special_tokens=False)["input_ids"])
    source, original = sources[0]
    records = list(read_jsonl(original))
    records[0]["text"] = "a" * (window - overhead - 128)
    records[2]["text"] = "a" * window
    path = tmp_path / "near-window.jsonl"
    write_jsonl(path, records)

    def respond(request):
        body = json.loads(request.content)
        assert body["messages"][0]["content"] == records[0]["text"]
        assert body["max_completion_tokens"] == 128
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "The Seed Ledger.",
                            "reasoning_content": "Give a short name.",
                        },
                    }
                ]
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", http_client=http, max_retries=0) as client,
    ):
        rows, report = build_replay(
            [(source, path)],
            track="ft-gpt-oss",
            tokenizer=tokenizer_dir,
            rows_per_source=2,
            transport=OpenAITransport(client),
        )
    assert [row["messages"][-1]["content"] for row in rows] == ["The Seed Ledger."]
    assert next(iter(report.values()))["drops"] == {"prompt fills the serving window": 1}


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


def test_hosted_generation_needs_a_cap_and_withholds_what_it_cannot_cover(tmp_path, monkeypatch):
    out = str(tmp_path / "r.jsonl")
    base = ["--track", "ft-gpt-oss", "--rows-per-source", "1", "--mode", "generate", "--out", out]
    with pytest.raises(SystemExit):
        main([*base, "--base-url", "https://api.example.com/v1/"])
    sent = []

    class Transport:
        live = True

        def complete(self, **request):
            sent.append(request)
            return {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    monkeypatch.setenv("REPLAY_KEY", "k" * 12)
    args = argparse.Namespace(max_usd="0.001", price_in_per_m="0.05", price_out_per_m="0.25")
    metered = _MeteredTransport(Transport(), "k" * 12, args, "ft-gpt-oss")
    with pytest.raises(TeacherAbort, match="worst-case request"):
        metered.complete(model="m", messages=[])
    assert sent == []
    generous = _MeteredTransport(
        Transport(), "k" * 12, argparse.Namespace(**{**vars(args), "max_usd": "1"}), "ft-gpt-oss"
    )
    generous.complete(model="m", messages=[])
    assert len(sent) == 1 and generous.receipt()["responses"] == 1


@pytest.mark.parametrize("rows,shards", [(5, 2), (4, 3)])
def test_shards_are_disjoint_deterministic_and_split_the_quota_evenly(rows, shards, sources, qwen_tokenizer_dir):
    opts = {"track": "ft-hf", "tokenizer": qwen_tokenizer_dir, "mode": "dataset"}
    whole, _ = build_replay(sources[:1], rows_per_source=rows, **opts)
    ids, requested = [], []
    for index in range(shards):
        got, report = build_replay(sources[:1], rows_per_source=rows, shard=(index, shards), **opts)
        (entry,) = report.values()
        requested.append(entry["requested"])
        assert entry["kept"] == len(got) <= entry["requested"]
        ids.append([row["item_id"] for row in got])
    assert requested == [rows // shards + (i < rows % shards) for i in range(shards)] and sum(requested) == rows
    flat = [item for part in ids for item in part]
    assert len(flat) == len(set(flat)) == 2  # the fixture's two candidates, each taken by exactly one shard
    assert all(len(part) <= 1 for part in ids)
    # A shard's rows are exactly the whole run's candidates at its positions, never a reshuffle.
    assert set(flat) <= {row["item_id"] for row in build_replay(sources[:1], rows_per_source=50, **opts)[0]}
    again = [
        [r["item_id"] for r in build_replay(sources[:1], rows_per_source=rows, shard=(i, shards), **opts)[0]]
        for i in range(shards)
    ]
    assert again == ids and len(whole) <= rows
    with pytest.raises(ValueError, match="shard"):
        build_replay(sources[:1], rows_per_source=rows, shard=(shards, shards), **opts)


def test_generation_keeps_accepted_rows_on_a_shortfall_and_drops_the_partial_on_success(
    tmp_path, sources, tokenizer_dir, monkeypatch
):
    answers = iter([True, False, True, True])  # accept, then break one candidate's reply, then accept two

    class Transport:
        live = True

        def complete(self, **request):
            msg = {"role": "assistant", "content": "A new answer.", "reasoning_content": "Thinking."}
            if not next(answers, True):
                msg = {"role": "assistant", "content": None}
            return {
                "choices": [{"index": 0, "finish_reason": "stop", "message": msg}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }

    monkeypatch.setattr(replay, "OpenAITransport", lambda sdk: Transport())
    out = tmp_path / "part.jsonl"
    partial = tmp_path / "part.jsonl.partial"
    base = ["--track", "ft-gpt-oss", "--mode", "generate", "--source", "OpenAssistant/oasst1"]
    base += ["--local", "OpenAssistant/oasst1", str(FIXTURES / "oasst.jsonl"), "--tokenizer", str(tokenizer_dir)]
    base += ["--out", str(out)]
    with pytest.raises(SystemExit):  # a quota no fixture can fill
        main([*base, "--rows-per-source", "1000"])
    assert not out.exists()
    kept = list(read_jsonl(partial))
    assert kept and all(row["source"].startswith("replay:OpenAssistant/oasst1@") for row in kept)
    assert main([*base, "--rows-per-source", "1"]) == 0
    assert len(list(read_jsonl(out))) == 1 and not partial.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
