"""The render check trains what each track's model must emit: every call and the final answer, on the channel the
checkpoint's own template writes it on, and no prompt or tool output. Uses tokenizers from the local HF cache."""

import json

import pytest

from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer
from tread_quant.halo_env import tool_schemas
from tread_quant.traces import render_check

GPT_OSS = "openai/gpt-oss-20b"
QWEN3_4B = "Qwen/Qwen3-4B-Instruct-2507"
HARMONY = str(REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja")
MULTITURN = str(REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-multiturn.jinja")
SOLUTION = (
    "import json\nfrom pathlib import Path\n\nPath('out/results.json').write_text(json.dumps({'sharpe': 0.5}))\n"
)


def _call(index: int, name: str, **arguments) -> dict:
    return {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _row(final_reasoning: str | None = None) -> dict:
    final = {"role": "assistant", "content": '{"status": "completed", "claims": {"sharpe": 0.5}}'}
    if final_reasoning:
        final["thinking"] = final["reasoning_content"] = final_reasoning
    messages = [
        {"role": "system", "content": "You are a quantitative research engineer working in a sandboxed workspace."},
        {"role": "user", "content": "Compute the Sharpe ratio of the strategy described in data/README.md exactly."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call(0, "write_file", path="solution.py", content=SOLUTION)],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "Successfully wrote 80 bytes to solution.py"},
        {"role": "assistant", "content": "", "tool_calls": [_call(1, "run_solution")]},
        {"role": "tool", "tool_call_id": "c1", "content": "Code executed successfully (no output)\nout/ now holds: x"},
        final,
    ]
    return {"messages": messages, "tools": json.dumps(tool_schemas()), "item_id": "tq-test"}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for model in (GPT_OSS, QWEN3_4B):
        load_cached_tokenizer(model)  # skips where the tokenizer is not cached
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def test_qwen_trains_every_call_and_the_answer_and_nothing_else():
    report = render_check([_row()], QWEN3_4B, None, "<|im_start|>assistant\n")
    assert report["problems"] == {} and report["final_answer_openers"] == {"<|im_start|>assistant\n": 1}
    assert report["served_prefix"] == {"assistant_turns": 3, "mismatches": 0}


def test_a_gpt_oss_final_with_its_reasoning_trains_on_the_final_channel_under_harmony():
    report = render_check([_row("I check the conventions first.")], GPT_OSS, HARMONY, "<|start|>assistant")
    assert report["problems"] == {}
    assert report["final_answer_openers"] == {"<|start|>assistant<|channel|>final<|message|>": 1}
    assert report["served_prefix"] == {"assistant_turns": 3, "mismatches": 0}


def test_training_on_the_gpt_oss_checkpoint_template_shows_a_history_the_server_never_serves():
    """Served, the checkpoint's own template double-encodes earlier calls' arguments (it applies tojson to the JSON
    string a server receives), while Halo's SFT row tokenizer renders them as objects, so later turns train on a
    history the server never shows: one reason the gpt-oss config trains and serves on harmony."""
    report = render_check([_row("I check the conventions first.")], GPT_OSS, None, "<|start|>assistant")
    assert report["served_prefix"] == {"assistant_turns": 3, "mismatches": 2}
    assert report["problems"] == {"served prompt is not a token prefix of the training render": 1}


def test_a_gpt_oss_final_without_reasoning_is_flagged_off_its_channel_under_harmony():
    report = render_check([_row()], GPT_OSS, HARMONY, "<|start|>assistant")
    assert report["problems"] == {"final answer opens unlike the checkpoint's own template": 1}
    assert report["final_answer_openers"] == {"<|start|>assistant<|message|>": 1}


def test_the_multiturn_template_trains_no_tool_call():
    marker = "<|start|>assistant<|channel|>final<|message|>"
    report = render_check([_row("I check the conventions first.")], GPT_OSS, MULTITURN, marker)
    assert {"call name not trained", "written program not trained"} <= set(report["problems"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
