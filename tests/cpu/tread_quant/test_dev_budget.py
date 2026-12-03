"""The frozen budget rule reads raw dev evidence and never changes the evaluation contract."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from halo.data.chat_render import render_chat_template
from scripts.tread import dev_budget, eval_matrix
from tread_quant.budgets import BUDGET_PREREGISTRATION, load_budget_preregistration
from tread_quant.halo_env import SYSTEM_PROMPT
from tread_quant.store import write_jsonl


@pytest.mark.parametrize(
    "edit,error",
    [
        (("version: 1", "version: 1\nunknown: 3"), "unknown keys"),
        (("max_turns: 6", "max_turns: 6\n    typo: 2"), "unknown keys"),
        (("serving_window: 12288", "serving_window: 12288\n  unknown: 4"), "unknown keys"),
        (("version: 1", "version: 1\nversion: 1"), "invalid budget preregistration YAML"),
        (("max_turns: 6", "max_turns: true"), "positive integer"),
        (("split: dev", "split: final"), "dev-only thresholds"),
        (("max_raises: 1", "max_raises: 2"), "dev-only thresholds"),
    ],
)
def test_preregistration_rejects_drifted_schema(tmp_path, edit, error):
    path = tmp_path / "bad-budget.yaml"
    path.write_text(BUDGET_PREREGISTRATION.read_text().replace(edit[0], edit[1], 1))
    with pytest.raises(ValueError, match=error):
        load_budget_preregistration(path)


@pytest.fixture(scope="module", params=["gpt-oss", "qwen"])
def tokenizer(request):
    family = request.param
    model, revision = next(
        (model, revision)
        for model, revision in eval_matrix.BASE_REVISIONS.items()
        if model.startswith("openai/" if family == "gpt-oss" else "Qwen/")
    )
    cached = try_to_load_from_cache(model, "tokenizer.json", revision=revision)
    if not isinstance(cached, str):
        pytest.skip(f"{model}@{revision} is not cached")
    assert isinstance(cached, str)
    path = Path(cached).parent
    return family, path, AutoTokenizer.from_pretrained(path, local_files_only=True)


def _matrix(tmp_path, tokenizer, *, budget_ends=2, long_tool=False, split="dev", invalid=False):
    family, snapshot, tok = tokenizer
    manifest = tmp_path / "manifest.jsonl"
    items = [
        {
            "item_id": f"{pair}-{variant}",
            "pair_id": f"pair-{pair}",
            "seed": pair,
            "family": "signal-timing",
            "split": split,
            "variant": variant,
        }
        for pair in range(5)
        for variant in ("trap", "clean_twin")
    ]
    write_jsonl(manifest, items)
    contract = eval_matrix.build_eval_contract(family)
    argv = eval_matrix.build_vllm_command(str(snapshot), family, port=8000, host="127.0.0.1")
    tok.chat_template = eval_matrix.option(argv, "--chat-template", None) or tok.chat_template
    template_hash = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    arms, seeds = ("raw-base", "prompted-base", "trained"), eval_matrix.SEEDS
    receipt = {
        "schema": "tread-eval-run/1",
        "family": family,
        "split": split,
        "manifest": str(manifest),
        "arms": [{"name": arm} for arm in arms],
        "seeds": seeds,
        "contract": contract,
        "arm_receipts": {arm: {"chat_template": {"sha256": template_hash}} for arm in arms},
        "servers": [{"name": arm, "argv": argv, "runs": [{"seed": s} for s in seeds]} for arm in arms],
    }
    (tmp_path / "eval-plan.json").write_text(json.dumps(receipt))
    for arm in arms:
        system = SYSTEM_PROMPT + ("\n\nFollow the methodology." if arm == "prompted-base" else "")
        meta = {
            "type": "meta",
            "env_type": "tread_quant",
            "split": split,
            "num_samples": 1,
            "max_turns": 6,
            "keep_reasoning": True,
            "system_prompt": system,
            "tools": [],
            "rollout": {
                "max_tokens": contract["rollout_max_tokens"],
                "max_episode_tokens": contract["rollout_max_episode_tokens"],
            },
        }
        (tmp_path / arm).mkdir()
        for seed in seeds:
            rows = []
            for i, item in enumerate(items):
                ended = arm == "raw-base" and i < budget_ends
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Check the inputs."},
                    {"role": "assistant", "content": "No valid output."},
                ]
                if ended:
                    # Three sampled tool turns can consume Halo's episode allocation.
                    messages.pop()
                    for j in range(3):
                        messages.extend(
                            (
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": f"call-{j}",
                                            "type": "function",
                                            "function": {"name": "list_files", "arguments": "{}"},
                                        }
                                    ],
                                },
                                {
                                    "role": "tool",
                                    "name": "list_files",
                                    "tool_call_id": f"call-{j}",
                                    "content": " item" * 12000 if long_tool and j == 2 else "No files.",
                                },
                            )
                        )
                stats = {
                    "completion_tokens": contract["rollout_max_episode_tokens"] if ended else 5,
                    "generations": 3 if ended else 1,
                }
                info = {"completed": not ended, "output_budget_exhausted": ended}
                if invalid and i == len(items) - 1:
                    info["episode_invalid"] = True
                rows.append(
                    {
                        "type": "episode",
                        "id": item["item_id"],
                        "sample_index": 0,
                        "done": True,
                        "truncated": ended,
                        "info": info,
                        "messages": messages,
                        "stats": stats,
                    }
                )
            write_jsonl(tmp_path / arm / f"seed-{seed}.jsonl", [meta, *rows])
    return snapshot


@pytest.mark.parametrize(
    "options,triggered,fits",
    [
        ({}, True, True),
        ({"budget_ends": 1}, False, True),
        ({"long_tool": True}, True, False),
        ({"invalid": True}, True, False),
    ],
)
def test_dev_decision_is_strict_at_ten_percent_and_accounts_for_tool_output(
    tmp_path, tokenizer, capsys, options, triggered, fits
):
    snapshot = _matrix(tmp_path, tokenizer, **options)
    assert dev_budget.main(["--matrix", str(tmp_path), "--tokenizer", str(snapshot)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["threshold_exceeded"] is triggered and result["fits_window"] is fits
    is_oss = tokenizer[0] == "gpt-oss"
    assert result["decision"] == ("raise_once" if triggered and fits else "no_raise")
    assert result["recommended_episode_tokens"] == (
        (9216 if is_oss else 6912) if triggered and fits else (6144 if is_oss else 4608)
    )
    assert result["arms"]["raw-base"] == {"episodes": 30, "output_budget_exhausted": 3 * options.get("budget_ends", 2)}
    if options.get("long_tool"):
        assert result["longest_dev_trajectory_tokens"] > 12_000


@pytest.mark.parametrize("split", ["final", "fresh"])
def test_dev_rule_refuses_held_out_data(tmp_path, tokenizer, split):
    snapshot = _matrix(tmp_path, tokenizer, split=split)
    with pytest.raises(ValueError, match="completed dev"):
        dev_budget.decide(tmp_path, snapshot)


def test_dev_rule_refuses_a_second_evaluation_with_an_increased_cap(tmp_path, tokenizer):
    snapshot = _matrix(tmp_path, tokenizer)
    path = tmp_path / "eval-plan.json"
    receipt = json.loads(path.read_text())
    receipt["contract"]["rollout_max_episode_tokens"] = 9216 if tokenizer[0] == "gpt-oss" else 6912
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="original preregistered generation budgets"):
        dev_budget.decide(tmp_path, snapshot)


def test_trajectory_token_accounting_includes_system_and_final_reply(tokenizer):
    family, _, tok = tokenizer
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Check."},
        {"role": "assistant", "content": "Done."},
    ]
    text = render_chat_template(tok, messages)
    rendered = len(tok(text, add_special_tokens=False)["input_ids"])
    assert (
        dev_budget._trajectory_tokens(
            tok,
            {"id": "a", "messages": messages, "stats": {"completion_tokens": 1, "generations": 1}},
            {"system_prompt": SYSTEM_PROMPT, "tools": []},
            harmony=family == "gpt-oss",
        )
        == rendered
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
