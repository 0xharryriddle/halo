"""The frozen budget rule reads raw dev evidence and never changes the evaluation contract."""

from pathlib import Path

import pytest
from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from halo.data.chat_render import render_chat_template
from scripts.tread import dev_budget, eval_matrix
from tread_quant.budgets import BUDGET_PREREGISTRATION, load_budget_preregistration
from tread_quant.halo_env import SYSTEM_PROMPT


@pytest.mark.parametrize(
    "edit,error",
    [
        (("version: 2", "version: 2\nunknown: 3"), "unknown keys"),
        (("max_turns: 8", "max_turns: 8\n    typo: 2"), "unknown keys"),
        (("serving_window: 20480", "serving_window: 20480\n  unknown: 4"), "unknown keys"),
        (("version: 2", "version: 2\nversion: 2"), "invalid budget preregistration YAML"),
        (("max_turns: 8", "max_turns: true"), "positive integer"),
        (("split: dev", "split: final"), "dev-only thresholds"),
        (("max_raises: 1", "max_raises: 2"), "dev-only thresholds"),
        (("serving_window: 20480", "serving_window: 12288"), "dev-only thresholds"),
        (("version: 2", "version: 3"), "unsupported"),
        (("rollout_max_episode_tokens: 6912", "rollout_max_episode_tokens: 24576"), "inconsistent"),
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


def test_the_raise_is_applied_once(tmp_path, tokenizer):
    assert load_budget_preregistration().version == 2
    with pytest.raises(ValueError, match="already applied"):
        dev_budget.decide(tmp_path, tokenizer[1])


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
