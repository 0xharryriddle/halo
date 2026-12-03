"""Build train-only offline GRPO groups from Halo eval trajectory JSONL."""

import json

import pytest
from datasets import load_dataset

from halo.data.collators.offline_grpo import OfflineGRPOCPDataCollatorWithPadding
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.eval_runner import serialize_trajectory, write_trajectories_jsonl
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows
from scripts.training.grpo.offline import render_offline_grpo_row
from tests.common.models import GPT_OSS_20B_OPENAI, QWEN3_4B_INSTRUCT
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer, resolve_cached_eos_token_ids
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY
from tread_quant.items import CLEAN_TWIN, TRAP
from tread_quant.offline_rows import build, main
from tread_quant.store import build_item, read_jsonl, write_jsonl


def _sample(item, reward, *, invalid=False, truncated=False):
    call = {"id": "call-0", "type": "function", "function": {"name": "run_solution", "arguments": "{}"}}
    trajectory = Trajectory(
        messages=[
            Message(role="system", content="Work in the research workspace."),
            Message(role="user", content=item.prompt),
            Message(role="assistant", content="", tool_calls=[call]),
            Message(role="tool", content="Observations from the tool", tool_call_id="call-0"),
            Message(role="assistant", content=f"Verdict {reward}", thinking="Check the result"),
        ],
        total_reward=0.25,
        done=True,
        truncated=truncated,
        reasoning_effort="low",
        info={ITEM_KEY: item.item_id, VERDICT_KEY: {"reward": reward}, "episode_invalid": invalid},
    )
    return {"reward": trajectory.total_reward, "trajectory": serialize_trajectory(trajectory, include_reasoning=True)}


@pytest.fixture
def corpus(tmp_path):
    mixed = build_item("signal-timing", "train", 0, TRAP)
    all_pass = build_item("signal-timing", "train", 0, CLEAN_TWIN)
    all_fail = build_item("signal-timing", "train", 1, TRAP)
    dev = build_item("signal-timing", "dev", 0, TRAP)
    unlisted = build_item("signal-timing", "final", 0, TRAP)
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [item.record() for item in (mixed, all_pass, all_fail, dev)])
    first = tmp_path / "episodes-a.jsonl"
    second = tmp_path / "episodes-b.jsonl"
    groups = [
        (
            mixed,
            [
                _sample(mixed, 1),
                _sample(mixed, 0, invalid=True),
                {"generation_error": "offline"},
                _sample(mixed, 0, truncated=True),
            ],
        ),
        (all_pass, [_sample(all_pass, 1), _sample(all_pass, 1), _sample(all_pass, 0, invalid=True)]),
        (all_fail, [_sample(all_fail, 0), _sample(all_fail, 0)]),
        (dev, [_sample(dev, 1), _sample(dev, 0)]),
        (unlisted, [_sample(unlisted, 1), _sample(unlisted, 0)]),
    ]
    write_trajectories_jsonl(str(first), {}, [{"id": item.item_id, "samples": samples} for item, samples in groups])
    write_trajectories_jsonl(str(second), {}, [{"id": mixed.item_id, "samples": [_sample(mixed, 0)]}])
    return [first, second], manifest, mixed


def test_build_groups_exact_oracle_rewards_and_drops_out_of_scope_episodes(corpus):
    paths, manifest, mixed = corpus
    (row,) = build(paths, [manifest])
    assert row["item_id"] == mixed.item_id
    assert row["rewards"] == [1, 0]
    assert row["advantages"] == pytest.approx([0.7070067953, -0.7070067953])
    assert row["prompt"][-1] == {"role": "user", "content": mixed.prompt}
    assert [[m["role"] for m in completion] for completion in row["completions"]] == [
        ["assistant", "tool", "assistant"]
    ] * 2
    assert row["completions"][0][0]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert row["completions"][0][-1]["thinking"] == "Check the result"
    assert row["reasoning_effort"] == "low"
    assert any(tool["function"]["name"] == "run_solution" for tool in json.loads(row["tools"]))


@pytest.mark.parametrize("family", ["corporate-actions", "timestamp-alignment", "purged-cross-validation"])
def test_protected_trajectory_is_refused_even_if_its_manifest_claims_train(tmp_path, family):
    item = build_item(family, "final", 0, TRAP)
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [{**item.record(), "split": "train"}])
    trajectories = tmp_path / "episodes.jsonl"
    write_trajectories_jsonl(str(trajectories), {}, [{"id": item.item_id, "samples": [_sample(item, 1)]}])
    with pytest.raises(ValueError, match="protected"):
        build([trajectories], [manifest])


@pytest.mark.parametrize(
    "model, marker, stop",
    [
        (QWEN3_4B_INSTRUCT, "<|im_start|>assistant\n", "<|im_end|>"),
        (GPT_OSS_20B_OPENAI, "<|start|>assistant", "<|return|>"),
    ],
)
def test_cli_rows_load_and_train_on_the_call_and_answer_but_not_the_reply(corpus, tmp_path, model, marker, stop):
    paths, manifest, _ = corpus
    out = tmp_path / "offline.jsonl"
    assert main(["--trajectories", *map(str, paths), "--manifest", str(manifest), "--out", str(out)]) == 0
    assert len(list(read_jsonl(out))) == 1
    tokenizer = load_cached_tokenizer(model)
    if model == GPT_OSS_20B_OPENAI:
        tokenizer.chat_template = (REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    dataset = load_dataset("json", data_files=str(out), split="train", cache_dir=str(tmp_path / "cache"))
    rendered = render_offline_grpo_row(dataset[0], tokenizer, "tools", "reasoning_effort")
    eos = resolve_cached_eos_token_ids(model, tokenizer)
    expanded = tokenize_offline_grpo_rows(
        {key: [value] for key, value in rendered.items()},
        [0],
        processing_class=tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=eos,
        assistant_message_template=marker,
    )
    assert expanded["advantage"] == pytest.approx(rendered["advantages"])
    features = [dict(zip(expanded, row, strict=True)) for row in zip(*expanded.values(), strict=True)]
    batch = OfflineGRPOCPDataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)(features)
    for row, reward in enumerate(rendered["rewards"]):
        ids, labels = batch["input_ids"][row], batch["labels"][row]
        trained = tokenizer.decode(labels[labels != -100])
        assert f"Verdict {reward}" in trained and stop in trained and "run_solution" in trained
        assert "Observations from the tool" in tokenizer.decode(ids)
        assert "Observations from the tool" not in trained
        assert "Work in the research workspace." not in trained


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
