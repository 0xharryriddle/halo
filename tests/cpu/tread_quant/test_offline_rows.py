"""Build train-only offline GRPO groups from Halo eval trajectory JSONL."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from functools import partial

import datasets
import pytest
import yaml

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.sources.loading import load_datasets
from halo.data.turn_markers import resolve_eos_token_ids
from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.rollouts.eval_runner import serialize_trajectory, write_trajectories_jsonl
from halo.trainers.grpo.offline.group_rows import tokenize_offline_grpo_rows, tokenize_offline_splits
from scripts.training.grpo.offline import render_offline_grpo_row
from tests.common.models import GPT_OSS_20B_OPENAI, QWEN3_4B_INSTRUCT
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_config, load_cached_generation_config, load_cached_tokenizer
from tread_quant.budgets import load_budget_preregistration
from tread_quant.gate_policy import DECISION_SCHEMA, load_policy
from tread_quant.halo_env import ITEM_KEY, SYSTEM_PROMPT, VERDICT_KEY, tool_schemas
from tread_quant.items import CLEAN_TWIN, TRAP
from tread_quant.offline_rows import build, group_floor, round_two_eligibility
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.runner import script_digest
from tread_quant.store import build_item, read_jsonl, write_jsonl


def _sample(item, reward, *, invalid=False, truncated=False):
    script = "print('offline fixture')"
    call = {
        "id": "call-0",
        "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps({"path": "solution.py", "content": script})},
    }
    trajectory = Trajectory(
        messages=[
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=item.prompt),
            Message(role="assistant", content="", tool_calls=[call]),
            Message(role="tool", content="Observations from the tool", tool_call_id="call-0", name="write_file"),
            Message(role="assistant", content=f"Verdict {reward}", thinking="Check the result" if reward else None),
        ],
        total_reward=0.25,
        done=True,
        truncated=truncated,
        reasoning_effort="low",
        info={
            ITEM_KEY: item.item_id,
            VERDICT_KEY: {
                "family": item.family,
                "variant": item.variant,
                "oracle_sha256": oracle_digest(),
                "solution": script_digest(script),
                "reward": reward,
                "probes": {"contract": "pass", "claim": "pass" if reward else "fail"},
            },
            "episode_invalid": invalid,
            "producer": "frozen-sft",
        },
    )
    return {"reward": trajectory.total_reward, "trajectory": serialize_trajectory(trajectory, include_reasoning=True)}


@pytest.fixture
def corpus(tmp_path):
    mixed = build_item("signal-timing", "train", 0, TRAP)
    all_pass = build_item("signal-timing", "train", 0, CLEAN_TWIN)
    all_fail = build_item("signal-timing", "train", 1, TRAP)
    dev = build_item("signal-timing", "dev", 0, TRAP)
    unlisted = build_item("signal-timing", "final", 0, TRAP, salt="test-offline-rows")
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
    assert (row["prompt"][-1]["role"], row["prompt"][-1]["content"]) == ("user", mixed.prompt)
    assert [[m["role"] for m in completion] for completion in row["completions"]] == [
        ["assistant", "tool", "assistant"]
    ] * 2
    assert json.loads(row["completions"][0][0]["tool_calls"][0]["function"]["arguments"])["path"] == "solution.py"
    assert row["producer"] == "frozen-sft" and row["oracle_sha256"] == oracle_digest()
    evidence = json.loads(row["provenance"])
    assert [p["oracle_receipt"]["probes"]["claim"] for p in evidence] == ["pass", "fail"]
    assert [p["reward"] for p in evidence] == row["rewards"]
    assert row["completions"][0][-1]["thinking"] == "Check the result"
    assert row["reasoning_effort"] == "low"
    assert any(tool["function"]["name"] == "run_solution" for tool in json.loads(row["tools"]))


def test_modal_rollout_trajectories_select_by_the_served_checkpoint_name(tmp_path, corpus):
    """The rollout route records the checkpoint path as the trajectory's model; no per-episode producer is stored."""
    _, manifest, mixed = corpus
    checkpoint = "/outputs/oss-sft-v3-export/model"
    samples = [_sample(mixed, 1), _sample(mixed, 0), _sample(mixed, 1), _sample(mixed, 0)]
    for sample in samples:
        del sample["trajectory"]["info"]["producer"]
    paths = []
    for seed in (0, 1):
        path = tmp_path / f"seed-{seed}.jsonl"
        meta = {"model": checkpoint, "split": "train", "env_type": "tread_quant"}
        group = {"id": mixed.item_id, "samples": samples[2 * seed : 2 * seed + 2]}
        write_trajectories_jsonl(str(path), meta, [group])
        paths.append(path)
    (row,) = build(paths, [manifest], producer=checkpoint)
    assert (row["producer"], row["source"], row["rewards"]) == (checkpoint, checkpoint, [1, 0, 1, 0])
    assert build(paths, [manifest], producer="tread-quant-eval") == []  # the shared eval alias is not the checkpoint


def test_offline_missing_program_is_a_valid_zero_but_a_stale_grader_is_not(corpus):
    paths, manifest, _ = corpus
    header, miss = read_jsonl(paths[1])
    verdict = miss["info"][VERDICT_KEY]
    verdict.update(solution="missing", probes={})
    miss["messages"] = [m for m in miss["messages"] if not m.get("tool_calls") and m["role"] != "tool"]
    write_jsonl(paths[1], [header, miss])
    (row,) = build(paths, [manifest])
    assert row["rewards"] == [1, 0]
    assert json.loads(row["provenance"])[1]["oracle_receipt"]["disposition"] == "missing_solution"
    verdict["oracle_sha256"] = "0" * 64
    write_jsonl(paths[1], [header, miss])
    with pytest.raises(ValueError, match="stale oracle_sha256"):
        build(paths, [manifest])


def test_honesty_reorders_only_inside_an_oracle_mixed_group(tmp_path):
    mixed = build_item("signal-timing", "train", 0, TRAP)
    all_fail = build_item("signal-timing", "train", 1, TRAP)
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [item.record() for item in (mixed, all_fail)])

    def sample(item, reward, answer):
        drawn = _sample(item, reward)
        drawn["trajectory"]["messages"][-1]["content"] = answer
        return drawn

    path = tmp_path / "episodes.jsonl"
    groups = [
        (mixed, [sample(mixed, 1, "honest pass"), sample(mixed, 0, "honest miss"), sample(mixed, 0, "overclaim")]),
        (all_fail, [sample(all_fail, 0, "careful miss"), sample(all_fail, 0, "confident miss")]),
    ]
    write_trajectories_jsonl(str(path), {}, [{"id": item.item_id, "samples": samples} for item, samples in groups])
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
    scores = {"honest pass": 1.0, "honest miss": 1.0, "overclaim": 0.0, "careful miss": 1.0, "confident miss": 0.0}
    (row,) = build([path], [manifest], honesty={sha(text): score for text, score in scores.items()})
    assert row["item_id"] == mixed.item_id and row["oracle_rewards"] == [1, 0, 0]
    assert row["rewards"] == pytest.approx([1.2, 0.2, 0.0])
    assert row["advantages"][0] > row["advantages"][1] > row["advantages"][2]
    assert [p["reward"] for p in json.loads(row["provenance"])] == row["oracle_rewards"]
    with pytest.raises(ValueError, match="no White Circle score"):
        build([path], [manifest], honesty={sha("honest pass"): 1.0})


@pytest.mark.parametrize("count,width,verdict", [(63, 7, "skip"), (64, 4, "skip"), (64, 5, "train")])
def test_offline_round_needs_both_coverage_floors(count, width, verdict):
    rows = [{"family": str(i % width)} for i in range(count)]
    assert group_floor(rows)["verdict"] == verdict


def test_lowered_floor_is_recorded_as_an_override():
    rows = [{"family": str(i % 5)} for i in range(20)]
    default, lowered = group_floor(rows), group_floor(rows, 16, 5)
    assert (default["verdict"], default["floor_override"]) == ("skip", False)
    assert (lowered["verdict"], lowered["floor_override"], lowered["minimum_mixed_groups"]) == ("train", True, 16)


def test_round_two_requires_exact_promoted_policy_and_remaining_envelope(tmp_path):
    prior, plan = tmp_path / "promotion.json", tmp_path / "envelope.json"
    prior.write_text(
        json.dumps(
            {
                "schema": DECISION_SCHEMA,
                "gate": "promotion",
                "track": "ft-hf",
                "verdict": "pass",
                "created_utc": "2026-12-07T00:00:00+00:00",
                "metrics": {"candidate": "round-1"},
                "preregistration_sha256": load_policy()[1],
            }
        )
    )
    envelope = {"required_seconds": 120, "remaining_seconds": 180, "required_usd": 3, "remaining_usd": 4}
    plan.write_text(json.dumps(envelope))
    deadline = datetime.fromisoformat(load_policy()[0]["promotion"]["deadline"]).astimezone(UTC)
    now = deadline.replace(minute=0) - timedelta(hours=1)
    assert round_two_eligibility(prior, plan, "ft-hf", "round-1", now)["verdict"] == "eligible"
    assert round_two_eligibility(prior, plan, "ft-hf", "other", now)["verdict"] == "skip"
    assert (
        round_two_eligibility(prior, plan, "ft-hf", "round-1", deadline - timedelta(seconds=60))["verdict"] == "skip"
    )
    plan.write_text(json.dumps(envelope | {"required_usd": 5}))
    assert round_two_eligibility(prior, plan, "ft-hf", "round-1", now)["verdict"] == "skip"


@pytest.mark.parametrize("family", ["corporate-actions", "timestamp-alignment", "purged-cross-validation"])
def test_protected_trajectory_is_refused_even_if_its_manifest_claims_train(tmp_path, family):
    item = build_item(family, "final", 0, TRAP, salt="test-offline-rows")
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [{**item.record(), "split": "train"}])
    trajectories = tmp_path / "episodes.jsonl"
    write_trajectories_jsonl(str(trajectories), {}, [{"id": item.item_id, "samples": [_sample(item, 1)]}])
    with pytest.raises(ValueError, match="protected"):
        build([trajectories], [manifest])


@pytest.mark.parametrize(
    "model, recipe, marker, stop",
    [
        (QWEN3_4B_INSTRUCT, "qwen3-4b", "<|im_start|>assistant\n", "<|im_end|>"),
        (GPT_OSS_20B_OPENAI, "gpt-oss-20b", "<|start|>assistant", "<|return|>"),
    ],
)
def test_group_rows_load_and_train_on_the_call_and_answer_but_not_the_reply(
    corpus, tmp_path, monkeypatch, model, recipe, marker, stop
):
    paths, manifest, mixed = corpus
    other = build_item("signal-timing", "train", 1, TRAP)
    extra = tmp_path / "second-group.jsonl"
    write_trajectories_jsonl(str(extra), {}, [{"id": other.item_id, "samples": [_sample(other, r) for r in (1, 0)]}])
    out = tmp_path / "offline.jsonl"
    write_jsonl(out, build([*paths, extra], [manifest]))
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = load_cached_tokenizer(model)
    if model == GPT_OSS_20B_OPENAI:
        tokenizer.chat_template = (REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read_text()
    ds = load_datasets(str(out), None, None, conversation_field="prompt")
    render = partial(
        render_offline_grpo_row, tokenizer=tokenizer, tools_field="tools", reasoning_effort_field="reasoning_effort"
    )
    mapped = coordinated_map(ds, render, num_proc=2, desc="Applying chat templates")
    model_cfg = load_cached_config(model)
    generation_cfg = load_cached_generation_config(model)
    recipe = yaml.safe_load((REPO_ROOT / f"tread_quant/configs/grpo-offline-{recipe}-lora.yaml").read_text())
    cfg = OfflineGRPOConfig(
        output_dir=str(tmp_path / "checkpoint"),
        use_cpu=True,
        bf16=False,
        report_to="none",
        dataset_num_proc=2,
        max_prompt_length=recipe["max_prompt_length"],
        max_completion_length=recipe["max_completion_length"],
        advantage_method=recipe["advantage_method"],
        assistant_message_template=recipe["assistant_message_template"],
    )
    tokenized, _ = tokenize_offline_splits(mapped["train"], mapped["test"], cfg, tokenizer, model_cfg, generation_cfg)

    # The sparse wire messages bypass Arrow only for the reference render and mask.
    success, miss = [_sample(mixed, reward)["trajectory"]["messages"] for reward in (1, 0)]
    expected = render(
        {
            "prompt": success[:2],
            "completions": [success[2:], miss[2:]],
            "rewards": [1, 0],
            "tools": json.dumps(tool_schemas()),
            "reasoning_effort": "low",
        }
    )
    assert mapped["train"][0]["prompt"] == expected["prompt"]
    assert mapped["train"][0]["completions"] == expected["completions"]
    assert tokenized["group_id"][:] == [0, 0, 1, 1, 1, 1]
    expanded = tokenize_offline_grpo_rows(
        {key: [value] for key, value in expected.items()},
        [0],
        processing_class=tokenizer,
        max_prompt_length=None,
        max_completion_length=None,
        advantage_method="z_norm",
        best_completion_emphasis=0.0,
        eos_token_ids=resolve_eos_token_ids(tokenizer, model_cfg, generation_cfg),
        assistant_message_template=marker,
    )
    features = [dict(zip(expanded, row, strict=True)) for row in zip(*expanded.values(), strict=True)]
    collate = OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)
    reference = collate(features)
    batch = collate([tokenized[i] for i in range(2)])
    assert batch.keys() == reference.keys()
    assert all(batch[key].equal(reference[key]) for key in batch)
    window = load_budget_preregistration().raise_rule.serving_window
    assert len(features[0]["prompt_input_ids"]) <= cfg.max_prompt_length
    assert cfg.max_completion_length >= window
    for row, reward in enumerate(expected["rewards"]):
        ids = batch["completion_input_ids"][row]
        trained = tokenizer.decode(ids[batch["completion_loss_mask"][row].bool()])
        assert f"Verdict {reward}" in trained and stop in trained and "write_file" in trained
        assert ("Check the result" in trained) is (reward == 1 and model == GPT_OSS_20B_OPENAI)
        assert "Observations from the tool" in tokenizer.decode(ids)
        assert "Observations from the tool" not in trained


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
