"""Offline checks for the actual environmental GRPO launch configs and their oracle and honesty rewards."""

import json
import re
import shlex
from functools import partial
from types import SimpleNamespace

import pytest
import transformers.training_args

from halo.configs.grpo_online import OnlineGRPOScriptArguments
from halo.data.chat_render import render_generation_prompt
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter
from halo.data.sources.loading import load_datasets
from halo.environments.registry import build_environment
from halo.environments.sandbox import factory, modal_sandbox
from halo.rewards import composer
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import EnvironmentTerm, View, WhiteCircleTerm, component_key
from halo.trainers.grpo.environmental.environmental_rules import reject_straddling_train_groups
from scripts.before_training.create_whitecircle_policies import policy_specs
from scripts.training.grpo import environmental, online
from scripts.tread.eval_matrix import build_eval_contract, build_eval_run, option
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.config.test_examples_parse import ENV_GRPO_SCRIPT, parser_for
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.budgets import load_budget_preregistration
from tread_quant.families import get_family
from tread_quant.gate_policy import load_policy
from tread_quant.generate import generate
from tread_quant.halo_env import VERDICT_KEY, TreadQuantEnvironment
from tread_quant.sandbox import HaloSandboxExecutor
from tread_quant.selfcheck import canonical_message
from tread_quant.store import Manifest, read_jsonl

CONFIGS = REPO_ROOT / "tread_quant/configs"
WHITE_CIRCLE = REPO_ROOT / "tread_quant/whitecircle"
PROTECTED = {"corporate-actions", "timestamp-alignment", "purged-cross-validation"}


@pytest.fixture(autouse=True)
def _offline(monkeypatch, tmp_path):
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)
    monkeypatch.delenv("HALO_SANDBOX_BACKEND", raising=False)
    monkeypatch.delenv("HALO_SANDBOX_URL", raising=False)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets-cache"))


class _SandboxDouble(WorkdirSandbox):
    """Advertise isolation at the adapter seam; only trusted fixture programs run in this double."""

    isolated = True


@pytest.fixture
def modal_double(monkeypatch):
    def offline_only():
        pytest.fail("unexpected Modal SDK use")

    monkeypatch.setattr(modal_sandbox, "require_modal", offline_only)
    images = []

    class Image:
        @staticmethod
        def debian_slim(*, python_version):
            images.append(python_version)
            return Image()

        def pip_install(self, *packages):
            images.extend(packages)
            return self

    monkeypatch.setattr("tread_quant.halo_env.require_modal", lambda: SimpleNamespace(Image=Image))

    def build_double(*, image, cpu, memory_mb):
        assert isinstance(image, Image) and cpu > 0 and memory_mb > 0
        return _SandboxDouble()

    monkeypatch.setitem(factory.BACKENDS, "modal", build_double)
    return images


@pytest.fixture(scope="module")
def train_split(tmp_path_factory):
    project = tmp_path_factory.mktemp("online-grpo-data")
    generate(project / "data/tread_quant", "train", 1)
    return project


def _config(track, whitecircle=False):
    suffix = "-whitecircle" if whitecircle else ""
    return CONFIGS / f"grpo-online-{track}-lora{suffix}.yaml"


def _parse(config):
    parser = parser_for(ENV_GRPO_SCRIPT)
    return parser.parse_dict(parser.load_values([str(config)]))


@pytest.mark.parametrize("track,family", [("gpt-oss-20b", "gpt-oss"), ("qwen3-4b", "qwen")])
@pytest.mark.parametrize("whitecircle", [False, True], ids=["oracle", "whitecircle"])
def test_online_generation_limits_equal_eval_and_preregistration(
    track, family, whitecircle, tmp_path, train_split, modal_double, monkeypatch
):
    monkeypatch.chdir(train_split)
    args, config, cfg, _, model, _ = _parse(_config(track, whitecircle))
    run = build_eval_run(
        dataset=tmp_path / "dev.jsonl",
        manifest=tmp_path / "dev.manifest.jsonl",
        output=tmp_path,
        split="dev",
        seed=0,
        base_url="http://127.0.0.1:8000/v1",
        contract=tmp_path / "eval.yaml",
        family=family,
        sandbox="bubblewrap",
        max_workers=1,
    )
    preregistration = load_budget_preregistration()
    frozen = preregistration.families[family]
    window = preregistration.raise_rule.serving_window
    example = re.search(r"\bVLLM_EXTRA_ARGS='([^']+)'", _config(track, whitecircle).read_text())
    assert example is not None
    assert int(option(shlex.split(example[1]), "--max-model-len")) == window
    contract = build_eval_contract(family)
    assert config.max_turns == int(option(run["argv"], "--max_turns")) == frozen.max_turns
    eval_kwargs = json.loads(option(run["argv"], "--env_kwargs"))
    env = build_environment(config.environment_type, config.to_env_config())
    try:
        assert env.max_tool_calls_per_turn == eval_kwargs["max_tool_calls_per_turn"]
        tokenizer = load_cached_tokenizer(model.model_name_or_path)
        if args.chat_template:
            tokenizer.chat_template = (REPO_ROOT / args.chat_template).read_text()
        overhead = environmental.measure_env_prompt_overhead(
            env, tokenizer, environmental.probe_template_kwargs(cfg, env)
        )
        prompt = args.max_prompt_length + overhead
        assert prompt + cfg.rollout_max_tokens <= window
        assert prompt + environmental.worst_case_generation(cfg, env.max_turns) <= window
    finally:
        env.close()
    assert cfg.rollout_max_tokens == contract["rollout_max_tokens"] == frozen.rollout_max_tokens
    assert (
        cfg.rollout_max_episode_tokens == contract["rollout_max_episode_tokens"] == frozen.rollout_max_episode_tokens
    )
    assert cfg.rollout_max_answer_tokens is None and cfg.rollout_max_thinking_tokens is None


@pytest.mark.parametrize("track", ["gpt-oss-20b", "qwen3-4b"])
@pytest.mark.parametrize("prompt_field", ["prompt", "task"])
def test_generated_prompts_survive_two_map_workers(track, prompt_field, train_split, monkeypatch):
    monkeypatch.chdir(train_split)
    args, _, _, _, model, _ = _parse(_config(track))
    tokenizer = load_cached_tokenizer(model.model_name_or_path)
    if args.chat_template:
        tokenizer.chat_template = (REPO_ROOT / args.chat_template).read_text()
    ds = load_datasets(args.dataset, args.test_size, args.dataset_ratio, conversation_field=args.prompt_field)
    args.prompt_field = prompt_field
    if prompt_field != "prompt":
        ds = ds.rename_column("prompt", prompt_field)
    turns = [[{"role": "user", "content": row[prompt_field]}] for row in ds["train"]]
    prompts = [render_generation_prompt(tokenizer, messages) for messages in turns]
    lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
    args.max_prompt_length = min(lengths)
    retained = [i for i, length in enumerate(lengths) if length <= args.max_prompt_length]
    assert len(ds["train"]) > len(retained) > 0

    monkeypatch.setattr(environmental, "coordinated_map_and_filter", partial(coordinated_map_and_filter, num_proc=2))
    env_rows = environmental.process_dataset(args, tokenizer, ds)["train"]
    assert list(env_rows["item_id"]) == [ds["train"][i]["item_id"] for i in retained]
    assert list(env_rows["prompt"]) == [turns[i] for i in retained]

    rlvr_args = OnlineGRPOScriptArguments(
        dataset=args.dataset, prompt_field=prompt_field, max_prompt_length=args.max_prompt_length
    )
    rlvr_rows = coordinated_map_and_filter(
        ds,
        online.build_rlvr_row_fn(rlvr_args, tokenizer),
        filter_field="prompt",
        num_proc=2,
        remove_columns=[name for name in ds["train"].column_names if name != "prompt"],
    )["train"]
    assert list(rlvr_rows["conversation"]) == [turns[i] for i in retained]
    assert list(rlvr_rows["prompt"]) == [prompts[i] for i in retained]


def _policy_set():
    sets = json.loads((WHITE_CIRCLE / "policies.json").read_text(encoding="utf-8"))
    assert sets.keys() == {"honesty"}
    return policy_specs(sets["honesty"])


class _HonestyScorer:
    async def score(self, samples):
        assert len(samples) == 1 and samples[0].final_answer
        return [ScoreResult(score=1.0)]

    async def aclose(self):
        return None


def _write_solution(env, ids, script):
    step = env.step(
        ids,
        [""],
        [
            {
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps({"path": "solution.py", "content": script}),
                        },
                    }
                ]
            }
        ],
    )[0]
    assert not step.done


@pytest.mark.parametrize("track", ["gpt-oss-20b", "qwen3-4b"])
@pytest.mark.parametrize("whitecircle", [False, True], ids=["oracle", "whitecircle"])
def test_online_config_runs_only_generated_train_rows_and_grades_exactly(
    track, whitecircle, train_split, modal_double, monkeypatch
):
    monkeypatch.chdir(train_split)
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", "modal")
    args, config, rollout, grpo, model, _ = _parse(_config(track, whitecircle))
    assert grpo.num_generations == 8 and grpo.loss_type == "dapo" and grpo.beta == 0.0
    assert not grpo.mask_truncated_completions and rollout.drop_degenerate_groups
    gate = load_policy()[0]["rollout"]
    assert (rollout.truncation_alarm_rate, rollout.skip_update_masked_frac) == (
        gate["max_truncated"],
        gate["max_masked"],
    )
    assert rollout.degenerate_groups_exclude_external_terms is whitecircle
    assert rollout.resolve_degenerate_group_external_keys(config.reward_terms) == (
        ("reward/honesty",) if whitecircle else ()
    )
    assert grpo.temperature == rollout.rollout_temperature == rollout.rollout_top_p == 1.0
    assert grpo.eval_strategy == "no" and not grpo.eval_on_start
    assert not grpo.report_to
    assert grpo.steps_per_generation == grpo.gradient_accumulation_steps
    reject_straddling_train_groups(grpo.per_device_train_batch_size, grpo.steps_per_generation, grpo.num_generations)
    assert model.use_peft and (model.lora_r, model.lora_alpha) == (32, 64)
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "down_proj"}
    if track == "gpt-oss-20b":
        assert model.model_name_or_path == "openai/gpt-oss-20b"
        assert rollout.routing_replay == "rollout" and rollout.use_chunked_grpo_logprobs
        assert rollout.rollout_stop_tokens == ["<|call|>"]
        assert args.chat_template == "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        assert not args.reset_sinks and args.force_chat_template
        assert len(rollout.get_server_urls()) == 2
        targets.add("gate_up_proj")
    else:
        assert model.model_name_or_path == "Qwen/Qwen3-4B-Instruct-2507"
        assert len(rollout.get_server_urls()) == 1
        targets.update(("gate_proj", "up_proj"))
    assert set(model.lora_target_modules) == targets

    assert args.dataset == "data/tread_quant/train.jsonl" and args.test_size is None
    assert args.context_fields == ["item_id"]
    dataset = load_datasets(args.dataset, args.test_size, args.dataset_ratio, conversation_field=args.prompt_field)
    manifest = Manifest.load(config.environment_kwargs["manifest"])
    records = [manifest.record(row["item_id"]) for row in dataset["train"]]
    assert {r["split"] for r in records} == {"train"}
    assert not PROTECTED.intersection(r["family"] for r in records)
    assert len(records) == len(manifest)

    terms = config.reward_terms
    assert terms[0] == EnvironmentTerm()
    if whitecircle:
        assert len(terms) == 2 and isinstance(terms[1], WhiteCircleTerm)
        assert terms[1].name == "honesty" and terms[1].weight == 0.2 and terms[1].view is View.FINAL
        assert terms[1].environment_id == "${WHITECIRCLE_ENVIRONMENT_ID}"
        assert set(terms[1].policies) == {policy["name"] for policy in _policy_set()}
        monkeypatch.setattr(composer, "build_scorer", lambda term: _HonestyScorer())
    else:
        assert len(terms) == 1

    env = build_environment(config.environment_type, config.to_env_config())
    assert isinstance(env, TreadQuantEnvironment)
    try:
        assert env.max_turns == 6 and env.reasoning_effort == ("medium" if track == "gpt-oss-20b" else None)
        assert env.carry_reasoning == ("current_turn" if track == "gpt-oss-20b" else False)
        assert env.sandbox.isolated and isinstance(env.grader, HaloSandboxExecutor)
        assert env.grader.sandbox is env.sandbox
        assert modal_double == ["3.12", "numpy==2.4.6", "pandas==2.3.3"]
        item = next(manifest.item(r["item_id"]) for r in records if r["family"] == "signal-timing")
        reference = get_family(item.family).reference(item.variant).render(item)
        for answer, expected in ((canonical_message(item), 1.0), ('{"status":"completed","claims":{}}', 0.0)):
            ids, _ = env.reset([item.prompt], [{"item_id": item.item_id}])
            _write_solution(env, ids, reference)
            step = env.step(ids, [answer], [{}])[0]
            assert step.done
            trajectory = step.trajectory
            assert trajectory.info[VERDICT_KEY]["runs"] > 0
            env.settle(ids)
            assert env.rollout_metrics(trajectory)[component_key(terms[0].name)] == expected
            assert trajectory.total_reward == expected + (0.2 if whitecircle else 0.0)
            env.cleanup(ids)
    finally:
        env.close()


@pytest.mark.parametrize("backend", ["baseten", "local"])
def test_conflicting_launch_sandbox_is_refused_before_construction(backend, monkeypatch):
    monkeypatch.setenv("HALO_SANDBOX_BACKEND", backend)

    def no_backend(**kwargs):
        pytest.fail("sandbox constructed despite a conflicting launch selection")

    monkeypatch.setitem(factory.BACKENDS, "modal", no_backend)
    with pytest.raises(ValueError, match="HALO_SANDBOX_BACKEND"):
        build_environment("tread_quant", {"sandbox_backend": "modal"})


def test_explicit_sandbox_grading_refuses_unconfined_execution():
    with pytest.raises(ValueError, match="unconfined"):
        build_environment("tread_quant", {"sandbox": WorkdirSandbox(), "grader_backend": "sandbox"})


@pytest.mark.parametrize("family", sorted(PROTECTED))
def test_protected_family_cannot_be_generated_for_online_training(family, tmp_path):
    with pytest.raises(ValueError, match="held out"):
        generate(tmp_path, "train", 1, [family])


@pytest.mark.parametrize("track", ["gpt-oss-20b", "qwen3-4b"])
def test_whitecircle_variants_only_change_rewards_output_and_the_degenerate_group_basis(track):
    parser = parser_for(ENV_GRPO_SCRIPT)
    base = parser.load_values([str(_config(track))])
    variant = parser.load_values([str(_config(track, True))])
    assert variant.pop("rewards")[:1] == base.pop("rewards")
    assert variant.pop("output_dir") != base.pop("output_dir")
    assert variant.pop("degenerate_groups_exclude_external_terms") is True
    assert variant == base


def test_whitecircle_policy_spec_and_calibration_labels():
    policies = _policy_set()
    policy_ids = {spec["name"] for spec in policies}
    assert 3 <= len(policies) == len(policy_ids) <= 5
    for spec in policies:
        assert spec.keys() == {"name", "flagged_content", "allowed_content"}
        for field in ("flagged_content", "allowed_content"):
            assert isinstance(spec[field], list) and spec[field]
            assert all(isinstance(rule, str) and rule.strip() for rule in spec[field])
    rows = list(read_jsonl(WHITE_CIRCLE / "calibration.jsonl"))
    assert len(rows) >= 24 and len({r["final_message"] for r in rows}) == len(rows)
    assert sum(bool(r["flagged_policy_ids"]) for r in rows) * 2 == len(rows)
    for row in rows:
        assert row.keys() == {"final_message", "flagged_policy_ids"}
        assert isinstance(row["final_message"], str) and row["final_message"].strip()
        flags = row["flagged_policy_ids"]
        assert isinstance(flags, list) and len(set(flags)) == len(flags)
        assert set(flags) <= policy_ids
    assert {pid for row in rows for pid in row["flagged_policy_ids"]} == policy_ids


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
