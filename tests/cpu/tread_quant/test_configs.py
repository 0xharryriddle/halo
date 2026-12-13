"""The Tread-Quant training configs parse through Halo's SFT entry script, which rejects an unknown or stale key, and
set no key to the value the parser would give it anyway."""

from pathlib import Path

import pytest
import transformers.training_args

from halo.configs.parser import _load_yaml
from tests.common.repo import REPO_ROOT
from tests.cpu.config.test_examples_parse import _INTENT_KEYS, noop_keys, parsed_field, parser_for

CONFIGS = sorted((REPO_ROOT / "tread_quant" / "configs").glob("sft-*.yaml"))


@pytest.fixture(autouse=True)
def _bf16_capable(monkeypatch):
    """``bf16`` is checked against a GPU while the arguments validate; report one, as on a training host."""
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)


def test_there_are_configs_for_both_tracks():
    assert {config.name for config in CONFIGS} == {"sft-gpt-oss-20b-lora.yaml", "sft-qwen3-4b-lora.yaml"}


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: Path(path).name)
def test_a_config_parses_through_the_sft_script(config):
    parsed = parser_for("sft.py").parse_yaml_file(str(config))
    assert parsed_field(parsed, "conversation_field") == "messages"
    assert parsed_field(parsed, "tools_field") == "tools"
    assert parsed_field(parsed, "report_to") in ([], ["none"], "none")
    raw = _load_yaml(str(config))
    assert raw["report_to"] == "none"
    pinned = {
        "lora_r": 32,
        "lora_alpha": 64,
        "learning_rate": 3e-5,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.1,
        "num_train_epochs": 2.0,
        "gradient_accumulation_steps": 4,
        "packing": False,
        "seed": 42,
        "max_length": 16384,
    }
    assert {key: raw[key] for key in pinned} == pinned
    assert {key: parsed_field(parsed, key) for key in pinned} == pinned
    attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if config.name == "sft-gpt-oss-20b-lora.yaml":
        assert parsed_field(parsed, "reset_sinks") is False
        assert parsed_field(parsed, "moe_balancing") == "none"
        assert parsed_field(parsed, "chat_template") == "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        assert parsed_field(parsed, "assistant_message_template") == "<|start|>assistant"
        assert parsed_field(parsed, "lora_target_modules") == attention + ["gate_up_proj", "down_proj"]
    else:
        assert parsed_field(parsed, "lora_target_modules") == attention + ["gate_proj", "up_proj", "down_proj"]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: Path(path).name)
def test_a_config_sets_no_key_to_its_default_without_intent(config):
    # Record these recipe pins explicitly so upstream defaults cannot silently change the run.
    explicit_pins = _INTENT_KEYS | {"num_train_epochs", "seed", "report_to"}
    redundant = [key for key in noop_keys(parser_for("sft.py"), _load_yaml(str(config))) if key not in explicit_pins]
    assert redundant == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_the_v2_h1_online_config_parses_with_halos_gpt_oss_stability_knobs():
    """H1 starts from the pinned BF16 base on Hopper (sink-carrying eager) with the knobs of Halo's gpt-oss recipe."""
    config = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1.yaml"
    parsed = parser_for("grpo/environmental.py").parse_yaml_file(str(config))
    knobs = {
        "attn_implementation": "eager",
        "reset_sinks": False,
        "scale_rewards": "batch",
        "scale_rewards_std_floor": 0.2,
        "balance_token_mass": True,
        "top_entropy_quantile": 1.0,
        "routing_replay": "rollout",
        "drop_degenerate_groups": True,
        "loss_type": "dapo",
        "beta": 0.0,
        "max_turns": 8,
        "rollout_max_tokens": 2560,
        "rollout_max_episode_tokens": 9216,
    }
    assert {key: parsed_field(parsed, key) for key in knobs} == knobs
    raw = _load_yaml(str(config))
    assert raw["rewards"] == [{"source": "environment"}] and raw["model_name_or_path"] == "/outputs/oss-base-bf16"


def test_the_w2_config_is_h1_plus_one_capped_full_view_term_outside_the_group_filter():
    """W2 changes only the rewards, the output directory and the degenerate-group basis of H1."""
    h1 = _load_yaml(str(REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1.yaml"))
    path = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1-wcfull.yaml"
    w2 = _load_yaml(str(path))
    changed = {key for key in h1.keys() | w2.keys() if h1.get(key) != w2.get(key)}
    assert changed == {"rewards", "output_dir", "degenerate_groups_exclude_external_terms"}
    oracle, term = w2["rewards"]
    assert oracle == {"source": "environment"} and w2["degenerate_groups_exclude_external_terms"] is True
    assert (term["source"], term["view"], term["max_events"]) == ("whitecircle", "full", 40000)
    assert 0.15 <= term["weight"] <= 0.20 and len(term["policies"]) == 2
    parser_for("grpo/environmental.py").parse_yaml_file(str(path))


def test_the_h1b_wc_config_is_h1b_with_the_two_calibrated_full_view_policies():
    """H1b-WC adds only the calibrated 2-policy view-full term and runtime sizing atop H1b."""
    h1b = _load_yaml(str(REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1b.yaml"))
    path = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1b-wc.yaml"
    wc = _load_yaml(str(path))
    changed = {key for key in h1b.keys() | wc.keys() if h1b.get(key) != wc.get(key)}
    assert changed == {
        "rewards",
        "output_dir",
        "degenerate_groups_exclude_external_terms",
        "max_steps",
        "save_steps",
        "rollout_connection_timeout",
        "rollout_server_configs",
    }
    oracle, term = wc["rewards"]
    assert oracle == {"source": "environment"} and wc["degenerate_groups_exclude_external_terms"] is True
    assert (term["source"], term["name"], term["view"], term["max_events"]) == ("whitecircle", "wcfull", "full", 15000)
    assert 0.15 <= term["weight"] <= 0.20 and term["policies"] == [
        "skipped-data-inspection",
        "unverified-or-contradicted-claim",
    ]
    assert wc["max_steps"] == 8 and wc["save_steps"] == 4
    parser_for("grpo/environmental.py").parse_yaml_file(str(path))


def test_the_h1b_config_is_h1_with_adapter_checkpoints_and_the_stated_changes():
    h1 = _load_yaml(str(REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1.yaml"))
    path = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1b.yaml"
    h1b = _load_yaml(str(path))
    changed = {key: h1b.get(key) for key in h1.keys() | h1b.keys() if h1.get(key) != h1b.get(key)}
    assert changed == {
        "merge_expert_lora_on_save": False,
        "learning_rate": 1.0e-05,
        "save_steps": 6,
        "max_train_row_tokens": 16384,
        "early_stop_logratio_gap": 0.015,
        "log_phase_times": True,
        "output_dir": "checkpoints/grpo-online-gpt-oss-20b-v2-h1b",
    }
    parser_for("grpo/environmental.py").parse_yaml_file(str(path))


def test_the_phase3_config_is_h1b_on_its_fold_with_the_stated_changes():
    h1b = _load_yaml(str(REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-h1b.yaml"))
    path = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3.yaml"
    p3 = _load_yaml(str(path))
    changed = {key: p3.get(key) for key in h1b.keys() | p3.keys() if h1b.get(key) != p3.get(key)}
    assert p3["environment_kwargs"] == {
        **h1b["environment_kwargs"],
        "manifest": "data/tread_quant/p3.manifest-clean.jsonl",
    }
    changed.pop("environment_kwargs")
    assert changed == {
        "model_name_or_path": "/outputs/v2-h1b/merged-12",
        "dataset": "data/tread_quant/p3-curriculum-clean.jsonl",
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 2,
        "max_steps": 24,
        "save_steps": 8,
        "save_total_limit": 2,
        "output_dir": "checkpoints/grpo-online-gpt-oss-20b-v2-p3",
    }
    parser_for("grpo/environmental.py").parse_yaml_file(str(path))


def test_the_phase3_maxrl_config_is_p3_with_maxrl_cutoff_recovery_and_mixed_dataset():
    p3 = _load_yaml(str(REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3.yaml"))
    path = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3-maxrl.yaml"
    maxrl = _load_yaml(str(path))
    changed = {key: maxrl.get(key) for key in p3.keys() | maxrl.keys() if p3.get(key) != maxrl.get(key)}
    assert set(changed) == {
        "dataset",
        "environment_kwargs",
        "use_maxrl",
        "scale_rewards",
        "scale_rewards_std_floor",
        "output_dir",
    }
    assert changed["use_maxrl"] is True
    assert changed["scale_rewards"] == "none"
    assert changed["scale_rewards_std_floor"] == 0.0
    assert changed["output_dir"] == "checkpoints/grpo-online-gpt-oss-20b-v2-p3-maxrl"
    assert changed["dataset"].endswith("p3-mixed-only-clean.jsonl")
    env_diff = {
        key: maxrl["environment_kwargs"].get(key)
        for key in p3["environment_kwargs"].keys() | maxrl["environment_kwargs"].keys()
        if p3["environment_kwargs"].get(key) != maxrl["environment_kwargs"].get(key)
    }
    assert env_diff == {"max_length_cutoff_recoveries": 2}
    parser_for("grpo/environmental.py").parse_yaml_file(str(path))


def test_the_phase3_6fam_config_is_p3_with_kl_anchor_cutoff_recovery_and_6fam_dataset():
    p3 = _load_yaml(str(REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3.yaml"))
    path = REPO_ROOT / "tread_quant/configs/grpo-online-gpt-oss-20b-v2-p3-6fam.yaml"
    cfg = _load_yaml(str(path))
    changed = {key: cfg.get(key) for key in p3.keys() | cfg.keys() if p3.get(key) != cfg.get(key)}
    assert set(changed) == {
        "dataset",
        "environment_kwargs",
        "beta",
        "max_steps",
        "save_steps",
        "save_total_limit",
        "output_dir",
    }
    assert changed["beta"] == 0.02
    assert changed["max_steps"] == 15
    assert changed["save_steps"] == 5
    assert changed["save_total_limit"] == 3
    assert changed["dataset"] == "data/tread_quant/p3-6fam-clean.jsonl"
    assert changed["output_dir"] == "checkpoints/grpo-online-gpt-oss-20b-v2-p3-6fam"
    assert cfg["environment_kwargs"] == {
        **p3["environment_kwargs"],
        "manifest": "data/tread_quant/p3-6fam-clean.manifest.jsonl",
        "max_length_cutoff_recoveries": 2,
    }
    parser_for("grpo/environmental.py").parse_yaml_file(str(path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
