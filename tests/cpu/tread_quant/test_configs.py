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
        "learning_rate": 1e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.05,
        "num_train_epochs": 1.0,
        "seed": 42,
        "max_length": 16384,
    }
    assert {key: raw[key] for key in pinned} == pinned
    assert {key: parsed_field(parsed, key) for key in pinned} == pinned
    attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if config.name == "sft-gpt-oss-20b-lora.yaml":
        assert parsed_field(parsed, "packing") is False
        assert parsed_field(parsed, "reset_sinks") is False
        assert parsed_field(parsed, "moe_balancing") == "none"
        assert parsed_field(parsed, "chat_template") == "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        assert parsed_field(parsed, "assistant_message_template") == "<|start|>assistant"
        assert parsed_field(parsed, "lora_target_modules") == attention + ["gate_up_proj", "down_proj"]
    else:
        assert parsed_field(parsed, "packing") is True
        assert parsed_field(parsed, "lora_target_modules") == attention + ["gate_proj", "up_proj", "down_proj"]


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: Path(path).name)
def test_a_config_sets_no_key_to_its_default_without_intent(config):
    # Record these recipe pins explicitly so upstream defaults cannot silently change the run.
    explicit_pins = _INTENT_KEYS | {"num_train_epochs", "seed", "report_to"}
    redundant = [key for key in noop_keys(parser_for("sft.py"), _load_yaml(str(config))) if key not in explicit_pins]
    assert redundant == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
