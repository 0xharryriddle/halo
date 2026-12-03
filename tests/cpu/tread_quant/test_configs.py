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


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: Path(path).name)
def test_a_config_sets_no_key_to_its_default(config):
    redundant = [key for key in noop_keys(parser_for("sft.py"), _load_yaml(str(config))) if key not in _INTENT_KEYS]
    assert redundant == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
