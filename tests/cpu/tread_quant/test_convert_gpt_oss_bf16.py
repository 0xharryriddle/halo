"""A staged native GPT-OSS snapshot converts and reloads without downloads or GPUs."""

import hashlib
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from transformers import AutoTokenizer, GptOssConfig, GptOssForCausalLM, Mxfp4Config, PreTrainedTokenizerFast
from transformers.integrations.mxfp4 import convert_moe_packed_tensors

from halo.checkpoint.format import SAFETENSORS_INDEX_FILE
from halo.model_loading.lazy_safetensors.conversion import Mxfp4Decode
from scripts.tread import convert_gpt_oss_bf16 as converter
from tests.common.native_mxfp4 import MXFP4_QUANTIZATION_CONFIG

pytestmark = pytest.mark.cpu
_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"


def _checkpoint_tensors(path):
    return {key: tensor for shard in path.glob("*.safetensors") for key, tensor in load_file(shard).items()}


def _file_hashes(path, *, omit=()):
    return {
        file.relative_to(path).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in path.rglob("*")
        if file.is_file() and file.name not in omit
    }


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    source = tmp_path_factory.mktemp("snapshot") / "models--openai--gpt-oss-20b" / "snapshots" / _REVISION
    source.mkdir(parents=True)
    config = GptOssConfig(
        num_hidden_layers=2,
        num_local_experts=3,
        num_experts_per_tok=2,
        vocab_size=48,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        model = GptOssForCausalLM(config).to(torch.bfloat16)
    model.generation_config.save_pretrained(source)
    config_json = config.to_dict() | {"quantization_config": MXFP4_QUANTIZATION_CONFIG}
    (source / "config.json").write_text(json.dumps(config_json), encoding="utf-8")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"<unk>": 0, "hello": 1, "<eos>": 2}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<eos>",
        chat_template={"default": "{{ messages[0].content }}", "other": "{{ messages[-1].content }}"},
    )
    tokenizer.save_pretrained(source)
    (source / "README.md").write_text("Synthetic MXFP4 checkpoint\n", encoding="utf-8")

    generator = torch.Generator().manual_seed(7)
    first, second = {}, {}
    for key, tensor in model.state_dict().items():
        if key.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            experts, width, rows = tensor.shape
            shape = (experts, rows, width // 32)
            first[f"{key}_blocks"] = torch.randint(0, 256, (*shape, 16), dtype=torch.uint8, generator=generator)
            second[f"{key}_scales"] = torch.randint(119, 125, shape, dtype=torch.uint8, generator=generator)
        else:
            if key.endswith((".sinks", ".router.bias", "_proj_bias")):
                tensor = torch.randn(tensor.shape, generator=generator) * 0.02
                tensor.flatten()[0] = -0.0
            (second if key.endswith(".bias") else first)[key] = tensor
    index = {}
    for number, tensors in enumerate((first, second), 1):
        name = f"model-{number:05d}-of-00002.safetensors"
        save_file(tensors, source / name, metadata={"format": "pt"})
        index.update(dict.fromkeys(tensors, name))
    total_size = sum(tensor.nbytes for shard in (first, second) for tensor in shard.values())
    (source / SAFETENSORS_INDEX_FILE).write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": index}), encoding="utf-8"
    )
    return source


def _cli(*args):
    return converter.main([str(arg) for arg in args])


def _convert(snapshot, output, *flags):
    assert _cli("--source", snapshot, "--out", output, *flags) == 0
    return output


def test_packed_experts_match_both_decoders_and_stock_loading(snapshot, tmp_path):
    output = _convert(snapshot, tmp_path / "bf16")
    source_weights = _checkpoint_tensors(snapshot)
    output_weights = _checkpoint_tensors(output)
    expected = {}
    for key, tensor in source_weights.items():
        if key.endswith("_blocks"):
            target = key.removesuffix("_blocks")
            scales = source_weights[f"{target}_scales"]
            halo = Mxfp4Decode((f"{target}_scales",)).combine(tensor, [scales])
            reference = convert_moe_packed_tensors(tensor, scales)
            _assert_same_bits(halo, reference)
            expected[target] = reference
        elif not key.endswith("_scales"):
            expected[key] = tensor
    assert output_weights.keys() == expected.keys()
    for key, tensor in expected.items():
        _assert_same_bits(output_weights[key], tensor)

    config = json.loads((output / "config.json").read_text())
    assert "quantization_config" not in config and config["dtype"] == "bfloat16"
    source_config = json.loads((snapshot / "config.json").read_text())
    source_config.pop("quantization_config")
    assert config == source_config | {"dtype": "bfloat16"}
    model, info = GptOssForCausalLM.from_pretrained(output, local_files_only=True, output_loading_info=True)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not info[key], info
    assert model.dtype == torch.bfloat16 and not hasattr(model.config, "quantization_config")
    reference = GptOssForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, quantization_config=Mxfp4Config(dequantize=True)
    )
    with torch.inference_mode():
        tokens = torch.tensor([[1, 11, 3, 2]])
        _assert_same_bits(model(tokens).logits, reference(tokens).logits)
    tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    assert tokenizer.encode("hello") == [1]
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "hello"


def test_conversion_hashes_are_reproducible_and_cover_files(snapshot, tmp_path):
    a = _convert(snapshot, tmp_path / "a")
    b = _convert(snapshot, tmp_path / "b")
    assert _file_hashes(a) == _file_hashes(b)
    lineage = json.loads((a / "lineage.json").read_text())
    assert lineage["source_repo"] == "openai/gpt-oss-20b"
    assert lineage["source_revision"] == _REVISION and lineage["allow_other_revision"] is False
    assert lineage["source_files"] == _file_hashes(snapshot)
    assert lineage["output_files"] == _file_hashes(a, omit=("lineage.json",))
    assert lineage["tensor_count"] == len(_checkpoint_tensors(a))
    assert lineage["versions"] == {
        name: version(name) for name in ("torch", "transformers", "safetensors", "huggingface-hub")
    }
    assert lineage["converter_sha256"] == hashlib.sha256(Path(converter.__file__).read_bytes()).hexdigest()
    for relative in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]:
        assert lineage["output_files"][relative] == lineage["source_files"][relative]
    assert (a / "additional_chat_templates/other.jinja").read_bytes() == (
        snapshot / "additional_chat_templates/other.jinja"
    ).read_bytes()


def test_sharded_output_loads_with_no_missing_tensors(snapshot, tmp_path, monkeypatch):
    monkeypatch.setattr(converter, "_MAX_SHARD_BYTES", 30_000)
    output = _convert(snapshot, tmp_path / "bf16")
    index = json.loads((output / SAFETENSORS_INDEX_FILE).read_text())
    assert len(set(index["weight_map"].values())) > 1
    for name in set(index["weight_map"].values()):
        with safe_open(output / name, framework="pt") as reader:
            assert reader.offset_keys() == sorted(key for key, shard in index["weight_map"].items() if shard == name)
    _, info = GptOssForCausalLM.from_pretrained(output, local_files_only=True, output_loading_info=True)
    assert not (info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"])


def test_verify_rejects_a_flipped_weight_byte(snapshot, tmp_path, capsys):
    output = _convert(snapshot, tmp_path / "bf16")
    assert _cli("--verify", output) == 0
    weights = next(output.glob("*.safetensors"))
    with weights.open("r+b") as file:
        file.seek(-1, 2)
        last = file.read(1)
        file.seek(-1, 2)
        file.write(bytes([last[0] ^ 1]))
    with pytest.raises(SystemExit) as exc:
        _cli("--verify", output)
    assert exc.value.code != 0
    assert weights.name in capsys.readouterr().err


def test_verify_rejects_an_untracked_output_file(snapshot, tmp_path, capsys):
    output = _convert(snapshot, tmp_path / "bf16")
    (output / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _cli("--verify", output)
    assert exc.value.code != 0
    assert "adapter_config.json" in capsys.readouterr().err


def test_other_revision_requires_an_explicit_receipt_override(snapshot, tmp_path, capsys):
    revision = "1" * 40
    other = tmp_path / "models--openai--gpt-oss-20b" / "snapshots" / revision
    shutil.copytree(snapshot, other)
    output = tmp_path / "bf16"
    with pytest.raises(SystemExit) as exc:
        _cli("--source", other, "--out", output)
    assert exc.value.code != 0
    assert _REVISION in capsys.readouterr().err
    assert not output.exists()
    _convert(other, output, "--allow-other-revision")
    lineage = json.loads((output / "lineage.json").read_text())
    assert lineage["source_revision"] == revision and lineage["allow_other_revision"] is True
    with pytest.raises(SystemExit) as exc:
        _cli("--verify", output)
    assert exc.value.code != 0
    assert "not the pinned" in capsys.readouterr().err


def test_incomplete_packed_pair_is_not_published(snapshot, tmp_path, capsys):
    source = tmp_path / "models--openai--gpt-oss-20b" / "snapshots" / _REVISION
    shutil.copytree(snapshot, source)
    index_path = source / SAFETENSORS_INDEX_FILE
    index = json.loads(index_path.read_text())
    key = "model.layers.0.mlp.experts.down_proj_scales"
    shard = source / index["weight_map"].pop(key)
    tensors = load_file(shard)
    del tensors[key]
    save_file(tensors, shard, metadata={"format": "pt"})
    index_path.write_text(json.dumps(index), encoding="utf-8")
    output = tmp_path / "bf16"
    with pytest.raises(SystemExit) as exc:
        _cli("--source", source, "--out", output)
    assert exc.value.code != 0
    assert key in capsys.readouterr().err
    assert not output.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
