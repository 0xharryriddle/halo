import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GptOssConfig, GptOssForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from halo.checkpoint.reading import iter_checkpoint_tensors
from scripts.tread.weight_space_merge import _same_path, materialize, select_alpha
from tests.common.models import TINY_GPTOSS_CONFIG, TINY_QWEN3_CONFIG


@pytest.fixture(scope="module", params=["gpt_oss", "qwen3"])
def materialized(tmp_path_factory, request):
    root = tmp_path_factory.mktemp(request.param)
    if request.param == "gpt_oss":
        model_cls, config_cls, knobs = GptOssForCausalLM, GptOssConfig, TINY_GPTOSS_CONFIG
        overrides = {"layer_types": ["full_attention"], "num_local_experts": 2}
    else:
        model_cls, config_cls, knobs = Qwen3ForCausalLM, Qwen3Config, TINY_QWEN3_CONFIG
        overrides = {"tie_word_embeddings": True}
    config = config_cls(**{**knobs, "num_hidden_layers": 1, "vocab_size": 64, **overrides})
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    dirs = [root / "base", root / "candidate"]
    generator = torch.Generator().manual_seed(187)
    for path in dirs:
        model = model_cls(config)
        with torch.no_grad():
            for param in model.parameters():
                param.copy_(torch.rand(param.shape, generator=generator) * 0.5 - 0.25)
        model.to(torch.bfloat16).save_pretrained(path)
        tokenizer.save_pretrained(path)
    out = root / "blends"
    record = materialize(*dirs, out)
    return dirs, out, model_cls, record


def test_materialized_checkpoint_reloads_and_preserves_weights(materialized):
    (base, candidate), out, model_cls, report = materialized
    assert [entry["alpha"] for entry in report["blends"]] == [0.85, 0.7, 0.5]
    assert report["selected_alpha"] is None
    assert {entry["alpha"] for entry in report["endpoints"]} == {0.0, 1.0}
    assert all(entry["files_sha256"] for entry in [*report["endpoints"], *report["blends"]])
    base_weights = dict(iter_checkpoint_tensors(str(base)))
    candidate_weights = dict(iter_checkpoint_tensors(str(candidate)))
    half = out / "alpha-0.5"
    merged = dict(iter_checkpoint_tensors(str(half)))
    assert merged.keys() == base_weights.keys() == candidate_weights.keys()
    for key, weight in merged.items():
        reference = (base_weights[key].double() + candidate_weights[key].double()) * 0.5
        torch.testing.assert_close(weight, reference.to(torch.bfloat16), rtol=0, atol=0, msg=key)
    reloaded = model_cls.from_pretrained(half, local_files_only=True)
    if model_cls is GptOssForCausalLM:
        for key in ("model.layers.0.self_attn.sinks", "model.layers.0.mlp.experts.gate_up_proj"):
            torch.testing.assert_close(reloaded.state_dict()[key], merged[key], rtol=0, atol=0)
    else:
        assert reloaded.lm_head.weight is reloaded.model.embed_tokens.weight


def test_blends_keep_the_served_mount_path_and_the_retention_check_resolves_mounts(materialized, tmp_path):
    (base, candidate), _, _, _ = materialized
    mount = tmp_path / "mount"
    mount.symlink_to(base.parent)  # a volume mounted under /outputs that resolves elsewhere
    record = materialize(mount / "base", mount / "candidate", mount / "served")
    assert [b["path"] for b in record["blends"]][0] == str(mount / "served" / "alpha-0.85")
    models = {"baseline": str(mount / "base"), "candidate": str(mount / "candidate")}
    assert all(_same_path(models[k], p) for k, p in (("baseline", base), ("candidate", candidate)))
    assert not _same_path(models["baseline"], candidate) and not _same_path(None, base)


def test_merge_blocks_shape_or_dtype_drift(materialized, tmp_path):
    (base, candidate), _, _, _ = materialized
    bad = tmp_path / "bad"
    bad.mkdir()
    for path in candidate.iterdir():
        if path.name.endswith(".safetensors"):
            state = load_file(path)
            first = next(iter(state))
            state[first] = state[first].float()
            save_file(state, bad / path.name)
        elif path.is_file():
            (bad / path.name).write_bytes(path.read_bytes())
    out = tmp_path / "refused"
    with pytest.raises(ValueError, match="keys, shapes or dtypes|BF16"):
        materialize(base, bad, out)


def _gate(path, model, verdict, pairs, run):
    path.write_text(
        json.dumps(
            {
                "schema": "tread-gate-decision/1",
                "gate": "merge-screen",
                "track": run["track"],
                "preregistration_sha256": run["preregistration_sha256"],
                "verdict": verdict,
                "metrics": {
                    "candidate": str(model),
                    "pairs": pairs,
                    "manifest_sha256": str(pairs),
                    "screen_manifest_sha256": "24" if pairs == 48 else None,
                },
            }
        )
    )
    return path


def test_alpha_selection_holds_and_records_only_confirmed_largest_passing_blend(materialized, tmp_path):
    _, out, _, original = materialized
    ledger = tmp_path / "run.json"
    ledger.write_text(json.dumps(original))
    screens = [
        _gate(tmp_path / f"screen-{alpha}.json", out / f"alpha-{alpha}", verdict, 24, original)
        for alpha, verdict in ((0.85, "block"), (0.7, "pass"), (0.5, "pass"))
    ]
    assert select_alpha(ledger, screens[:2], None)["selected_alpha"] is None
    wrong = _gate(tmp_path / "wrong.json", out / "alpha-0.5", "pass", 48, original)
    with pytest.raises(ValueError, match="selected alpha"):
        select_alpha(ledger, screens, wrong)
    confirmed = _gate(tmp_path / "confirmation.json", out / "alpha-0.7", "pass", 48, original)
    assert select_alpha(ledger, screens, confirmed)["selected_alpha"] == 0.7
    assert json.loads(ledger.read_text())["selected_alpha"] == 0.7


def test_reinforcement_blend_cannot_skip_promotion(materialized, tmp_path):
    _, out, _, original = materialized
    ledger = tmp_path / "run.json"
    ledger.write_text(json.dumps({**original, "source_stage": "reinforcement"}))
    first = out / "alpha-0.85"
    screen = _gate(tmp_path / "screen.json", first, "pass", 24, original)
    confirm = _gate(tmp_path / "confirm.json", first, "pass", 48, original)
    with pytest.raises(ValueError, match="passing promotion receipt"):
        select_alpha(ledger, [screen], confirm)
    assert json.loads(ledger.read_text())["selected_alpha"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
