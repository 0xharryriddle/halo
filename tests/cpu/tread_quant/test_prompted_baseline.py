"""The frozen methodology and the matched inference contract apply to both tracks."""

import hashlib
import json
import re
from pathlib import Path

import pytest

from scripts.tread import eval_matrix
from tread_quant.families import FAMILIES
from tread_quant.generate import generate
from tread_quant.oracles import PROBES
from tread_quant.store import read_jsonl


@pytest.fixture
def build_plan(tmp_path):
    (tmp_path / "dev.jsonl").touch()
    (tmp_path / "dev.manifest.jsonl").touch()

    def build(family="gpt-oss", **kwargs):
        return eval_matrix.build_matrix(
            base_model="org/base",
            trained_model="org/trained",
            family=family,
            dataset=tmp_path / "dev.jsonl",
            manifest=tmp_path / "dev.manifest.jsonl",
            output=tmp_path / family,
            split="dev",
            **kwargs,
        )

    return build


def test_default_methodology_is_frozen_generic_and_byte_identical(build_plan, tmp_path):
    inputs = []
    for family in ("gpt-oss", "qwen"):
        plan = build_plan(family)
        for i, server in enumerate(plan["servers"]):
            for run in server["runs"]:
                argv = run["argv"]
                if i == 1:
                    assert argv[1] == "-c"
                    inputs.append(Path(argv[3]).read_bytes())
                    assert argv[4] == eval_matrix.METHODOLOGY_SHA256
                else:
                    assert argv[1] == eval_matrix.EVAL_SCRIPT
    assert len(inputs) == 6 and all(text == inputs[0] for text in inputs)
    raw = inputs[0]
    assert raw.endswith(b"\n") and b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf")
    assert hashlib.sha256(raw).hexdigest() == eval_matrix.METHODOLOGY_SHA256
    text = raw.decode("utf-8").casefold()
    forbidden = set(FAMILIES) | set(PROBES)
    forbidden.update(check for family in FAMILIES.values() for mutant in family.mutants for check in mutant.caught_by)
    assert not [name for name in forbidden if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text)]
    dev = tmp_path / "generated"
    generate(dev, "dev", 1)
    rows = list(read_jsonl(dev / "dev.jsonl"))
    assert rows
    for row in rows:
        assert row["item_id"] not in text and row["prompt"].casefold().strip() not in text
        # Catch copied paragraphs too, not only an entire item verbatim.
        assert not any(
            line.strip().casefold() in text for line in row["prompt"].splitlines() if len(line.strip()) >= 40
        )


def test_nonfrozen_prompt_requires_an_explicit_recorded_override(build_plan, tmp_path):
    alternate = tmp_path / "alternate.txt"
    alternate.write_text("Choose only from information available before trading.\n")
    with pytest.raises(ValueError, match="--allow-prompt-override"):
        build_plan(prompt=alternate)
    plan = build_plan(prompt=alternate, allow_prompt_override=True)
    assert plan["arms"][1]["prompt_sha256"] == hashlib.sha256(alternate.read_bytes()).hexdigest()
    assert plan["methodology"]["source"] == "explicit_override"
    assert build_plan()["methodology"]["source"] == "frozen_default"


@pytest.mark.parametrize("drift", ["tools", "turns", "turn_tokens", "episode_tokens", "prompt"])
def test_unmatched_contract_is_refused_before_launch(build_plan, monkeypatch, drift):
    plan = build_plan()
    argv = plan["servers"][1]["runs"][0]["argv"]
    if drift == "tools":
        i = argv.index("--env_kwargs") + 1
        argv[i] = json.dumps({**json.loads(argv[i]), "max_tool_calls_per_turn": 2})
    elif drift == "turns":
        argv[argv.index("--max_turns") + 1] = "5"
    elif drift == "turn_tokens":
        argv.extend(["--max_tokens", "128"])
    elif drift == "episode_tokens":
        other = Path(plan["output"]).with_suffix(".yaml")
        other.write_text("rollout_max_episode_tokens: 32\n")
        argv[argv.index("--training_config") + 1] = str(other)
    else:
        argv[4] = "0" * 64

    def forbidden(*_args, **_kwargs):
        pytest.fail("mismatched run reached server preflight or startup")

    monkeypatch.setattr(eval_matrix, "require_halo_vllm", forbidden)
    monkeypatch.setattr(eval_matrix.subprocess, "Popen", forbidden)
    with pytest.raises(ValueError, match="contract|methodology"):
        eval_matrix.run_matrix(plan, startup_timeout=1)
    assert not Path(plan["output"]).exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
