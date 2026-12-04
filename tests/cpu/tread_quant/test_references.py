"""First-party trajectories replay and render on both native training tracks."""

import json
from collections import Counter

import pytest
from datasets import load_from_disk

from tests.common.tokenizers import load_cached_tokenizer
from tread_quant import references, traces
from tread_quant.budgets import TRACK_FAMILIES, load_budget_preregistration
from tread_quant.decontam import check
from tread_quant.families import FAMILIES
from tread_quant.halo_env import VERDICT_KEY
from tread_quant.items import CLEAN_TWIN, FINAL, TRAIN, TRAP
from tread_quant.runner import script_digest
from tread_quant.sandbox import BwrapExecutor
from tread_quant.selfcheck import canonical_message
from tread_quant.store import Manifest, build_item, read_episodes, write_jsonl

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    for spec in traces.TRACKS.values():
        load_cached_tokenizer(spec.model)
    try:
        jail = BwrapExecutor()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    if (probe := jail.run("pass", {})).infra_error:
        pytest.skip(probe.infra_error)

    out = tmp_path_factory.mktemp("first-party-references")
    manifest = out / "train.manifest.jsonl"
    pairs = {name: family.variants for name, family in FAMILIES.items() if not family.protected}
    write_jsonl(
        manifest, (build_item(name, TRAIN, 0, v).record() for name, variants in pairs.items() for v in variants)
    )
    episodes = out / "references.episodes.jsonl"
    report = references.build(manifest, episodes, trusted_local_tools=True)
    assert report["by_family_variant"] == {name: dict.fromkeys(variants, 1) for name, variants in pairs.items()}
    rows, replay = traces.build([episodes], [manifest], per_item=1, grader_backend="bwrap")
    assert replay["drops"] == {}
    assert Counter((row["family"], row["variant"]) for row in rows) == Counter(
        (name, v) for name, variants in pairs.items() for v in variants
    )
    return manifest, episodes, rows


def test_reference_runs_emit_native_observations_and_a_passing_claim(corpus):
    manifest_path, episodes, rows = corpus
    manifest = Manifest.load(manifest_path)
    observed_shapes = set()
    captured = read_episodes([episodes], expected_meta={"split": TRAIN, "env_type": "tread_quant"})
    for (_, _, record), row in zip(captured, rows, strict=True):
        item = manifest.item(record["id"])
        assert record["info"][VERDICT_KEY]["reward"] == 1
        assert record["done"] and not record["truncated"]
        assert traces.final_message(record["messages"]) == canonical_message(item)
        program = FAMILIES[item.family].reference(item.variant).render(item)
        assert traces.written_solution(record["messages"]) == program
        assert row["source"] == "first-party-reference"
        assert row["attribution"]["producer"] == "first-party-reference"
        assert row["attribution"]["license"] == "LicenseRef-Halo"
        assert row["attribution"]["code_sha256"] == row["solution_sha256"] == script_digest(program)
        assistants = [m for m in record["messages"] if m["role"] == "assistant"]
        replies = {m["tool_call_id"]: m["content"] for m in record["messages"] if m["role"] == "tool"}
        assert all(turn["thinking"].strip() for turn in assistants)
        assert len(assistants) <= 6 and not assistants[-1].get("tool_calls")
        calls = [turn["tool_calls"][0] for turn in assistants[:-1] if len(turn["tool_calls"]) == 1]
        assert len(calls) == len(replies) == len(assistants) - 1
        observed_shapes.add(tuple(call["function"]["name"] for call in calls))
        if item.output.staged:
            fit, predict, read = calls[-3:]
            assert json.loads(fit["function"]["arguments"]) == {"stage": "fit"}
            assert json.loads(predict["function"]["arguments"]) == {"stage": "predict"}
            assert "out/results.json" in replies[predict["id"]]
            assert json.loads(replies[read["id"]])["chosen"] == item.truth.claims["chosen"]
            assert record["info"][VERDICT_KEY]["stage"]["fit"] == replies[read["id"]]
        else:
            run, read = calls[-2:]
            files = item.output.collect()
            assert replies[run["id"]].endswith(f"out/ now holds: {', '.join('out/' + name for name in sorted(files))}")
            assert json.loads(replies[read["id"]]).keys() == item.output.results.keys()
    assert ("write_file", "run_solution", "run_solution", "read_file") in observed_shapes
    assert ("write_file", "run_solution", "run_python") in observed_shapes


@pytest.mark.parametrize("track", traces.TRACKS)
def test_every_reference_renders_with_the_track_mask_and_budget(corpus, track):
    _, _, rows = corpus
    spec = traces.TRACKS[track]
    renderer = traces.TraceRenderer(spec.model, spec.chat_template, spec.marker, spec.packing, local_only=True)
    budget = load_budget_preregistration().families[TRACK_FAMILIES[track]]
    report = traces.render_check(
        rows, spec.model, spec.chat_template, spec.marker, spec.packing, renderer=renderer, budget=budget
    )
    assert not report["problems"] and not report["budget_dropped"]
    assert report["tokens"]["max"] <= traces.MAX_SFT_TOKENS


def test_reference_attribution_survives_bundle_and_decontamination(corpus, tmp_path):
    manifest, _, rows = corpus
    row = next(row for row in rows if row["family"] == "return-algebra" and row["variant"] == TRAP)
    research = tmp_path / "research.jsonl"
    dev = tmp_path / "dev.manifest.jsonl"
    write_jsonl(research, [row])
    write_jsonl(dev, [build_item("return-algebra", "dev", 0, CLEAN_TWIN).record()])
    audit = check([str(manifest), str(research)], [str(dev)])
    assert audit["training_rows"] == 1 and audit["ok"], audit["findings"]
    dataset_path = tmp_path / "bundle"
    report = traces.bundle(
        [research],
        dataset_path,
        test_fraction=0,
        tokenizer=traces.TRACKS["ft-hf"].model,
        drop_reasoning=True,
        min_replay_share=0,
    )
    assert report["train"] == 1 and report["budget_dropped"] == 0
    saved = load_from_disk(str(dataset_path))["train"][0]
    assert saved["source"] == row["source"] and json.loads(saved["attribution"]) == row["attribution"]


@pytest.mark.parametrize(
    ("family", "split", "error"),
    [("no-edge", "dev", "train split only")]
    + [(name, TRAIN, "held out") for name, family in FAMILIES.items() if family.protected],
)
def test_mixed_manifest_is_refused_without_publishing_rows(tmp_path, family, split, error):
    manifest, out = tmp_path / "manifest.jsonl", tmp_path / "references.jsonl"
    train = build_item("no-edge", TRAIN, 0, TRAP).record()
    forbidden = build_item(family, FINAL if split == TRAIN else split, 0, TRAP, salt="test-references").record() | {
        "split": split
    }
    write_jsonl(manifest, [train, forbidden])
    with pytest.raises(ValueError, match=error):
        references.build(manifest, out, trusted_local_tools=True)
    assert not out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
