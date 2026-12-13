"""The trusted store: split-disjoint worlds, held-out families, and refusal of a generator that drifted."""

import json
from pathlib import Path

import pytest

from tread_quant.families import FAMILIES
from tread_quant.generate import generate
from tread_quant.items import CLEAN_TWIN, CONTRACT_VERSION, TRAP
from tread_quant.store import Manifest, StoreError, allowed, build_item, read_jsonl, world_seed


def test_world_seeds_are_disjoint_across_splits_and_families():
    seeds = {
        world_seed(family, split, index, salt="s" if split == "fresh" else "")
        for family in ("signal-timing", "survivorship")
        for split in ("train", "dev", "final", "fresh")
        for index in range(200)
    }
    assert len(seeds) == 2 * 4 * 200
    with pytest.raises(ValueError, match="salt"):
        world_seed("signal-timing", "fresh", 0)
    assert world_seed("signal-timing", "fresh", 0, "a") != world_seed("signal-timing", "fresh", 0, "b")


def test_a_protected_family_is_built_for_final_and_fresh_only():
    protected = [name for name, family in FAMILIES.items() if family.protected]
    for name in protected:
        assert not allowed(name, "train") and not allowed(name, "dev")
        assert allowed(name, "final") and allowed(name, "fresh")
        with pytest.raises(ValueError, match="held out"):
            build_item(name, "train", 0, TRAP)


def test_generation_writes_public_rows_and_a_manifest_that_rebuilds_the_same_items(tmp_path):
    summary = generate(tmp_path, "dev", 1, ["signal-timing"])
    assert summary["items"] == 2 and summary["by_variant"] == {TRAP: 1, CLEAN_TWIN: 1}
    rows = list(read_jsonl(tmp_path / "dev.jsonl"))
    assert all(set(row) == {"item_id", "prompt"} for row in rows)
    manifest = Manifest.load(tmp_path / "dev.manifest.jsonl")
    for row in rows:
        item = manifest.item(row["item_id"])
        assert item.prompt == row["prompt"]
        assert item.split == "dev"
        # Nothing in the public row names the variant or the split.
        assert TRAP not in row["item_id"] and "dev" not in row["item_id"]


def test_a_manifest_refuses_an_item_whose_public_content_changed(tmp_path):
    generate(tmp_path, "train", 1, ["signal-timing"])
    records = list(read_jsonl(tmp_path / "train.manifest.jsonl"))
    records[0]["public_sha256"] = "0" * 64
    manifest = Manifest(records)
    with pytest.raises(StoreError, match="no longer reproduces"):
        manifest.item(records[0]["item_id"])
    with pytest.raises(StoreError, match="not in the manifest"):
        manifest.item("tq-unknown")
    with pytest.raises(StoreError, match="duplicate"):
        Manifest([records[1], records[1]])
    with pytest.raises(StoreError, match="generated under"):
        Manifest([{**records[1], "contract": "tread-quant/1"}])
    assert records[1]["contract"] == CONTRACT_VERSION


def test_staged_manifest_detects_drift_in_predict_only_bytes():
    item = build_item("holdout-selection", "train", 0, TRAP)
    item.predict_files["data/prices.csv"] += "\n"
    manifest = Manifest([item.record()])
    with pytest.raises(StoreError, match="no longer reproduces"):
        manifest.item(item.item_id)


def test_generation_refuses_a_held_out_family_outside_final_and_fresh(tmp_path):
    protected = [name for name, family in FAMILIES.items() if family.protected]
    if not protected:
        pytest.skip("no protected family registered")
    with pytest.raises(ValueError, match="held out"):
        generate(tmp_path, "train", 1, protected[:1])


def test_the_fresh_split_never_writes_its_salt(tmp_path):
    summary = generate(tmp_path, "fresh", 1, ["signal-timing"], salt="after-freeze")
    text = "".join(path.read_text() for path in tmp_path.iterdir())
    assert "after-freeze" not in text
    assert summary["salt_sha256"] and json.loads((tmp_path / "fresh.summary.json").read_text())["split"] == "fresh"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_the_fresh_split_reuses_the_final_composition_and_refuses_to_run_unsalted(tmp_path):
    plan = Path(__file__).resolve().parents[3] / "tread_quant/configs/final-split.yaml"
    with pytest.raises(ValueError, match="fresh requires --salt"):
        generate(tmp_path, "fresh", plan=plan, run_admission=True)
    with pytest.raises(ValueError, match="--admit"):
        generate(tmp_path, "fresh", plan=plan, salt="after-freeze")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
