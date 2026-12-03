"""Panel releases pin sources, prompt-only eval rows and disjoint denominators."""

import hashlib
import json
from collections import Counter

import pytest

from tread_quant.general.build import HUB_SOURCES, verify_hub_metadata
from tread_quant.general.items import DATA, load_panel, reject_replay_source


def test_manifest_locks_all_rows_and_the_eval_view_does_not_expose_answers():
    manifest = json.loads((DATA / "manifest.json").read_text())
    total_bytes = 0
    all_ids, all_prompts = set(), set()
    for split, size in (("dev", 24), ("locked", 48)):
        panel = load_panel(split)
        assert Counter(row.stratum for row in panel.values()) == dict.fromkeys(
            ("python", "instruction", "math_knowledge", "tools"), size
        )
        assert Counter(row.component for row in panel.values() if row.component) == {
            "math": size // 2,
            "knowledge": size // 2,
        }
        public = [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text().splitlines()]
        assert public == [{"item_id": row.item_id, "prompt": row.prompt} for row in panel.values()]
        assert all_ids.isdisjoint(panel)
        assert all_prompts.isdisjoint(row.prompt for row in panel.values())
        all_ids.update(panel)
        all_prompts.update(row.prompt for row in panel.values())
    assert len(all_ids) == len(all_prompts) == 288
    for name, entry in manifest["files"].items():
        raw = (DATA / name).read_bytes()
        total_bytes += len(raw)
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert [json.loads(line)["item_id"] for line in raw.splitlines()] == entry["item_ids"]
        assert {"hub_id", "revision", "license", "attribution", "selection_seed"} <= entry.keys()
    assert total_bytes + (DATA / "manifest.json").stat().st_size < 1_000_000


@pytest.mark.parametrize(
    "source",
    [
        "openassistant/OASST1",
        "OpenAssistant/oasst1-english",
        "x/oasst1-en-rlhf",
        "other/hermes-function-calling-v1-sharegpt",
        "OpenAssistant/guanaco",
        "OpenAssistant/oasst_top1_2023-08-25",
    ],
)
def test_replay_source_and_derivative_are_refused(source):
    with pytest.raises(ValueError, match="replay"):
        reject_replay_source(source)


def test_hub_metadata_requires_the_pinned_public_redistributable_source():
    source = HUB_SOURCES["math"]
    meta = {
        "id": source.hub_id,
        "sha": source.revision,
        "gated": False,
        "private": False,
        "cardData": {"license": ["mit"], "source_datasets": ["original"]},
    }
    verify_hub_metadata(source, meta)
    for bad in (
        {"gated": "auto"},
        {"private": True},
        {"sha": "main"},
        {"cardData": {"license": "cc-by-nc-4.0"}},
        {"cardData": {"license": "mit", "source_datasets": ["OpenAssistant/oasst1"]}},
    ):
        with pytest.raises(ValueError):
            verify_hub_metadata(source, meta | bad)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
