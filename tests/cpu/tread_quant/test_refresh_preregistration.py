"""The refresh admits only a balanced, attempt-bounded set of verified train lineages."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML

from tests.common.repo import REPO_ROOT
from tests.cpu.tread_quant.test_runbook_entry_points import _episode, _refresh_args
from tests.cpu.tread_quant.test_traces import qwen_tokenizer_dir  # noqa: F401
from tread_quant import traces
from tread_quant.families import FAMILIES
from tread_quant.generate import generate
from tread_quant.oracles import Grade, Probe
from tread_quant.runner import script_digest
from tread_quant.store import Manifest, read_jsonl, write_jsonl

PREREGISTRATION = REPO_ROOT / "tread_quant/configs/refresh-preregistration.yaml"


def test_preregistered_floors_follow_the_train_design():
    runbook = (REPO_ROOT / "tread_quant/RUNBOOK.md").read_text()
    design = re.search(r"tread_quant\.generate --split train --pairs (\d+)", runbook)
    collection = next(line for line in runbook.splitlines() if '--save_trajectories "$TRAIN_TRAJECTORY"' in line)
    cap = re.search(r"--num_samples (\d+)", collection)
    assert design and cap
    pairs, attempts = int(design[1]), int(cap[1])
    raw = YAML(typ="safe").load(PREREGISTRATION)
    assert raw["version"] == 1
    assert raw["max_attempts_per_item"] == attempts == 8
    assert raw["max_kept_per_lineage"] == 1
    assert raw["floors"] == {
        name: {variant: -(-pairs // (5 * len(family.variants))) for variant in family.variants}
        for name, family in FAMILIES.items()
        if not family.protected
    }


@pytest.fixture(scope="module")
def train_worlds(tmp_path_factory):
    root = tmp_path_factory.mktemp("refresh-worlds")
    holdout = "holdout-selection"
    generate(root, "train", 8, [name for name, family in FAMILIES.items() if not family.protected and name != holdout])
    # Some holdout twins ship the trap's files and generation drops the entire world.
    generate(root / "holdout", "train", 16, [holdout])
    sources = (root / "train.manifest.jsonl", root / "holdout/train.manifest.jsonl")
    manifest = Manifest.load(*sources)
    worlds = defaultdict(dict)
    records = []
    for record in manifest.records():
        pairs = worlds[record["family"]]
        if len(pairs) == 8 and record["pair_id"] not in pairs:
            continue
        records.append(record)
        item = manifest.item(record["item_id"])
        pairs.setdefault(item.pair_id, {})[item.variant] = item
    path = root / "fixture.manifest.jsonl"
    write_jsonl(path, records)
    return path, {family: list(pairs.values()) for family, pairs in worlds.items()}


@pytest.fixture
def run_refresh(tmp_path, monkeypatch, train_worlds, qwen_tokenizer_dir):  # noqa: F811
    manifest, worlds = train_worlds
    out, report = tmp_path / "sft.jsonl", tmp_path / "report.json"
    monkeypatch.setattr(traces, "build_executor", lambda *a: SimpleNamespace(confined=True))
    monkeypatch.setattr(
        traces,
        "grade",
        lambda grader, script, item, family, **kwargs: Grade(
            item.item_id, script_digest(script), {"contract": Probe("pass"), "claim": Probe("pass")}
        ),
    )

    def run(episodes, *, expected_exit=0, manifest_path=manifest, extra=()):
        path = tmp_path / "rollouts.jsonl"
        write_jsonl(path, [{"type": "meta", "split": "train"}, *episodes])
        args = _refresh_args(path, manifest_path, qwen_tokenizer_dir, out, report)
        if expected_exit:
            with pytest.raises(SystemExit, match=str(expected_exit)):
                traces.main([*args, *extra])
        else:
            assert traces.main([*args, *extra]) == 0
        return out, report

    return run, worlds


def _positives(worlds, *, one_short=False):
    for family, pairs in worlds.items():
        for pair in pairs:
            yield _episode(pair["trap"])
        for pair in pairs[: 3 if one_short and family == "signal-timing" else 4]:
            yield _episode(pair["clean_twin"])


def test_refresh_meets_floors_with_at_most_one_row_per_world(run_refresh):
    run, worlds = run_refresh
    positive = worlds["signal-timing"][0]["trap"]
    episodes = [*_positives(worlds), _episode(positive), *(_episode(positive, 0) for _ in range(6))]
    out, report = run(episodes)
    rows = list(read_jsonl(out))
    data = json.loads(report.read_text())
    item_to_pair = {
        item.item_id: item.pair_id for pairs in worlds.values() for pair in pairs for item in pair.values()
    }
    assert len(rows) == len({item_to_pair[row["item_id"]] for row in rows}) == 56
    assert Counter((row["family"], row["variant"]) for row in rows) == {
        (family, variant): 4 for family in worlds for variant in ("trap", "clean_twin")
    }
    assert data["verdict"] == "refresh" and data["shortfalls"] == []
    assert data["episodes_read"] == 91
    assert data["rows_kept_before_lineage_bound"] == 84
    assert data["rows_kept_after_lineage_bound"] == data["rows_kept"] == 56
    assert data["drops"] == {
        "connected lineage cap reached": 28,
        "duplicate solution or per-item cap reached": 1,
        "verdict reward 0": 6,
    }
    assert data["unique_positives"]["signal-timing"]["clean_twin"] == {"count": 4, "floor": 4}


def test_lineages_link_transitively_through_manifest_items_without_rollouts(run_refresh, tmp_path):
    run, worlds = run_refresh
    candidates = [pair["trap"] for pair in worlds["signal-timing"][:2]]
    bridge = worlds["signal-timing"][2]["clean_twin"]
    linked_files = {
        f"data/alias_{i}.csv": next(iter(item.record()["files_sha256"].values())) for i, item in enumerate(candidates)
    }
    manifest = tmp_path / "linked.jsonl"
    write_jsonl(
        manifest,
        (
            {**item.record(), "files_sha256": linked_files} if item is bridge else item.record()
            for pairs in worlds.values()
            for pair in pairs
            for item in pair.values()
        ),
    )
    out, report = run([_episode(item) for item in candidates], expected_exit=2, manifest_path=manifest)
    assert not out.exists()
    data = json.loads(report.read_text())
    assert data["rows_kept_before_lineage_bound"] == 2
    assert data["rows_kept_after_lineage_bound"] == 1
    assert data["drops"] == {"connected lineage cap reached": 1}


def test_one_family_short_skips_without_writing_rows(run_refresh):
    run, worlds = run_refresh
    out, report = run(_positives(worlds, one_short=True), expected_exit=2)
    assert not out.exists()
    data = json.loads(report.read_text())
    assert data["verdict"] == "skip" and data["rows_kept"] == 0
    assert data["shortfalls"] == [{"family": "signal-timing", "variant": "clean_twin", "count": 3, "floor": 4}]


def test_failed_attempts_across_files_count_toward_the_cap(run_refresh, tmp_path):
    run, worlds = run_refresh
    item = worlds["signal-timing"][0]["trap"]
    overflow = tmp_path / "overflow.jsonl"
    write_jsonl(overflow, [_episode(item, 0) for _ in range(8)])
    out, report = run(
        _positives(worlds), expected_exit=2, extra=["--trajectories", str(overflow), str(tmp_path / "rollouts.jsonl")]
    )
    assert not out.exists()
    data = json.loads(report.read_text())
    assert data["verdict"] == "skip"
    assert data["attempt_cap_violations"] == {item.item_id: 9}
    assert data["drops"]["attempt cap exceeded for train item"] == 9
    assert data["shortfalls"] == []  # The over-cap trap has a passing twin on the same lineage.


def test_family_missing_from_train_manifest_is_an_error(run_refresh, tmp_path, capsys):
    run, worlds = run_refresh
    manifest = tmp_path / "incomplete.jsonl"
    write_jsonl(manifest, [item.record() for pair in worlds["signal-timing"] for item in pair.values()])
    out, report = run([], expected_exit=2, manifest_path=manifest)
    assert not out.exists() and not report.exists()
    assert "no eligible train items" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("version: 1", "version: 2", "version"),
        ("version: 1", "version: true", "version"),
        ("version: 1", "version: 1\nunknown: 1", "unknown"),
        ("version: 1", "version: 1\nversion: 1", "preregistration YAML"),
        ("max_attempts_per_item: 8", "max_attempts_per_item: 0", "positive integer"),
        ("max_kept_per_lineage: 1", "max_kept_per_lineage: 2", "must be 1"),
        ("  holdout-selection:", "  corporate-actions:", "families"),
        ("    clean_twin: 4", "    extra: 4", "variants"),
        ("    clean_twin: 4", "    clean_twin: '4'", "positive integer"),
    ],
)
def test_malformed_preregistration_is_refused(tmp_path: Path, old, new, error):
    path = tmp_path / "bad.yaml"
    path.write_text(PREREGISTRATION.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=error):
        traces.load_refresh_preregistration(path)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
