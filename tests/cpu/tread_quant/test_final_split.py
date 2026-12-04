"""The locked final composition and deterministic admission backfill."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from tread_quant import generate
from tread_quant.families import FAMILIES
from tread_quant.items import CLEAN_TWIN, TRAIN, TRAP
from tread_quant.store import build_item, read_jsonl, world_seed

PLAN = Path(__file__).resolve().parents[3] / "tread_quant/configs/final-split.yaml"
PLAN_TEST_SALT = "test-final-plan"


def _plan():
    return {
        "max_extra_worlds_per_family": 2,
        "eval-out": {name: 2 for name, family in FAMILIES.items() if family.protected},
        "eval-in": {name: 1 for name, family in FAMILIES.items() if not family.protected},
    }


def _write_plan(tmp_path, plan):
    path = tmp_path / "plan.yaml"
    path.write_text(json.dumps(plan))
    return path


def _run(monkeypatch, plan, out, *extra):
    # Exercise the real plan CLI (no salt override); only its test world builder and admission are replaced.
    def fixture_item(family, split, index, variant, salt):
        assert split == "final" and not salt
        return build_item(family, split, index, variant, salt=PLAN_TEST_SALT)

    monkeypatch.setattr(generate, "build_item", fixture_item)
    monkeypatch.setattr(generate, "_admit", _fixture_admission)
    return generate.main(["--split", "final", "--plan", str(plan), "--admit", "--out", str(out), *extra])


def _fixture_admission(task):
    family, _, index, variant, _, _ = task
    return {"ok": not (family == "corporate-actions" and index == 7 and variant == TRAP)}


def test_locked_composition():
    plan = generate.load_final_split(PLAN)
    assert plan.eval_out == dict.fromkeys(("corporate-actions", "timestamp-alignment", "purged-cross-validation"), 30)
    assert plan.eval_in == dict.fromkeys(
        (
            "holdout-selection",
            "missing-required-data",
            "no-edge",
            "point-in-time-fundamentals",
            "return-algebra",
            "signal-timing",
            "survivorship",
        ),
        9,
    )
    assert plan.max_extra_worlds_per_family > 0


@pytest.mark.parametrize("identical_prompt", [False, True])
def test_pair_dedup_compares_the_task_as_well_as_its_calibration_files(tmp_path, monkeypatch, identical_prompt):
    name = "holdout-selection"
    trap = build_item(name, TRAIN, 0, TRAP)
    twin = build_item(name, TRAIN, 0, CLEAN_TWIN)
    assert trap.files == twin.files and trap.prompt != twin.prompt
    if identical_prompt:
        monkeypatch.setattr(
            generate, "build_item", lambda *args: trap if args[3] == TRAP else replace(twin, prompt=trap.prompt)
        )

    summary = generate.generate(tmp_path, TRAIN, 1, [name])
    rows = list(read_jsonl(tmp_path / "train.manifest.jsonl"))
    if identical_prompt:
        assert not rows and summary["twin_duplicates_trap"] == [f"{name}#0"]
    else:
        assert {row["variant"] for row in rows} == {TRAP, CLEAN_TWIN}
        assert not summary["twin_duplicates_trap"]


def test_plan_backfills_only_rejected_twins_and_publishes_exact_counts(tmp_path, monkeypatch):
    raw = _plan()
    path = _write_plan(tmp_path, raw)
    out = tmp_path / "final"
    assert _run(monkeypatch, path, out, "--start", "7", "--jobs", "2") == 0

    target = raw["eval-in"] | raw["eval-out"]
    summary = json.loads((out / "final.summary.json").read_text())
    assert summary["by_family"] == target
    assert summary["worlds_built"] == sum(target.values()) + 1
    assert summary["dropped"] == ["corporate-actions#7"]
    records = list(read_jsonl(out / "final.manifest.jsonl"))
    assert Counter(row["family"] for row in records) == {name: 2 * pairs for name, pairs in target.items()}
    assert Counter(row["seed"] for row in records if row["family"] == "corporate-actions") == {
        world_seed("corporate-actions", "final", index, PLAN_TEST_SALT): 2 for index in (8, 9)
    }
    assert len(list(read_jsonl(out / "final.jsonl"))) == len(records)
    attempts = list(read_jsonl(out / "final.admission.jsonl"))
    assert len(attempts) == 2 * summary["worlds_built"]
    assert [row["world_index"] for row in attempts if not row["ok"]] == [7]


def test_plan_fails_without_publishing_an_incomplete_final(tmp_path, monkeypatch, capsys):
    plan = _plan()
    plan["max_extra_worlds_per_family"] = 0
    out = tmp_path / "final"
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, _write_plan(tmp_path, plan), out, "--start", "7")
    assert exc.value.code == 2
    assert "corporate-actions: admitted 1/2 pairs after 2 world indices" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"typo": 9}, "unknown keys"),
        ({"max_extra_worlds_per_family": True}, "nonnegative integer"),
        ({"eval-in": {"not-a-family": 1}}, "not-a-family"),
        ({"eval-in": {"corporate-actions": 1}}, "corporate-actions"),
        ({"eval-out": {"signal-timing": 1}}, "signal-timing"),
        ({"eval-out": {}}, "missing keys"),
        (
            {"eval-out": {"corporate-actions": "30", "timestamp-alignment": 30, "purged-cross-validation": 30}},
            "positive integer",
        ),
    ],
)
def test_plan_rejects_invalid_composition(tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        generate.load_final_split(_write_plan(tmp_path, _plan() | change))


def test_plan_rejects_duplicate_keys(tmp_path):
    path = tmp_path / "plan.yaml"
    path.write_text("max_extra_worlds_per_family: 2\nmax_extra_worlds_per_family: 3\n")
    with pytest.raises(ValueError, match="duplicate key"):
        generate.load_final_split(path)


@pytest.mark.parametrize(
    "args",
    [
        ("--split", "dev", "--admit"),
        ("--split", "final"),
        ("--split", "final", "--admit", "--family", "no-edge"),
        ("--split", "final", "--admit", "--salt", PLAN_TEST_SALT),
    ],
)
def test_plan_rejects_overrides_before_building_worlds(tmp_path, args, monkeypatch):
    monkeypatch.setattr(generate, "build_item", lambda *a, **kw: pytest.fail("invalid plan built a world"))
    with pytest.raises(SystemExit) as exc:
        generate.main([*args, "--plan", str(_write_plan(tmp_path, _plan())), "--out", str(tmp_path / "final")])
    assert exc.value.code == 2
    assert not (tmp_path / "final").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
