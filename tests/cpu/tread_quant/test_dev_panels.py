"""Preregistered dev panels fill exact admitted-pair quotas within reserved indices."""

import hashlib
import json
from collections import Counter

import pytest
from ruamel.yaml import YAML

from tests.common.repo import REPO_ROOT
from tread_quant import generate
from tread_quant.families import FAMILIES
from tread_quant.items import CLEAN_TWIN, DEV
from tread_quant.store import build_item, read_jsonl, world_seed

CONFIG = REPO_ROOT / "tread_quant/configs"
TEST_SALT = "test-dev-plan"


def _panel(start=7, extra=1):
    targets = {name: 1 for name, family in FAMILIES.items() if not family.protected}
    targets["no-edge"] = 2
    return {"start": start, "targets": targets, "max_extra_worlds_per_family": extra}


def _write_plan(tmp_path, monkeypatch, **panels):
    path = tmp_path / "panels.yaml"
    plan = json.dumps(panels).encode()
    path.write_bytes(plan)
    amendment = tmp_path / "amendment.yaml"
    amendment.write_text(json.dumps({"version": 1, "dev_panels_sha256": hashlib.sha256(plan).hexdigest()}))
    monkeypatch.setattr(generate, "DEV_PANEL_AMENDMENT", amendment)
    return path


def _run(path, out, *extra):
    return generate.main(["--split", DEV, "--plan", str(path), "--panel", "toy", "--admit", "--out", str(out), *extra])


def _fixture_admission(task):
    family, split, index, variant, salt, _ = task
    assert split == DEV and not salt
    return {"ok": not (family == "no-edge" and index == 7 and variant == CLEAN_TWIN)}


@pytest.fixture
def toy_worlds(monkeypatch):
    def fixture_item(family, split, index, variant, salt):
        assert split == DEV and not salt
        return build_item(family, split, index, variant, salt=TEST_SALT)

    monkeypatch.setattr(generate, "build_item", fixture_item)
    monkeypatch.setattr(generate, "_admit", _fixture_admission)


def test_dev_plan_backfills_to_exact_targets_through_last_reserved_index(tmp_path, monkeypatch, toy_worlds):
    plan = _panel()
    out = tmp_path / "dev"
    assert _run(_write_plan(tmp_path, monkeypatch, toy=plan), out, "--start", "7") == 0

    targets = plan["targets"]
    summary = json.loads((out / "dev.summary.json").read_text())
    assert summary["by_family"] == targets
    assert summary["dropped"] == ["no-edge#7"]
    attempts = list(read_jsonl(out / "dev.admission.jsonl"))
    assert Counter(row["world_index"] for row in attempts) == {7: 14, 8: 2, 9: 2}
    records = list(read_jsonl(out / "dev.manifest.jsonl"))
    assert Counter(row["family"] for row in records) == {name: 2 * pairs for name, pairs in targets.items()}
    assert Counter(row["seed"] for row in records if row["family"] == "no-edge") == {
        world_seed("no-edge", DEV, index, TEST_SALT): 2 for index in (8, 9)
    }
    assert {row["item_id"] for row in read_jsonl(out / "dev.jsonl")} == {row["item_id"] for row in records}


def test_dev_plan_stops_at_the_cap_without_publishing_a_short_panel(tmp_path, monkeypatch, toy_worlds, capsys):
    out = tmp_path / "dev"
    with pytest.raises(SystemExit) as exc:
        _run(_write_plan(tmp_path, monkeypatch, toy=_panel(extra=0)), out)
    assert exc.value.code == 2
    assert "no-edge: admitted 1/2 pairs after 2 world indices" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("case", ["protected", "shifted-start", "overlap"])
def test_dev_plan_rejects_inputs_that_break_the_panel_reservation(tmp_path, monkeypatch, capsys, case):
    monkeypatch.setattr(generate, "build_item", lambda *args: pytest.fail("invalid plan built a world"))
    plan = _panel()
    panels = {"toy": plan}
    args = ()
    if case == "protected":
        plan["targets"]["corporate-actions"] = 1
        error = "corporate-actions"
    elif case == "shifted-start":
        args = ("--start", "8")
        error = "--start"
    else:
        panels["overlap"] = _panel(start=9)
        error = "overlap"
    out = tmp_path / "dev"
    with pytest.raises(SystemExit) as exc:
        _run(_write_plan(tmp_path, monkeypatch, **panels), out, *args)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err.split("error:")[-1]
    assert not out.exists()


def test_dev_plan_rejects_bytes_different_from_the_amendment(tmp_path):
    plan = tmp_path / "renamed.yaml"
    plan.write_bytes((CONFIG / "dev-panels.yaml").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match the preregistered dev panels"):
        generate.load_dev_panels(plan)


def test_preregistered_dev_panels_fit_gates_and_reserve_backfill_ranges():
    policy = YAML(typ="safe").load(CONFIG / "gates-preregistration.yaml")
    panels = generate.load_dev_panels(CONFIG / "dev-panels.yaml")
    sizes = {
        "headroom": 56,
        "warm-start": policy["warm_start"]["pairs"],
        "exploration": 48,
        "promotion-confirmation": policy["promotion"]["confirmation_pairs"],
        "round-two-confirmation": policy["promotion"]["confirmation_pairs"],
        "merge-screen": policy["merge"]["screen_pairs"],
        "merge-confirmation": policy["merge"]["confirmation_pairs"],
    }
    assert list(panels) == list(sizes)
    families = sorted(name for name, family in FAMILIES.items() if not family.protected)
    start = 0
    for name, size in sizes.items():
        panel = panels[name]
        per_family, remainder = divmod(size, len(families))
        assert panel.targets == {family: per_family + (i < remainder) for i, family in enumerate(families)}
        assert panel.start == start
        start += max(panel.targets.values()) + panel.max_extra_worlds_per_family


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
