"""The fresh bundle filter drops whole pairs and fails closed on a stale findings file."""

import json
from pathlib import Path

import pytest

from tread_quant.fresh_filter import main


def _bundle(root: Path) -> Path:
    bundle = root / "bundle"
    bundle.mkdir()
    manifest = [
        {"item_id": "a1", "pair_id": "p1", "variant": "trap", "family": "f"},
        {"item_id": "a2", "pair_id": "p1", "variant": "clean_twin", "family": "f"},
        {"item_id": "b1", "pair_id": "p2", "variant": "trap", "family": "g"},
        {"item_id": "b2", "pair_id": "p2", "variant": "clean_twin", "family": "g"},
    ]
    (bundle / "fresh.jsonl").write_text(
        "".join(json.dumps({"item_id": r["item_id"], "prompt": "x"}) + "\n" for r in manifest)
    )
    (bundle / "fresh.manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in manifest))
    return bundle


def _findings(root: Path, name: str, *entries: dict) -> Path:
    path = root / name
    path.write_text(json.dumps({"findings": list(entries)}))
    return path


def test_apply_drops_the_whole_pair(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    findings = _findings(tmp_path, "gate.json", {"eval": "a1", "kind": "reference_exact", "train": "t"})
    assert main(["--bundle", str(bundle), "--findings", str(findings), "--apply"]) == 0
    report = json.loads((bundle / "fresh.filter.json").read_text())
    assert report["dropped_pairs"] == ["p1"] and report["kept_pairs"] == 1 and report["kept_items"] == 2
    assert report["by_family_items"] == {"g": 2}
    assert [json.loads(line)["item_id"] for line in (bundle / "fresh.jsonl").read_text().splitlines()] == ["b1", "b2"]
    assert (bundle / "fresh.manifest.jsonl.pre-filter").exists()


def test_allowed_kinds_do_not_drop(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    findings = _findings(tmp_path, "gate.json", {"eval": "a1", "kind": "private_truth", "train": "t"})
    assert main(["--bundle", str(bundle), "--findings", str(findings), "--apply"]) == 0
    report = json.loads((bundle / "fresh.filter.json").read_text())
    assert report["applied"] is False and report["kept_items"] == 4
    assert len((bundle / "fresh.jsonl").read_text().splitlines()) == 4


def test_stale_findings_and_second_apply_fail_closed(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    first = _findings(tmp_path, "gate.json", {"eval": "a1", "kind": "varying_prompt_exact", "train": "t"})
    main(["--bundle", str(bundle), "--findings", str(first), "--apply"])
    with pytest.raises(ValueError, match="not in the bundle"):
        main(["--bundle", str(bundle), "--findings", str(first), "--apply"])
    second = _findings(tmp_path, "gate2.json", {"eval": "b1", "kind": "reference_exact", "train": "t"})
    with pytest.raises(ValueError, match="already filtered"):
        main(["--bundle", str(bundle), "--findings", str(second), "--apply"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
