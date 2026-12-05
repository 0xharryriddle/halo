"""Optional two-engine publication-clock checks on first-party announcements."""

import json
import os

import pytest

from scripts.tread import vietquant_clock as clock


@pytest.fixture
def source():
    if not (repo := os.environ.get("VIETQUANT_REPO")):
        pytest.skip("set VIETQUANT_REPO to run the optional pinned-source comparison")
    return ["--vietquant-repo", repo]


def test_clocks_at_release_revision_and_old_period(source, capsys):
    assert clock.main(source) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "pass"
    assert report["vietquant_commit"] == "05a6b344942b9420b848ea2fb87d7182b3b95909"
    readings = {(r["case"], r["asset"]): (r["tread"], r["vietquant"]) for r in report["observations"]}
    expected = {
        "before_release": (None, None),
        "at_release": (10, 10),
        "same_instant_offset": (10, 10),
        "after_release": (10, 10),
        "same_period_revision": (11, 11),
        "new_period": (20, 20),
        "old_period_restatement": (12, 20),
    }
    for case, pair in expected.items():
        assert readings[case, "TOY0"] == pair
        assert readings[case, "TOY1"] == (
            (None, None) if case in ("before_release", "at_release", "same_instant_offset") else (0, 0)
        )
        assert readings[case, "TOY2"] == (None, None)
    differences = [(r["case"], r["asset"], r["status"]) for r in report["observations"] if r["status"] != "agree"]
    assert differences == [("old_period_restatement", "TOY0", "expected_difference")]


def test_unexpected_disagreement_and_shared_wrong_value_fail(source, monkeypatch, capsys):
    # Change one formerly agreeing cell, the intentional difference, and a value both engines agree on.
    extra = (
        "TOY0,surprise,2023-12-31,99,2024-04-22T12:00:00.500001Z,extra-old\n"
        "TOY2,surprise,2024-03-31,7,2024-04-22T12:00:00Z,extra-visible\n"
        "TOY0,surprise,2024-06-30,27,2024-07-23T11:59:59.999999Z,extra-new\n"
    )
    monkeypatch.setattr(clock, "TAPE", clock.TAPE + extra)
    assert clock.main(source) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "fail"
    unexpected = {
        (r["case"], r["asset"]): (r["tread"], r["vietquant"])
        for r in report["observations"]
        if r["status"] == "unexpected"
    }
    assert unexpected["after_release", "TOY0"] == (99, 10)
    assert unexpected["before_release", "TOY2"] == (7, 7)
    assert unexpected["old_period_restatement", "TOY0"] == (12, 27)


def test_absent_source_never_falls_back(tmp_path, capsys):
    assert clock.main(["--vietquant-repo", str(tmp_path / "missing")]) == 2
    assert clock.VIETQUANT_COMMIT in capsys.readouterr().err


def test_usable_source_cannot_substitute_head_for_unavailable_pin(source, monkeypatch, capsys):
    monkeypatch.setattr(clock, "VIETQUANT_COMMIT", "0" * 40)
    assert clock.main(source) == 2
    assert clock.VIETQUANT_COMMIT in capsys.readouterr().err


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
