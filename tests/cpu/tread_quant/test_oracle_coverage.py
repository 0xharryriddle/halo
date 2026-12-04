"""Ensure the machine-readable receipt distinguishes executed evidence from a coverage gap."""

import json
import sys

import pytest

from tread_quant.coverage import main
from tread_quant.items import CLEAN_TWIN, TRAP

pytestmark = pytest.mark.cpu


def test_coverage_reports_scoped_boundaries_and_benign_replays(tmp_path, monkeypatch):
    output = tmp_path / "coverage.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coverage",
            "--out",
            str(output),
            "--family",
            "timestamp-alignment",
            "--family",
            "return-algebra",
            "--seed",
            "4",
        ],
    )
    main()
    receipt = json.loads(output.read_text())
    assert receipt["summary"]["reference_passes"] == 4
    assert receipt["summary"]["redraws"] == receipt["summary"]["reconciled_redraws"] == 8
    rows = {(row["family"], row["variant"]): row for row in receipt["rows"]}
    raw = rows["timestamp-alignment", TRAP]
    assert raw["reference_grade"]["witness_status"] == "not-witnessed"
    assert raw["benign_edits_tested"] == {
        "csv-quoting": True,
        "unordered-rows": True,
        "equivalent-offset": True,
        "irrelevant-column": True,
    }
    assert {"close minus 1 microsecond", "exact close", "close plus 1 microsecond", "last-consuming-close"} <= set(
        raw["boundary_cases_tested"]
    )
    assert "data/observations.csv:topology" in raw["channels_intervened"]
    aligned = rows["timestamp-alignment", CLEAN_TWIN]
    assert aligned["benign_edits_tested"]["equivalent-offset"]
    assert "data/aligned_values.csv:times" in aligned["channels_intervened"]
    assert "close plus 1 microsecond" not in aligned["boundary_cases_tested"]
    for variant in (TRAP, CLEAN_TWIN):
        batch = rows["return-algebra", variant]
        assert batch["future_applicability"] != "applicable"
        assert not batch["cuts"] and not batch["channels_intervened"]
        assert batch["benign_edits_tested"] == {"csv-quoting": True}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
