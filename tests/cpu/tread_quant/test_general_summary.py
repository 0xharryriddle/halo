"""Paired caps require full valid coverage of the frozen panel."""

import json
from pathlib import Path

import pytest

from tread_quant.general.items import DEFAULT_SEED, load_panel, panel_digest
from tread_quant.general.summary import main, summarize


def _trajectories(tmp_path, model, *, losses=None, invalid=None, missing=False, critical=False, temperature=0.0):
    rows = load_panel("dev")
    losses = dict(losses or {})
    lines = [
        {
            "type": "meta",
            "model": model,
            "env_type": "tread_general",
            "split": "dev",
            "num_samples": 1,
            "env_kwargs": {"panel_set": "dev", "seed": DEFAULT_SEED},
            "max_turns": 10,
            "rollout": {"model_name": model, "temperature": temperature, "max_tokens": 8192, "top_p": 1.0},
        }
    ]
    for index, item in enumerate(rows.values()):
        if missing and index == 0:
            continue
        is_invalid = invalid == index
        loss = losses.get(item.stratum, 0) > 0
        if loss:
            losses[item.stratum] -= 1
        verdict = {
            "item_id": item.item_id,
            "set": "dev",
            "seed": DEFAULT_SEED,
            "panel_sha256": panel_digest(),
            "score": None if is_invalid else int(not loss and not (critical and index == 0)),
            "critical": "protocol" if critical and index == 0 else None,
            "infra_error": "offline" if is_invalid else None,
            "details": {},
        }
        lines.append(
            {
                "type": "episode",
                "id": item.item_id,
                "sample_index": 0,
                "generation_error": None,
                "info": {"tread_general_verdict": verdict, "episode_invalid": is_invalid},
            }
        )
    path = tmp_path / f"{model}.jsonl"
    path.write_text("\n".join(map(json.dumps, lines)) + "\n")
    return path


@pytest.mark.parametrize(
    ("losses", "verdict", "breaches"),
    [
        ({}, "pass", []),
        ({"python": 2}, "block", ["python"]),
        (dict.fromkeys(("python", "instruction", "math_knowledge", "tools"), 1), "block", ["macro"]),
    ],
)
def test_matched_per_item_caps_and_macro_equal_weight(tmp_path, losses, verdict, breaches):
    base, candidate = _trajectories(tmp_path, "base"), _trajectories(tmp_path, "candidate", losses=losses)
    result, diagnostics = summarize("dev", [DEFAULT_SEED], [base], [candidate], draws=300)
    assert result["caps"]["verdict"] == verdict and result["caps"]["breached"] == breaches
    pairs = {row["stratum"]: row for row in result["paired"]}
    macro = pairs["macro"]
    assert macro["n_items"] == 96 and macro["diff_pp"] == pytest.approx(-100 * sum(losses.values()) / 96)
    assert macro["ci_lo_pp"] <= macro["diff_pp"] <= macro["ci_hi_pp"]
    assert pairs["math"]["n_items"] == pairs["knowledge"]["n_items"] == 12
    assert next(row for row in diagnostics["paired"] if row["stratum"] == "macro")["losses"] == sum(losses.values())
    again, _ = summarize("dev", [DEFAULT_SEED], [base], [candidate], draws=300)
    assert result["paired"] == again["paired"]


def test_invalid_excluded_completeness_and_critical_precedence(tmp_path):
    base, candidate = _trajectories(tmp_path, "base"), _trajectories(tmp_path, "candidate", invalid=0)
    result, _ = summarize("dev", [DEFAULT_SEED], [base], [candidate], draws=120)
    assert result["caps"]["verdict"] == "incomplete"
    python = next(x for x in result["strata"] if x["arm"] == "candidate" and x["stratum"] == "python")
    assert (python["n_valid"], python["n_infra_invalid"], python["rate"]) == (23, 1, 1.0)
    candidate = _trajectories(tmp_path, "candidate", missing=True, losses={"python": 4})
    caps = summarize("dev", [DEFAULT_SEED], [base], [candidate], draws=120)[0]["caps"]
    assert caps["verdict"] == "incomplete" and caps["breached"] == []
    candidate = _trajectories(tmp_path, "candidate", critical=True, invalid=1)
    caps = summarize("dev", [DEFAULT_SEED], [base], [candidate], draws=120)[0]["caps"]
    assert caps["verdict"] == "block" and caps["critical_failures"] == 1


def test_summary_cli_reads_halo_trace_and_rejects_unmatched_settings(tmp_path):
    base, candidate = _trajectories(tmp_path, "base"), _trajectories(tmp_path, "candidate")
    output = tmp_path / "general_summary.json"
    main(["--set", "dev", "--baseline", str(base), "--candidate", str(candidate), "--out", str(output)])
    assert json.loads(output.read_text())["schema"] == "tread-general-summary/1"
    assert (Path(output).parent / "general_details.json").is_file()
    candidate = _trajectories(tmp_path, "candidate", temperature=0.5)
    with pytest.raises(ValueError, match="settings"):
        summarize("dev", [DEFAULT_SEED], [base], [candidate], draws=120)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
