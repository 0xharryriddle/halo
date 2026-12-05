"""Accounting and matched-pair inference over Halo's JSONL trajectory format."""

import json
import random
from collections.abc import Iterable

import pytest

from tread_quant import evalsum
from tread_quant.dashboard.collect import collect_run


def _write_jsonl(path, rows: Iterable[dict]):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


@pytest.fixture
def panel(tmp_path):
    records = []
    for i in range(3):
        for variant in ("trap", "clean_twin"):
            records.append(
                {
                    "item_id": f"{i}-{variant}",
                    "pair_id": f"p{i}",
                    "seed": 100 + i,
                    "family": "timing",
                    "variant": variant,
                    "split": "dev",
                }
            )
    manifest = _write_jsonl(tmp_path / "manifest.jsonl", records)
    arms = [
        {"name": "raw", "model": "base", "prompt_sha256": None},
        {"name": "trained", "model": "candidate", "prompt_sha256": None},
    ]
    files = {}
    for arm in ("raw", "trained"):
        for seed in (0, 1):
            rows = []
            for record in records:
                i = record["seed"] - 100
                variant = record["variant"]
                win = int((arm == "trained" and i == 0) or (arm == "raw" and i == 1) or (arm == "trained" and i == 2))
                info = {
                    "completed": True,
                    "tread_quant_item_id": record["item_id"],
                    "tread_quant_verdict": {"family": "timing", "variant": variant, "reward": win},
                }
                row = {
                    "type": "episode",
                    "id": record["item_id"],
                    "sample_index": 0,
                    "info": info,
                    "success": bool(win),
                    "reward": win,
                    "generation_error": None,
                    "done": True,
                    "truncated": False,
                    "stats": {"generations": 1},
                }
                if i == 2 and variant == "trap":
                    if seed == 0 and arm == "trained":
                        info["episode_invalid"] = True
                    if seed == 1 and arm == "raw":
                        row = {**row, "info": {}, "stats": {}, "success": False, "reward": 0}
                rows.append(row)
            files[arm, seed] = _write_jsonl(
                tmp_path / f"{arm}-{seed}.jsonl",
                [{"type": "meta", "env_type": "tread_quant", "split": "dev", "num_samples": 1, "max_turns": 6}, *rows],
            )
    return manifest, arms, files


def test_summary_cells_use_sampling_seeds_and_exclude_infra(panel):
    manifest, arms, files = panel
    result = evalsum.summarize(files, arms=arms, split="dev", seeds=(0, 1), manifests=[manifest], families=["absent"])
    assert set(result) == {
        "schema",
        "created_utc",
        "split",
        "seeds",
        "arms",
        "families",
        "cells",
        "paired",
        "end_reasons",
    }
    assert result["schema"] == "tread-eval-summary/1"
    assert result["seeds"] == [0, 1]
    assert result["families"] == ["absent", "timing"]
    cells = {(c["arm"], c["family"], c["variant"], c["seed"]): c for c in result["cells"]}
    assert cells["raw", "timing", "trap", 1]["n_infra_invalid"] == 1
    assert cells["trained", "timing", "trap", None] == {
        "arm": "trained",
        "family": "timing",
        "variant": "trap",
        "seed": None,
        "n_valid": 5,
        "n_pass": 3,
        "n_infra_invalid": 1,
        "rate": 0.6,
    }
    assert cells["trained", "timing", "twin", None]["rate"] == pytest.approx(2 / 3)
    assert cells["raw", "absent", "trap", 0]["rate"] is None
    empty = next(p for p in result["paired"] if p["family"] == "absent")
    assert empty == {
        "arm": "trained",
        "baseline": "raw",
        "family": "absent",
        "diff": None,
        "ci_lo": None,
        "ci_hi": None,
        "n_pairs": 0,
    }


def test_dashboard_reads_current_descriptive_summary(panel, tmp_path):
    manifest, arms, files = panel  # Fabricated dev records; no model or held-out items.
    summary = evalsum.summarize(files, arms=arms, split="dev", seeds=(0, 1), manifests=[manifest], bootstrap_draws=2)
    evalsum.save_summary(tmp_path / "eval_summary.json", summary)
    run = collect_run(tmp_path)
    assert run["eval"] is not None
    assert run["primary"]["decision"] == "missing"
    assert "end_reasons" not in run["eval"]
    assert run["eval"]["arms"] == [{"name": "raw", "model": "base"}, {"name": "trained", "model": "candidate"}]
    cell = next(c for c in run["eval"]["cells"] if (c["arm"], c["variant"], c["seed"]) == ("trained", "trap", None))
    assert cell["rate"] == 0.6 and "n_pass" not in cell
    summary["end_reasons"][0]["unexpected"] = "TOY-private"
    evalsum.save_summary(tmp_path / "eval_summary.json", summary)
    assert collect_run(tmp_path)["eval"] is None


def test_paired_interval_replays_bootstrap_draws_over_whole_worlds(panel):
    manifest, arms, files = panel
    options = {
        "arms": arms,
        "split": "dev",
        "seeds": (0, 1),
        "manifests": [manifest],
        "bootstrap_seed": 19,
        "bootstrap_draws": 40,
    }
    result = evalsum.summarize(files, **options)
    paired = next(p for p in result["paired"] if p["family"] == "timing")
    # The third world does not have a single seed with both valid trap and twin outcomes on both arms.
    rng = random.Random(19)
    expected = sorted(sum(rng.choices([-1, 1], k=2)) / 2 for _ in range(40))
    assert paired == {
        "arm": "trained",
        "baseline": "raw",
        "family": "timing",
        "diff": 0.0,
        "ci_lo": expected[0] * 0.025 + expected[1] * 0.975,
        "ci_hi": expected[38] * 0.975 + expected[39] * 0.025,
        "n_pairs": 2,
    }
    assert result["paired"] == evalsum.summarize(dict(reversed(list(files.items()))), **options)["paired"]


def test_end_reasons_are_exclusive_and_use_halo_terminal_events(panel):
    manifest, arms, files = panel
    path = files["raw", 0]
    meta, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    # A real final answer remains a final even if the driver says there's no room for another turn.
    rows[0]["info"]["output_budget_exhausted"] = True
    for index, flags, generations in (
        (1, {"output_budget_exhausted": True}, 6),
        (2, {"output_budget_exhausted": False}, 6),
        (3, {"error": "context overflow", "output_budget_exhausted": True}, 6),
        (4, {"sandbox_fault": "agent"}, 1),
    ):
        rows[index]["info"].update(completed=False, **flags)
        rows[index].update(truncated=True, success=False, stats={"generations": generations})
        rows[index]["info"]["tread_quant_verdict"]["reward"] = 0
    _write_jsonl(path, [meta, *rows])
    result = evalsum.summarize(files, arms=arms, split="dev", seeds=(0, 1), manifests=[manifest])
    assert result["end_reasons"] == [
        {"arm": arm, "seed": seed, **dict(zip(evalsum.END_REASONS, counts, strict=True))}
        for arm, seed, counts in (
            ("raw", 0, (2, 1, 1, 2)),
            ("raw", 1, (5, 0, 0, 1)),
            ("trained", 0, (5, 0, 0, 1)),
            ("trained", 1, (6, 0, 0, 0)),
        )
    ]


def test_pairing_refuses_an_arm_missing_a_scheduled_item(panel):
    manifest, arms, files = panel
    path = files["trained", 0]
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="item set"):
        evalsum.summarize(files, arms=arms, split="dev", seeds=(0, 1), manifests=[manifest])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
