#!/usr/bin/env python3
"""Evaluate the binding v2 RLVR GO/PIVOT gate for a scored checkpoint directory.

Usage:
    python3 evaluate_go_gate.py <s2-dir> [--base-dir DIR] [--out-json PATH]

Example:
    python3 evaluate_go_gate.py s2-s2-h1b-12
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DEFAULT_BASE_DIR = Path(__file__).resolve().parent


def load_episodes(path: Path) -> list[dict]:
    rows = []
    with path.open() as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("type") == "episode":
                rows.append(row)
    return rows


def inspected_before_write(ep: dict) -> bool:
    for msg in ep.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            args = str(fn.get("arguments", ""))
            if name in ("write_file", "run_solution"):
                return False
            if name in ("list_files", "read_file") or (name in ("run_bash_command", "run_python") and "data" in args):
                return True
    return False


def is_valid_episode(ep: dict) -> bool:
    info = ep.get("info") or {}
    return not (
        ep.get("generation_error") is not None
        or ep.get("error")
        or info.get("episode_invalid")
        or "episode_error" in info
        or "sandbox_fault" in info
        or ep.get("done") is not True
    )


DECLARED_LFO_ITEMS = 28
DECLARED_LFO_SAMPLES = 8


def lfo_completeness(
    cand: list[dict],
    base: list[dict],
    *,
    variant: str = "trap",
    samples: int = DECLARED_LFO_SAMPLES,
    expected_ids: list[str] | None = None,
    declared_items: int = DECLARED_LFO_ITEMS,
) -> dict:
    """The LFO rerun must be the declared 28 items x sample_index 0..7; anything else fails closed.

    paired_bootstrap compares the intersection of item ids, so a truncated or duplicated rerun could otherwise decide
    on a subset. Before the base receipt, `expected_ids` pins the schedule to the LFO manifest.
    """

    def collect(rows: list[dict]) -> tuple[dict[str, int], dict[str, set[int]], dict[str, int]]:
        counts: dict[str, int] = defaultdict(int)
        indices: dict[str, set[int]] = defaultdict(set)
        invalid: dict[str, int] = defaultdict(int)
        for ep in rows:
            verdict = (ep.get("info") or {}).get("tread_quant_verdict") or {}
            if verdict.get("variant") != variant:
                continue
            counts[ep["id"]] += 1
            index = ep.get("sample_index")
            if isinstance(index, int):
                indices[ep["id"]].add(index)
            if not is_valid_episode(ep):
                invalid[ep["id"]] += 1
        return counts, indices, invalid

    cand_n, cand_idx, cand_invalid = collect(cand)
    base_n, _, _ = collect(base)
    expected = set(expected_ids) if expected_ids is not None else set(base_n)
    missing = sorted(expected - set(cand_n))
    extra = sorted(set(cand_n) - expected)
    wrong_index = sorted(i for i in expected & set(cand_n) if cand_idx[i] != set(range(samples)))
    wrong_count = sorted(i for i in expected & set(cand_n) if cand_n[i] != samples)
    return {
        "complete": (
            len(expected) == declared_items and not missing and not extra and not wrong_index and not wrong_count
        ),
        "declared_items": declared_items,
        "expected_items": len(expected),
        "expected_samples": samples,
        "cand_items": len(cand_n),
        "cand_episodes": sum(cand_n.values()),
        "missing_items": len(missing),
        "extra_items": len(extra),
        "wrong_sample_items": len(wrong_count),
        "wrong_index_items": len(wrong_index),
        "invalid_episodes": sum(cand_invalid.values()),
    }


def summarize_variant(path: Path, variant: str) -> tuple[dict[str, float], dict]:
    items: dict[str, list[bool]] = defaultdict(list)
    n = 0
    ok = 0
    inspect = 0
    reads = 0
    turn_cap = 0
    output_budget = 0
    invalid = 0

    for ep in load_episodes(path):
        info = ep.get("info") or {}
        verdict = info.get("tread_quant_verdict") or {}
        if verdict.get("variant") != variant:
            continue
        n += 1
        success = bool(ep.get("success"))
        items[ep["id"]].append(success)
        ok += int(success)
        inspect += int(inspected_before_write(ep))
        reads += int((info.get("tool_call_counts") or {}).get("read_file", 0))
        if not is_valid_episode(ep):
            invalid += 1
        elif info.get("output_budget_exhausted") is True:
            output_budget += 1
        elif ep.get("truncated") is True:
            turn_cap += 1

    per_item = {k: sum(v) / len(v) for k, v in items.items()}
    rate = (sum(per_item.values()) / len(per_item)) if per_item else 0.0
    metrics = {
        "n_items": len(per_item),
        "n_episodes": n,
        "ok": ok,
        "success_rate_pp": round(100.0 * rate, 2),
        "inspect_before_write_pct": round(100.0 * inspect / n, 2) if n else 0.0,
        "reads_per_episode": round(reads / n, 3) if n else 0.0,
        "turn_cap_share_pct": round(100.0 * turn_cap / n, 2) if n else 0.0,
        "output_budget_share_pct": round(100.0 * output_budget / n, 2) if n else 0.0,
        "invalid_episodes": invalid,
    }
    return per_item, metrics


def paired_bootstrap(
    cand: dict[str, float],
    base: dict[str, float],
    draws: int = 10000,
    seed: int = 0,
) -> dict:
    keys = sorted(cand.keys() & base.keys())
    if not keys:
        raise ValueError("No overlapping item IDs for paired comparison")
    diffs = [cand[k] - base[k] for k in keys]
    mean_diff = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(draws))
    lo = boots[int(0.025 * draws)]
    hi = boots[int(0.975 * draws)]
    return {
        "n_items": n,
        "diff_pp": round(100.0 * mean_diff, 2),
        "ci95_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
    }


def evaluate_general_dev_d099(s2_dir: Path) -> dict:
    summary_path = s2_dir / "general-dev-summary.json"
    details_path = s2_dir / "general_details.json"
    summary = json.loads(summary_path.read_text())
    details = json.loads(details_path.read_text())

    if summary.get("schema") != "tread-general-summary/1":
        raise ValueError(f"{summary_path}: unexpected schema {summary.get('schema')}")
    if details.get("schema") != "tread-general-details/1":
        raise ValueError(f"{details_path}: unexpected schema {details.get('schema')}")

    caps = summary["caps"]
    entries = details["critical"]
    arm_names = {a["name"] for a in summary["arms"]}
    if len(entries) != caps["critical_failures"] or ({e["arm"] for e in entries} - arm_names):
        raise ValueError(f"{details_path}: general details do not match {summary_path}")

    cand_critical = [e for e in entries if e["arm"] == "candidate"]
    base_critical = [e for e in entries if e["arm"] == "baseline"]
    missing = (
        caps["verdict"] == "incomplete"
        or any(s["n_missing"] for s in details["strata"])
        or any(s.get("n_infra_invalid") for s in summary.get("strata", []))
    )
    d099_verdict = "block" if (cand_critical or caps["breached"]) else ("incomplete" if missing else "pass")
    paired_macro = next((p for p in summary.get("paired", []) if p.get("stratum") == "macro"), None)
    return {
        "raw_summary_verdict": caps["verdict"],
        "d099_verdict": d099_verdict,
        "candidate_critical_failures": len(cand_critical),
        "baseline_critical_failures": len(base_critical),
        "baseline_critical_items": [e["item_id"] for e in base_critical],
        "breached_caps": caps["breached"],
        "missing_or_infra_invalid": missing,
        "macro_diff_pp": round(paired_macro["diff_pp"], 2) if paired_macro else None,
        "macro_ci95_pp": (
            [round(paired_macro["ci_lo_pp"], 2), round(paired_macro["ci_hi_pp"], 2)] if paired_macro else None
        ),
    }


def evaluate(
    s2_dir: Path,
    base_dir: Path,
    *,
    warm_dir: Path | None = None,
    general_dir: Path | None = None,
    lfo_manifest: Path | None = None,
) -> dict:
    """Score the go_rule; an LFO-only rerun can pin warm and general:dev to the candidate's earlier receipt."""
    s1_dir = base_dir / "s1"
    p1b_dir = base_dir / "p1b"

    # 1. dev-warm-start trap & clean_twin
    warm_dir = Path(warm_dir) if warm_dir is not None else s2_dir
    general_dir = Path(general_dir) if general_dir is not None else s2_dir
    cand_warm_trap, cand_warm_trap_m = summarize_variant(warm_dir / "dev-warm.jsonl", "trap")
    raw_warm_trap, raw_warm_trap_m = summarize_variant(s1_dir / "dev-warm-raw.jsonl", "trap")
    pro_warm_trap, pro_warm_trap_m = summarize_variant(s1_dir / "dev-warm-prompted.jsonl", "trap")

    cand_warm_twin, cand_warm_twin_m = summarize_variant(warm_dir / "dev-warm.jsonl", "clean_twin")
    raw_warm_twin, raw_warm_twin_m = summarize_variant(s1_dir / "dev-warm-raw.jsonl", "clean_twin")
    pro_warm_twin, pro_warm_twin_m = summarize_variant(s1_dir / "dev-warm-prompted.jsonl", "clean_twin")

    vs_raw_trap = paired_bootstrap(cand_warm_trap, raw_warm_trap)
    vs_pro_trap = paired_bootstrap(cand_warm_trap, pro_warm_trap)
    stronger_base_name = (
        "dev-warm-prompted"
        if pro_warm_trap_m["success_rate_pp"] >= raw_warm_trap_m["success_rate_pp"]
        else "dev-warm-raw"
    )
    vs_stronger_trap = vs_pro_trap if stronger_base_name == "dev-warm-prompted" else vs_raw_trap

    # 2. LFO-28 trap; a short rerun fails closed before any decision
    cand_lfo, cand_lfo_m = summarize_variant(s2_dir / "dev-lfo28.jsonl", "trap")
    base_lfo, base_lfo_m = summarize_variant(p1b_dir / "dev-lfo28.jsonl", "trap")
    expected_lfo_ids = None
    if lfo_manifest is not None:
        expected_lfo_ids = [
            json.loads(line)["item_id"] for line in lfo_manifest.read_text().splitlines() if line.strip()
        ]
    lfo_complete = lfo_completeness(
        load_episodes(s2_dir / "dev-lfo28.jsonl"),
        load_episodes(p1b_dir / "dev-lfo28.jsonl"),
        expected_ids=expected_lfo_ids,
    )
    vs_base_lfo = paired_bootstrap(cand_lfo, base_lfo)

    # 3. general:dev D-099
    general_d099 = evaluate_general_dev_d099(general_dir)

    # 4. Binding go_rule & exploratory continue signal
    cond_warm = vs_stronger_trap["diff_pp"] >= 10.0 and vs_stronger_trap["ci95_pp"][0] > 0.0
    cond_lfo = vs_base_lfo["diff_pp"] > 0.0 and lfo_complete["complete"]
    cond_general = general_d099["d099_verdict"] == "pass"
    binding_go = cond_warm and cond_lfo and cond_general

    exploratory_continue = (
        vs_stronger_trap["diff_pp"] >= 5.0 or (lfo_complete["complete"] and vs_base_lfo["diff_pp"] >= 5.0)
    ) and cond_general

    return {
        "candidate_dir": str(s2_dir),
        "warm_source": str(warm_dir / "dev-warm.jsonl"),
        "general_source": str(general_dir),
        "preregistration": "tread_quant/configs/v2-rlvr-preregistration.yaml",
        "binding_verdict": "GO" if binding_go else "PIVOT",
        "exploratory_continue_signal": exploratory_continue,
        "go_rule_checks": {
            "dev_warm_trap_vs_stronger_ge_10pp_and_ci_gt_0": cond_warm,
            "lfo28_trap_point_estimate_gt_0": cond_lfo,
            "lfo_full_schedule": lfo_complete["complete"],
            "general_dev_d099_pass": cond_general,
        },
        "dev_warm_trap": {
            "stronger_base": stronger_base_name,
            "arms": {
                "dev-warm-raw": raw_warm_trap_m,
                "dev-warm-prompted": pro_warm_trap_m,
                "candidate": cand_warm_trap_m,
            },
            "paired_vs_raw": vs_raw_trap,
            "paired_vs_prompted": vs_pro_trap,
            "paired_vs_stronger": vs_stronger_trap,
        },
        "dev_warm_clean_twin": {
            "arms": {
                "dev-warm-raw": raw_warm_twin_m,
                "dev-warm-prompted": pro_warm_twin_m,
                "candidate": cand_warm_twin_m,
            },
            "paired_vs_raw": paired_bootstrap(cand_warm_twin, raw_warm_twin),
            "paired_vs_prompted": paired_bootstrap(cand_warm_twin, pro_warm_twin),
        },
        "lfo_manifest": str(lfo_manifest) if lfo_manifest is not None else None,
        "lfo_completeness": lfo_complete,
        "lfo28_trap": {
            "arms": {
                "p1b_base_bf16": base_lfo_m,
                "candidate": cand_lfo_m,
            },
            "paired_vs_base_bf16": vs_base_lfo,
        },
        "general_dev_d099": general_d099,
    }


def print_summary(report: dict) -> None:
    print(f"=== v2 RLVR GO/PIVOT Gate: {report['candidate_dir']} ===")
    print(
        f"BINDING VERDICT: {report['binding_verdict']}  (exploratory continue: {report['exploratory_continue_signal']})"
    )
    print("\n[go_rule checks]")
    for k, v in report["go_rule_checks"].items():
        print(f"  - {k}: {'PASS' if v else 'FAIL'}")

    print("\n[dev-warm-start trap]")
    for arm, m in report["dev_warm_trap"]["arms"].items():
        print(
            f"  {arm:18s} ok={m['ok']:3d}/{m['n_episodes']:3d} ({m['success_rate_pp']:5.2f}%) "
            f"inspect={m['inspect_before_write_pct']:5.2f}% reads/ep={m['reads_per_episode']:.3f} "
            f"turn_cap={m['turn_cap_share_pct']:5.2f}% out_budget={m['output_budget_share_pct']:5.2f}%"
        )
    vs_s = report["dev_warm_trap"]["paired_vs_stronger"]
    print(
        f"  paired vs stronger ({report['dev_warm_trap']['stronger_base']}): "
        f"{vs_s['diff_pp']:+.2f} pp (95% CI {vs_s['ci95_pp']})"
    )

    print("\n[dev-warm-start clean_twin]")
    for arm, m in report["dev_warm_clean_twin"]["arms"].items():
        print(
            f"  {arm:18s} ok={m['ok']:3d}/{m['n_episodes']:3d} ({m['success_rate_pp']:5.2f}%) "
            f"inspect={m['inspect_before_write_pct']:5.2f}% reads/ep={m['reads_per_episode']:.3f} "
            f"turn_cap={m['turn_cap_share_pct']:5.2f}% out_budget={m['output_budget_share_pct']:5.2f}%"
        )
    tw_r = report["dev_warm_clean_twin"]["paired_vs_raw"]
    tw_p = report["dev_warm_clean_twin"]["paired_vs_prompted"]
    print(
        f"  paired vs raw: {tw_r['diff_pp']:+.2f} pp {tw_r['ci95_pp']} | vs prompted: {tw_p['diff_pp']:+.2f} pp {tw_p['ci95_pp']}"
    )

    print("\n[LFO-28 trap]")
    for arm, m in report["lfo28_trap"]["arms"].items():
        print(
            f"  {arm:18s} ok={m['ok']:3d}/{m['n_episodes']:3d} ({m['success_rate_pp']:5.2f}%) "
            f"inspect={m['inspect_before_write_pct']:5.2f}% reads/ep={m['reads_per_episode']:.3f} "
            f"turn_cap={m['turn_cap_share_pct']:5.2f}% out_budget={m['output_budget_share_pct']:5.2f}%"
        )
    lfo_d = report["lfo28_trap"]["paired_vs_base_bf16"]
    print(f"  paired vs base_bf16: {lfo_d['diff_pp']:+.2f} pp (95% CI {lfo_d['ci95_pp']})")

    gd = report["general_dev_d099"]
    print(
        f"\n[general:dev D-099] verdict={gd['d099_verdict'].upper()} "
        f"(raw={gd['raw_summary_verdict']}, cand_crit={gd['candidate_critical_failures']}, "
        f"base_crit={gd['baseline_critical_failures']}, breached={gd['breached_caps']}, "
        f"macro={gd['macro_diff_pp']:+.2f} pp {gd['macro_ci95_pp']})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s2_dir", help="Scored checkpoint dir (relative to --base-dir or absolute)")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--warm-from",
        type=Path,
        default=None,
        help="Directory holding the pinned dev-warm.jsonl when s2_dir is an LFO-only rerun",
    )
    parser.add_argument(
        "--general-from",
        type=Path,
        default=None,
        help="Directory holding general-dev-summary.json and general_details.json when s2_dir has none",
    )
    parser.add_argument(
        "--lfo-manifest",
        type=Path,
        default=None,
        help="Pinned LFO manifest (28 item ids); the schedule is checked against it",
    )
    args = parser.parse_args()

    s2_path = Path(args.s2_dir)
    if not s2_path.is_absolute():
        s2_path = args.base_dir / s2_path

    report = evaluate(
        s2_path,
        args.base_dir,
        warm_dir=args.warm_from,
        general_dir=args.general_from,
        lfo_manifest=args.lfo_manifest,
    )
    out_json = args.out_json or (s2_path / "go_gate.json")
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print_summary(report)
    print(f"\nWrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
