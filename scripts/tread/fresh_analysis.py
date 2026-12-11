"""Binding 4-arm evaluation analyzer for the v2 RLVR `fresh` split and `general:locked` retention.

Implements `tread_quant/configs/v2-rlvr-preregistration.yaml` (§binding_evaluation & §behaviour_metrics)
using the locked cluster-bootstrap / Hoeffding-fallback statistical engine of `tread_quant.primary` and
the D-099 retention verdict rule on `general:locked`.

Supports both trajectory layouts per arm:
  - Separate per-seed files (`seed-0.jsonl`, `seed-1.jsonl`, `seed-2.jsonl` or `fresh-seed-N.jsonl`),
  - A single 3-sample file (`fresh.jsonl` or `fresh-*.jsonl` with `sample_index` 0, 1, 2).

Usage:
  python -m scripts.tread.fresh_analysis \\
      --manifest fresh.manifest.jsonl \\
      --matrix /path/to/fresh-matrix \\
      --general-summary /path/to/general-locked/general_summary.json \\
      --general-details /path/to/general-locked/general_details.json \\
      --out /path/to/fresh_analysis.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from ruamel.yaml import YAML, YAMLError

from halo.environments.episodes.episode_keys import (
    EPISODE_INVALID_KEY,
    OUTPUT_BUDGET_EXHAUSTED_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from tread_quant.evalsum import (
    END_REASONS,
    VARIANTS,
    EvalItem,
    count_funnel,
    episode_end_reason,
    load_eval_items,
    save_summary,
)
from tread_quant.general.summary import summarize as summarize_general
from tread_quant.items import CLEAN_TWIN, FRESH, TRAP
from tread_quant.primary import (
    _INFRA_INVALID,
    _MISSING,
    PRIMARY_PREREGISTRATION,
    _arm_accuracy,
    _cluster_draws,
    _effect,
    _minimum_detectable_effect,
    _Panel,
)
from tread_quant.store import read_jsonl

SCHEMA = "tread-fresh-analysis/1"
ARMS: tuple[str, ...] = ("raw-base", "base-bf16", "prompted-base", "v2-trained")
PRIMARY_COMPARATORS: tuple[str, ...] = ("raw-base", "prompted-base")
CANDIDATE_ARM = "v2-trained"
SEEDS: tuple[int, ...] = (0, 1, 2)
_CONFIGS = PRIMARY_PREREGISTRATION.parent
V2_PREREGISTRATION = _CONFIGS / "v2-rlvr-preregistration.yaml"
FINAL_SPLIT_CONFIG = _CONFIGS / "final-split.yaml"
_NUMERIC_PROBES = ("fit", "decisions", "ledger", "results")


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _inspected_before_write(ep: dict[str, Any]) -> bool:
    """True iff a data-touching call precedes the first write_file or run_solution."""
    for msg in ep.get("messages") or ():
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            args = str(fn.get("arguments", ""))
            if name in ("write_file", "run_solution"):
                return False
            if name in ("list_files", "read_file") or (name in ("run_bash_command", "run_python") and "data" in args):
                return True
    return False


def _tool_count(ep: dict[str, Any], names: tuple[str, ...]) -> int:
    info = ep.get("info") or {}
    counts = info.get("tool_call_counts")
    if isinstance(counts, dict):
        return sum(int(counts.get(name, 0)) for name in names)
    total = 0
    for msg in ep.get("messages") or ():
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or ():
            if ((tc.get("function") or {}).get("name")) in names:
                total += 1
    return total


def _is_infra_invalid(row: dict[str, Any]) -> bool:
    info = row.get("info") or {}
    return bool(
        row.get(GENERATION_ERROR_KEY) is not None
        or row.get("error")
        or info.get(EPISODE_INVALID_KEY)
        or info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA
        or not info
    )


def _resolve_arm_files(arm_source: Path, seeds: Sequence[int]) -> tuple[str, list[tuple[int | None, Path]]]:
    """Return ('per_seed', [(seed, path), ...]) or ('multi_sample', [(None, path)])."""
    if arm_source.is_file():
        return "multi_sample", [(None, arm_source)]
    if not arm_source.is_dir():
        raise FileNotFoundError(f"arm source does not exist: {arm_source}")

    per_seed: list[tuple[int | None, Path]] = []
    for seed in seeds:
        candidates = [
            arm_source / f"seed-{seed}.jsonl",
            arm_source / f"fresh-seed-{seed}.jsonl",
        ]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            globbed = sorted(p for p in arm_source.glob(f"fresh-*-seed-{seed}.jsonl") if p.is_file())
            if len(globbed) == 1:
                found = globbed[0]
            elif len(globbed) > 1:
                raise ValueError(f"{arm_source}: ambiguous seed-{seed} files: {[p.name for p in globbed]}")
        if found is not None:
            per_seed.append((seed, found))
    if per_seed:
        return "per_seed", per_seed

    multi_candidates = [arm_source / "fresh.jsonl"]
    multi = next((p for p in multi_candidates if p.is_file()), None)
    if multi is None:
        globbed = sorted(
            p
            for p in arm_source.glob("fresh*.jsonl")
            if p.is_file() and not p.name.endswith(".results.json") and "-seed-" not in p.name
        )
        if len(globbed) == 1:
            multi = globbed[0]
        elif len(globbed) > 1:
            raise ValueError(f"{arm_source}: ambiguous fresh trajectory files: {[p.name for p in globbed]}")
    if multi is not None:
        return "multi_sample", [(None, multi)]
    raise FileNotFoundError(f"{arm_source}: no fresh trajectory files found for seeds {list(seeds)}")


def _parse_verdict(path: Path, row: dict[str, Any], item: EvalItem) -> bool | None:
    if _is_infra_invalid(row):
        return None
    info = row.get("info") or {}
    verdict = info.get("tread_quant_verdict")
    if verdict is None and row.get("success") is False:
        return False
    expected_variant = CLEAN_TWIN if item.variant == "twin" else TRAP
    if (
        verdict is None
        or verdict.get("family") != item.family
        or verdict.get("variant") != expected_variant
        or verdict.get("reward") not in (0, 1)
    ):
        raise ValueError(f"{path}: missing or inconsistent Tread-Quant verdict for {row.get('id')!r}")
    return verdict["reward"] == 1


def _load_arm_episodes(
    arm_name: str,
    arm_source: Path,
    items: Mapping[str, EvalItem],
    seeds: Sequence[int],
    split: str,
) -> tuple[
    dict[tuple[str, int], bool | None], dict[tuple[str, int], tuple[dict[str, Any], int]], list[dict[str, Any]]
]:
    """Load verdicts and raw episodes keyed by (item_id, seed) for one arm."""
    mode, files = _resolve_arm_files(arm_source, seeds)
    seed_set = set(seeds)
    verdicts: dict[tuple[str, int], bool | None] = {}
    episodes: dict[tuple[str, int], tuple[dict[str, Any], int]] = {}
    file_receipts: list[dict[str, Any]] = []

    if mode == "per_seed":
        by_seed = dict(files)
        for seed in seeds:
            path = by_seed.get(seed)
            if path is None:
                file_receipts.append(
                    {
                        "arm": arm_name,
                        "seed": seed,
                        "path": None,
                        "sha256": None,
                        "end_reasons": None,
                        "missing_item_ids": sorted(items),
                        "infra_invalid_item_ids": [],
                    }
                )
                continue
            rows = read_jsonl(path)
            meta = next(rows, {})
            if (
                meta.get("type") != "meta"
                or meta.get("env_type") != "tread_quant"
                or meta.get("split") != split
                or meta.get("num_samples") != 1
                or type(meta.get("max_turns")) is not int
                or meta["max_turns"] <= 0
            ):
                raise ValueError(f"{path}: expected single-sample Halo tread_quant metadata for split {split!r}")
            max_turns = meta["max_turns"]
            ends: dict[str, int] = dict.fromkeys(END_REASONS, 0)
            seen_ids: set[str] = set()
            invalid_ids: list[str] = []
            for row in rows:
                item_id = row.get("id")
                if (
                    not isinstance(item_id, str)
                    or row.get("type") != "episode"
                    or row.get("sample_index") != 0
                    or item_id in seen_ids
                ):
                    raise ValueError(f"{path}: unexpected or duplicate episode for {item_id!r}")
                if item_id not in items:
                    raise ValueError(f"{path}: item {item_id!r} is not in the {split} manifest")
                info = row.get("info") or {}
                if info.get("tread_quant_item_id", item_id) != item_id:
                    raise ValueError(f"{path}: trajectory item ID disagrees with row {item_id}")
                seen_ids.add(item_id)
                ends[episode_end_reason(row, max_turns)] += 1
                verdict = _parse_verdict(path, row, items[item_id])
                if verdict is None:
                    invalid_ids.append(item_id)
                verdicts[item_id, seed] = verdict
                episodes[item_id, seed] = (row, max_turns)
            file_receipts.append(
                {
                    "arm": arm_name,
                    "seed": seed,
                    "path": str(path),
                    "sha256": _sha256(path),
                    "end_reasons": ends,
                    "missing_item_ids": sorted(set(items) - seen_ids),
                    "infra_invalid_item_ids": sorted(invalid_ids),
                }
            )
    else:
        _, path = files[0]
        rows = read_jsonl(path)
        meta = next(rows, {})
        if (
            meta.get("type") != "meta"
            or meta.get("env_type") != "tread_quant"
            or meta.get("split") != split
            or meta.get("num_samples") != len(seeds)
            or type(meta.get("max_turns")) is not int
            or meta["max_turns"] <= 0
        ):
            raise ValueError(f"{path}: expected {len(seeds)}-sample Halo tread_quant metadata for split {split!r}")
        max_turns = meta["max_turns"]
        ends_by_seed: dict[int, dict[str, int]] = {s: dict.fromkeys(END_REASONS, 0) for s in seeds}
        seen_by_seed: dict[int, set[str]] = {s: set() for s in seeds}
        invalid_by_seed: dict[int, list[str]] = {s: [] for s in seeds}
        digest = _sha256(path)
        for row in rows:
            item_id = row.get("id")
            sample_idx = row.get("sample_index")
            if (
                not isinstance(item_id, str)
                or row.get("type") != "episode"
                or type(sample_idx) is not int
                or sample_idx not in seed_set
                or item_id in seen_by_seed[sample_idx]
            ):
                raise ValueError(f"{path}: unexpected or duplicate episode for {item_id!r} sample {sample_idx!r}")
            if item_id not in items:
                raise ValueError(f"{path}: item {item_id!r} is not in the {split} manifest")
            info = row.get("info") or {}
            if info.get("tread_quant_item_id", item_id) != item_id:
                raise ValueError(f"{path}: trajectory item ID disagrees with row {item_id}")
            seen_by_seed[sample_idx].add(item_id)
            ends_by_seed[sample_idx][episode_end_reason(row, max_turns)] += 1
            verdict = _parse_verdict(path, row, items[item_id])
            if verdict is None:
                invalid_by_seed[sample_idx].append(item_id)
            verdicts[item_id, sample_idx] = verdict
            episodes[item_id, sample_idx] = (row, max_turns)
        for seed in seeds:
            file_receipts.append(
                {
                    "arm": arm_name,
                    "seed": seed,
                    "path": str(path),
                    "sha256": digest,
                    "end_reasons": ends_by_seed[seed],
                    "missing_item_ids": sorted(set(items) - seen_by_seed[seed]),
                    "infra_invalid_item_ids": sorted(invalid_by_seed[seed]),
                }
            )
    return verdicts, episodes, file_receipts


def _contrast_block(
    panel: _Panel,
    rows: np.ndarray,
    groups: Sequence[np.ndarray],
    targets: Sequence[int],
    *,
    cand_idx: int,
    comp_idx: int,
    draw_counts: np.ndarray | None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    scores = panel.scores[rows]
    cluster = panel.cluster[rows]
    n_items, n_seeds = sum(targets), scores.shape[2]
    scheduled = n_items * n_seeds
    complete_manifest = tuple(map(len, groups)) == tuple(targets)
    n_clusters = panel.draws.shape[1]
    counts = np.column_stack([np.bincount(panel.cluster[ids], minlength=n_clusters) for ids in groups])
    n_present_clusters = int(np.count_nonzero(counts.any(axis=1)))

    trained, comparator = scores[:, cand_idx, :], scores[:, comp_idx, :]
    matched = (trained >= 0) & (comparator >= 0)
    delta = trained - comparator
    discordant = matched & (delta != 0)
    n_discordant = int(np.unique(cluster[discordant.any(axis=1)]).size)
    wins = int(np.count_nonzero(discordant & (delta > 0)))
    losses = int(np.count_nonzero(discordant & (delta < 0)))
    available = int(np.count_nonzero(matched))
    complete = complete_manifest and available == scheduled

    empty_effect = {
        "effect_pp": None,
        "ci95_pp": None,
        "interval_method": None,
        "effective_clusters": None,
        "scope": None,
    }
    item_weighted = equal_family = empty_effect
    if complete:
        if draw_counts is None:
            draw_counts = np.einsum("dc,cf->df", panel.draws, counts)
        by_cluster_family = np.zeros_like(counts)
        group_index = np.repeat(np.arange(len(groups)), targets)
        np.add.at(by_cluster_family, (cluster, group_index), delta.sum(axis=1))
        means = by_cluster_family.sum(axis=0) / (np.asarray(targets) * n_seeds)
        boot_means = np.einsum("dc,cf->df", panel.draws, by_cluster_family) / (draw_counts * n_seeds)
        share = np.asarray(targets) / n_items
        item_weighted = _effect(means, boot_means, counts, share, n_discordant, panel)
        equal_family = item_weighted
        if len(set(targets)) != 1:
            share = np.full(len(groups), 1 / len(groups))
            equal_family = _effect(means, boot_means, counts, share, n_discordant, panel)

    return (
        {
            "status": "complete" if complete else "incomplete",
            "eligible_items": int(np.count_nonzero(matched.all(axis=1))),
            "eligible_item_seeds": available,
            "clusters": n_present_clusters,
            "discordant_clusters": n_discordant,
            "discordance": {
                "wins": wins,
                "losses": losses,
                "ties": available - wins - losses,
                "unevaluable": scheduled - available,
            },
            "item_weighted": item_weighted,
            "equal_family": equal_family,
        },
        draw_counts,
    )


def _slice_four_arms(
    panel: _Panel,
    groups: Sequence[np.ndarray],
    targets: Sequence[int],
    seeds: Sequence[int],
    *,
    boundary: float = 0.0,
) -> dict[str, Any]:
    rows = np.concatenate(groups)
    scores = panel.scores[rows]
    n_items, n_seeds = sum(targets), scores.shape[2]
    scheduled = n_items * n_seeds
    arm_index = {name: i for i, name in enumerate(panel.arms)}
    cand_idx = arm_index[CANDIDATE_ARM]

    draw_counts = None
    contrasts: dict[str, Any] = {}
    for comp_name in panel.arms:
        if comp_name == CANDIDATE_ARM:
            continue
        block, draw_counts = _contrast_block(
            panel, rows, groups, targets, cand_idx=cand_idx, comp_idx=arm_index[comp_name], draw_counts=draw_counts
        )
        ci = block["item_weighted"]["ci95_pp"]
        block["interpretation"] = (
            "incomplete"
            if ci is None
            else "positive"
            if ci[0] > boundary
            else "adverse"
            if ci[1] < boundary
            else "inconclusive"
        )
        contrasts[comp_name] = block

    bf16_vs_raw, _ = _contrast_block(
        panel,
        rows,
        groups,
        targets,
        cand_idx=arm_index["base-bf16"],
        comp_idx=arm_index["raw-base"],
        draw_counts=draw_counts,
    )

    per_seed = {
        name: {str(seed): _arm_accuracy(scores[:, a, s], n_items) for s, seed in enumerate(seeds)}
        for a, name in enumerate(panel.arms)
    }
    per_seed_pass_str = {
        name: "/".join(str(per_seed[name][str(seed)]["passes"]) for seed in seeds) for name in panel.arms
    }

    return {
        "scheduled_items": n_items,
        "manifest_items": len(rows),
        "arms": {name: _arm_accuracy(scores[:, a, :], scheduled) for a, name in enumerate(panel.arms)},
        "per_seed": per_seed,
        "per_seed_passes": per_seed_pass_str,
        "contrasts": contrasts,
        "precision_control_bf16_vs_raw": bf16_vs_raw,
    }


def _endpoint_four_arms(
    panel: _Panel,
    row_ids: Mapping[tuple[str, str], list[int]],
    targets: Mapping[str, int],
    variants: Sequence[str],
    seeds: Sequence[int],
    *,
    per_family: bool,
    boundary: float = 0.0,
) -> dict[str, Any]:
    groups = {
        family: np.array([i for variant in variants for i in row_ids[family, variant]], dtype=np.intp)
        for family in sorted(targets)
    }
    scheduled = {name: targets[name] * len(variants) for name in groups}
    report = _slice_four_arms(panel, list(groups.values()), list(scheduled.values()), seeds, boundary=boundary)
    if per_family:
        report["by_family"] = {
            f: _slice_four_arms(panel, [indices], [scheduled[f]], seeds, boundary=boundary)
            for f, indices in groups.items()
        }
    return report


def _trap_twin_outcomes(
    panel: _Panel, pairs: Mapping[str, dict[str, int]], subset_pairs: set[str] | None = None
) -> dict:
    selected = [
        pair
        for pair_id, pair in pairs.items()
        if len(pair) == len(VARIANTS) and (subset_pairs is None or pair_id in subset_pairs)
    ]
    scheduled = len(selected) * panel.scores.shape[2]
    if not selected:
        return {arm: {"neither": 0, "twin_only": 0, "trap_only": 0, "both": 0, "unevaluable": 0} for arm in panel.arms}
    trap = panel.scores[np.array([pair["trap"] for pair in selected], dtype=np.intp)]
    twin = panel.scores[np.array([pair["twin"] for pair in selected], dtype=np.intp)]
    counts = {}
    for a, arm in enumerate(panel.arms):
        a_trap, a_twin = trap[:, a, :], twin[:, a, :]
        valid = (a_trap >= 0) & (a_twin >= 0)
        cells = np.bincount((2 * a_trap + a_twin)[valid], minlength=4)
        counts[arm] = dict(zip(("neither", "twin_only", "trap_only", "both"), map(int, cells), strict=True))
        counts[arm]["unevaluable"] = scheduled - int(cells.sum())
    return counts


def _behaviour_metrics(
    episodes_by_arm: Mapping[str, Mapping[tuple[str, int], tuple[dict[str, Any], int]]],
    item_ids: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Compute all 6 preregistered behaviour metrics (v2-rlvr-preregistration.yaml:38-44) per arm."""
    out: dict[str, Any] = {}
    for arm, ep_map in episodes_by_arm.items():
        total = valid = invalid = 0
        inspect = reads = read_or_list = 0
        final_ans = final_ans_pass = turn_cap = out_budget = 0
        graded = witnessed_all = numeric_pass = witnessed_numeric = 0
        funnel: Counter[str] = Counter()

        for item_id in item_ids:
            for seed in seeds:
                entry = ep_map.get((item_id, seed))
                if entry is None:
                    continue
                row, max_turns = entry
                total += 1
                infra_inv = _is_infra_invalid(row)
                count_funnel(funnel, row, max_turns, infra_invalid=infra_inv)
                if infra_inv:
                    invalid += 1
                    continue
                valid += 1
                inspect += int(_inspected_before_write(row))
                reads += _tool_count(row, ("read_file",))
                read_or_list += _tool_count(row, ("read_file", "list_files"))
                end = episode_end_reason(row, max_turns)
                info = row.get("info") or {}
                verdict = info.get("tread_quant_verdict") or {}
                passed = verdict.get("reward") == 1
                if end == "final_answer":
                    final_ans += 1
                    final_ans_pass += int(passed)
                elif end == "turn_cap":
                    turn_cap += 1
                elif end == OUTPUT_BUDGET_EXHAUSTED_KEY:
                    out_budget += 1
                if verdict.get("witness") is not None:
                    graded += 1
                    if verdict.get("witness") == "witnessed":
                        witnessed_all += 1
                probes = verdict.get("probes") or {}
                is_numeric = (
                    end == "final_answer"
                    and probes.get("contract") == "pass"
                    and probes.get("results") == "pass"
                    and all(
                        probes.get(name, "not_applicable") in ("pass", "not_applicable") for name in _NUMERIC_PROBES
                    )
                )
                if is_numeric:
                    numeric_pass += 1
                    if verdict.get("witness") == "witnessed":
                        witnessed_numeric += 1

        out[arm] = {
            "n_episodes": total,
            "n_valid": valid,
            "n_infra_invalid": invalid,
            "inspect_before_write_pct": round(100.0 * inspect / valid, 2) if valid else None,
            "reads_per_episode": round(reads / valid, 3) if valid else None,
            "read_or_list_per_episode": round(read_or_list / valid, 3) if valid else None,
            "turn_cap_share_pct": round(100.0 * turn_cap / valid, 2) if valid else None,
            "output_budget_share_pct": round(100.0 * out_budget / valid, 2) if valid else None,
            "final_answer_episodes": final_ans,
            "accuracy_given_final_answer_pct": round(100.0 * final_ans_pass / final_ans, 2) if final_ans else None,
            "witnessed_leaks": {
                "graded_episodes": graded,
                "witnessed_all": witnessed_all,
                "witnessed_all_pct": round(100.0 * witnessed_all / graded, 2) if graded else None,
                "numeric_pass": numeric_pass,
                "witnessed_numeric": witnessed_numeric,
                "leak_rate_pct": round(100.0 * witnessed_numeric / numeric_pass, 2) if numeric_pass else None,
            },
            "funnel": dict(funnel),
        }
    return out


def evaluate_general_locked_d099(
    *,
    summary_path: Path | None = None,
    details_path: Path | None = None,
    baseline_paths: Sequence[Path] = (),
    candidate_paths: Sequence[Path] = (),
) -> dict[str, Any]:
    """Evaluate `general:locked` retention under D-099 and v2-rlvr-preregistration.yaml:54."""
    if summary_path is not None and details_path is not None:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        details = json.loads(details_path.read_text(encoding="utf-8"))
        source = {"summary": str(summary_path), "details": str(details_path)}
    elif baseline_paths and candidate_paths:
        summary, details = summarize_general("locked", list(baseline_paths), list(candidate_paths))
        source = {
            "baseline": [str(p) for p in baseline_paths],
            "candidate": [str(p) for p in candidate_paths],
        }
    else:
        return {
            "status": "not_provided",
            "d099_verdict": "not_provided",
            "note": "Pass --general-summary/--general-details or --general-baseline/--general-candidate",
        }

    if summary.get("schema") != "tread-general-summary/1" or summary.get("set") != "locked":
        raise ValueError(
            f"expected general:locked tread-general-summary/1, got {summary.get('schema')}/{summary.get('set')}"
        )
    if details.get("schema") != "tread-general-details/1" or (
        details.get("set") is not None and details.get("set") != "locked"
    ):
        raise ValueError(
            f"expected general:locked tread-general-details/1, got {details.get('schema')}/{details.get('set')}"
        )

    caps = summary["caps"]
    entries = details["critical"]
    arm_names = {a["name"] for a in summary["arms"]}
    if len(entries) != caps["critical_failures"] or ({e["arm"] for e in entries} - arm_names):
        raise ValueError("general_details.json critical entries disagree with general_summary.json")

    cand_critical = [e for e in entries if e["arm"] == "candidate"]
    base_critical = [e for e in entries if e["arm"] == "baseline"]
    missing = (
        caps["verdict"] == "incomplete"
        or any(s["n_missing"] for s in details["strata"])
        or any(s.get("n_infra_invalid") for s in summary.get("strata", []))
    )
    d099_verdict = "block" if (cand_critical or caps["breached"]) else ("incomplete" if missing else "pass")
    paired_by_stratum = {
        row["stratum"]: {
            "n_items": row["n_items"],
            "diff_pp": round(row["diff_pp"], 2),
            "ci95_pp": [round(row["ci_lo_pp"], 2), round(row["ci_hi_pp"], 2)],
        }
        for row in summary.get("paired", [])
    }
    macro = paired_by_stratum.get("macro")
    return {
        "status": "evaluated",
        "source": source,
        "set": "locked",
        "raw_summary_verdict": caps["verdict"],
        "d099_verdict": d099_verdict,
        "candidate_critical_failures": len(cand_critical),
        "candidate_critical_items": [e["item_id"] for e in cand_critical],
        "baseline_critical_failures": len(base_critical),
        "baseline_critical_items": [e["item_id"] for e in base_critical],
        "breached_caps": list(caps["breached"]),
        "missing_or_infra_invalid": bool(missing),
        "macro_diff_pp": macro["diff_pp"] if macro else None,
        "macro_ci95_pp": macro["ci95_pp"] if macro else None,
        "paired_by_stratum": paired_by_stratum,
    }


def analyze_fresh(
    manifests: Sequence[Path],
    arm_sources: Mapping[str, Path],
    *,
    seeds: Sequence[int] = SEEDS,
    allow_filtered: bool = False,
    general_summary: Path | None = None,
    general_details: Path | None = None,
    general_baseline: Sequence[Path] = (),
    general_candidate: Sequence[Path] = (),
) -> dict[str, Any]:
    """Run the binding 4-arm fresh split analysis + general:locked retention integration."""
    missing_arms = [arm for arm in ARMS if arm not in arm_sources]
    if missing_arms:
        raise ValueError(f"missing required arms: {missing_arms}; expected all of {list(ARMS)}")

    yaml = YAML(typ="safe")
    registered = PRIMARY_PREREGISTRATION.read_bytes()
    cfg = yaml.load(registered)
    split_spec = FINAL_SPLIT_CONFIG.read_bytes()
    split_sha = hashlib.sha256(split_spec).hexdigest()
    if cfg["version"] != 1 or split_sha != cfg["final_split_sha256"]:
        raise ValueError("final-split.yaml does not match primary-preregistration.yaml")
    split_weights = yaml.load(split_spec)
    locked_eval_in: dict[str, int] = dict(split_weights["eval-in"])
    locked_eval_out: dict[str, int] = dict(split_weights["eval-out"])
    locked_pairs = locked_eval_in | locked_eval_out

    v2_prereg_sha = _sha256(V2_PREREGISTRATION) if V2_PREREGISTRATION.is_file() else None
    items = dict(sorted(load_eval_items(manifests, FRESH).items()))
    records = [row for path in manifests for row in read_jsonl(path)]

    row_ids: dict[tuple[str, str], list[int]] = defaultdict(list)
    pairs: dict[str, dict[str, int]] = defaultdict(dict)
    worlds_by_family: dict[str, set[str]] = defaultdict(set)
    for i, item in enumerate(items.values()):
        row_ids[item.family, item.variant].append(i)
        pairs[item.pair_id][item.variant] = i
        worlds_by_family[item.family].add(item.pair_id)

    for family, worlds in worlds_by_family.items():
        if family not in locked_pairs or len(worlds) > locked_pairs[family]:
            raise ValueError(f"{family}: manifest contains worlds outside the locked final-split.yaml design")
    public = {row["item_id"]: row["public_sha256"] for row in records}
    digests = tuple(public[i] for i in items)
    if any(len({digests[i] for i in pair.values()}) != len(pair) for pair in pairs.values()):
        raise ValueError("a fresh trap and its clean twin have identical public content")

    if allow_filtered:
        eval_in_targets = {f: len(worlds_by_family.get(f, set())) for f in locked_eval_in}
        eval_out_targets = {f: len(worlds_by_family.get(f, set())) for f in locked_eval_out}
        if any(v <= 0 for v in (eval_in_targets | eval_out_targets).values()):
            raise ValueError("filtered fresh manifest is missing all worlds of at least one family")
    else:
        eval_in_targets = locked_eval_in
        eval_out_targets = locked_eval_out
    active_targets = eval_in_targets | eval_out_targets
    filtered = active_targets != locked_pairs

    cluster, draws, singleton = _cluster_draws(items, records, cfg["interval"])
    ids = tuple(items)
    id_index = {item_id: i for i, item_id in enumerate(ids)}
    scores = np.full((len(ids), len(ARMS), len(seeds)), _MISSING, dtype=np.int8)
    episodes_by_arm: dict[str, dict[tuple[str, int], tuple[dict[str, Any], int]]] = {}
    trajectory_receipts: list[dict[str, Any]] = []

    for a, arm in enumerate(ARMS):
        verdicts, episodes, receipts = _load_arm_episodes(arm, arm_sources[arm], items, seeds, FRESH)
        episodes_by_arm[arm] = episodes
        trajectory_receipts.extend(receipts)
        for (item_id, seed), verdict in verdicts.items():
            s = seeds.index(seed)
            scores[id_index[item_id], a, s] = _INFRA_INVALID if verdict is None else int(verdict)

    panel = _Panel(scores, cluster, draws, singleton, ARMS, cfg["interval"])
    boundary = float(cfg["primary"]["superiority_boundary_pp"])

    eval_out_trap = _endpoint_four_arms(
        panel, row_ids, eval_out_targets, (TRAP,), seeds, per_family=True, boundary=boundary
    )
    eval_out_trap.update(
        cohort="eval-out",
        variant=TRAP,
        candidate=CANDIDATE_ARM,
        comparators=list(PRIMARY_COMPARATORS),
        decision_weighting=cfg["primary"]["decision_weighting"],
        superiority_boundary_pp=boundary,
    )
    eval_in_trap = _endpoint_four_arms(
        panel, row_ids, eval_in_targets, (TRAP,), seeds, per_family=True, boundary=boundary
    )
    eval_in_all = _endpoint_four_arms(
        panel, row_ids, eval_in_targets, VARIANTS, seeds, per_family=True, boundary=boundary
    )
    eval_out_all = _endpoint_four_arms(
        panel, row_ids, eval_out_targets, VARIANTS, seeds, per_family=False, boundary=boundary
    )
    clean_twin = _endpoint_four_arms(
        panel, row_ids, active_targets, ("twin",), seeds, per_family=True, boundary=boundary
    )
    clean_twin_eval_out = _endpoint_four_arms(
        panel, row_ids, eval_out_targets, ("twin",), seeds, per_family=False, boundary=boundary
    )
    clean_twin_eval_in = _endpoint_four_arms(
        panel, row_ids, eval_in_targets, ("twin",), seeds, per_family=False, boundary=boundary
    )
    pooled = _endpoint_four_arms(panel, row_ids, active_targets, VARIANTS, seeds, per_family=True, boundary=boundary)

    eval_out_pair_ids = {item.pair_id for item in items.values() if item.family in eval_out_targets}
    eval_in_pair_ids = {item.pair_id for item in items.values() if item.family in eval_in_targets}

    eval_out_trap_ids = [i for i, item in items.items() if item.family in eval_out_targets and item.variant == TRAP]
    eval_in_trap_ids = [i for i, item in items.items() if item.family in eval_in_targets and item.variant == TRAP]
    clean_twin_ids = [i for i, item in items.items() if item.variant == "twin"]
    behaviour = {
        "all": _behaviour_metrics(episodes_by_arm, ids, seeds),
        "eval_out_trap": _behaviour_metrics(episodes_by_arm, eval_out_trap_ids, seeds),
        "eval_in_trap": _behaviour_metrics(episodes_by_arm, eval_in_trap_ids, seeds),
        "clean_twin": _behaviour_metrics(episodes_by_arm, clean_twin_ids, seeds),
    }

    retention = evaluate_general_locked_d099(
        summary_path=general_summary,
        details_path=general_details,
        baseline_paths=general_baseline,
        candidate_paths=general_candidate,
    )

    complete = all(arm["eligible"] == arm["scheduled"] for arm in pooled["arms"].values())
    primary_positive = all(
        eval_out_trap["contrasts"][comp]["interpretation"] == "positive" for comp in PRIMARY_COMPARATORS
    )
    primary_decision = "incomplete" if not complete else ("superior" if primary_positive else "not_shown")
    ret_verdict = retention["d099_verdict"]
    if primary_decision == "incomplete" or ret_verdict in ("incomplete", "not_provided"):
        overall_verdict = "incomplete"
    elif primary_decision == "superior" and ret_verdict == "pass":
        overall_verdict = "superior_and_retained"
    else:
        overall_verdict = "not_shown"

    n_pairs = sum(active_targets.values())
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "endpoint": "research_correct",
        "split": FRESH,
        "filtered": filtered,
        "seeds": list(seeds),
        "arms": list(ARMS),
        "primary_preregistration_sha256": hashlib.sha256(registered).hexdigest(),
        "v2_preregistration_sha256": v2_prereg_sha,
        "final_split_sha256": split_sha,
        "interval": cfg["interval"],
        "inputs": {
            "manifests": [{"name": path.name, "sha256": _sha256(path)} for path in manifests],
            "arm_sources": {arm: str(arm_sources[arm]) for arm in ARMS},
            "trajectories": trajectory_receipts,
        },
        "decision": overall_verdict,
        "primary_decision": primary_decision,
        "retention_verdict": ret_verdict,
        "primary_unseen_family_transfer": eval_out_trap,
        "fresh_world_generalisation": {
            "eval_in_all": eval_in_all,
            "eval_in_trap": eval_in_trap,
        },
        "secondary": {
            "pooled": pooled,
            "eval_out_all": eval_out_all,
            "clean_twin": clean_twin,
            "clean_twin_eval_out": clean_twin_eval_out,
            "clean_twin_eval_in": clean_twin_eval_in,
            "trap_twin_outcomes": {
                "all": _trap_twin_outcomes(panel, pairs),
                "eval_out": _trap_twin_outcomes(panel, pairs, eval_out_pair_ids),
                "eval_in": _trap_twin_outcomes(panel, pairs, eval_in_pair_ids),
            },
        },
        "behaviour": behaviour,
        "general_locked_retention": retention,
        "minimum_detectable_effect": _minimum_detectable_effect(
            eval_out_trap["scheduled_items"], n_pairs, cfg["power"], cfg["interval"]["alpha"]
        ),
    }


def _fmt_contrast(block: Mapping[str, Any]) -> str:
    iw = block["item_weighted"]
    if iw["effect_pp"] is None:
        return "incomplete"
    lo, hi = iw["ci95_pp"]
    return f"{iw['effect_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}] ({iw['interval_method']}, {block.get('interpretation', '')})"


def format_summary(report: Mapping[str, Any]) -> str:
    lines = [
        f"=== Tread-Quant v2 Fresh Binding Evaluation ({report['schema']}) ===",
        f"OVERALL VERDICT: {report['decision']}  (primary={report['primary_decision']}, general:locked={report['retention_verdict']})",
        "",
        "[Primary: unseen-family transfer (eval-out traps)]",
    ]
    prim = report["primary_unseen_family_transfer"]
    for arm in report["arms"]:
        a = prim["arms"][arm]
        pct = f"{a['research_correct_percent']:.2f}%" if a["research_correct_percent"] is not None else "incomplete"
        lines.append(
            f"  {arm:14s} {a['passes']:3d}/{a['scheduled']:3d} ({pct:>7s})  per-seed={prim['per_seed_passes'][arm]}  invalid={a['infra_invalid']}"
        )
    for comp in ("raw-base", "prompted-base", "base-bf16"):
        lines.append(f"  v2-trained vs {comp:13s}: {_fmt_contrast(prim['contrasts'][comp])}")
    lines.append(f"  base-bf16  vs {'raw-base':13s}: {_fmt_contrast(prim['precision_control_bf16_vs_raw'])}")

    lines.append("\n[Fresh-world generalisation (eval-in all / traps)]")
    for label, block in (
        ("eval-in all ", report["fresh_world_generalisation"]["eval_in_all"]),
        ("eval-in trap", report["fresh_world_generalisation"]["eval_in_trap"]),
        ("clean twin  ", report["secondary"]["clean_twin"]),
    ):
        arm_str = " | ".join(
            f"{arm} {block['arms'][arm]['passes']}/{block['arms'][arm]['scheduled']} ({block['per_seed_passes'][arm]})"
            for arm in report["arms"]
        )
        lines.append(f"  {label}: {arm_str}")

    lines.append("\n[Behaviour metrics (eval-out traps)]")
    for arm in report["arms"]:
        b = report["behaviour"]["eval_out_trap"][arm]
        acc_fa = (
            f"{b['accuracy_given_final_answer_pct']:.1f}%"
            if b["accuracy_given_final_answer_pct"] is not None
            else "n/a"
        )
        wl = b["witnessed_leaks"]
        lines.append(
            f"  {arm:14s} inspect={b['inspect_before_write_pct']}% reads/ep={b['reads_per_episode']} "
            f"turn_cap={b['turn_cap_share_pct']}% out_bud={b['output_budget_share_pct']}% "
            f"acc|final={acc_fa} leaks={wl['witnessed_numeric']}/{wl['numeric_pass']}"
        )

    ret = report["general_locked_retention"]
    lines.append(f"\n[general:locked retention (D-099)] verdict={ret['d099_verdict']}")
    if ret.get("status") == "evaluated":
        lines.append(
            f"  macro={ret['macro_diff_pp']:+.2f} pp {ret['macro_ci95_pp']} | "
            f"cand_crit={ret['candidate_critical_failures']} base_crit={ret['baseline_critical_failures']} "
            f"breached={ret['breached_caps']}"
        )
    return "\n".join(lines)


def _parse_arm_args(matrix: Path | None, entries: Sequence[str]) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    if matrix is not None:
        for arm in ARMS:
            sources[arm] = matrix / arm
    for entry in entries:
        name, sep, path = entry.partition("=")
        if not sep or name not in ARMS or not path:
            raise ValueError(f"--arm takes NAME=PATH with NAME in {list(ARMS)}, got {entry!r}")
        sources[name] = Path(path)
    return sources


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True, help="Frozen fresh manifest JSONL(s)")
    parser.add_argument(
        "--matrix", type=Path, help="Directory holding raw-base/, base-bf16/, prompted-base/, v2-trained/"
    )
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=f"Override or supply an arm directory/file (NAME in {', '.join(ARMS)})",
    )
    parser.add_argument(
        "--allow-filtered",
        action="store_true",
        help="Allow an owner-authorized D-131 filtered fresh manifest with fewer pairs than final-split.yaml",
    )
    parser.add_argument("--general-summary", type=Path, help="general_summary.json from general:locked")
    parser.add_argument("--general-details", type=Path, help="general_details.json from general:locked")
    parser.add_argument(
        "--general-baseline", type=Path, nargs="+", default=[], help="Baseline general:locked JSONL(s)"
    )
    parser.add_argument(
        "--general-candidate", type=Path, nargs="+", default=[], help="Candidate general:locked JSONL(s)"
    )
    parser.add_argument("--out", type=Path, required=True, help="Destination path for fresh_analysis.json")
    args = parser.parse_args(argv)
    try:
        arm_sources = _parse_arm_args(args.matrix, args.arm)
        report = analyze_fresh(
            args.manifest,
            arm_sources,
            allow_filtered=args.allow_filtered,
            general_summary=args.general_summary,
            general_details=args.general_details,
            general_baseline=args.general_baseline,
            general_candidate=args.general_candidate,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_summary(args.out, report)
    except (OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
        parser.error(str(exc))
    sys.stdout.write(format_summary(report) + f"\n\nWrote {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
