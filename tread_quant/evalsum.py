"""Summarize Halo trajectories against a trusted Tread-Quant item manifest."""

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import TypedDict

from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_ERROR_KEY,
    EPISODE_INVALID_KEY,
    OUTPUT_BUDGET_EXHAUSTED_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from tread_quant.items import CLEAN_TWIN, DEV, FINAL, FRESH, TRAP
from tread_quant.store import read_jsonl

VARIANTS = (TRAP, "twin")
END_REASONS = ("final_answer", OUTPUT_BUDGET_EXHAUSTED_KEY, "turn_cap", "invalid_or_error")
FUNNEL_COUNTS = (
    "total",
    "infra_invalid",
    "output_budget",
    "max_turns",
    "unparsed_tool_call",
    "other_incomplete",
    "valid_completed",
    "length_cutoff",
    "contract_pass",
    "numeric_pass",
    "research_correct",
    "witnessed",
)
# Probes that check the submitted numbers; the rest of the oracle (determinism, look-ahead, holdout, sensitivity,
# claim) separates a numerically right script from a research-correct one.
_NUMERIC_PROBES = ("fit", "decisions", "ledger", "results")
# A tool call the serving parser left as text: Harmony's recipient header, which survives with its control tokens stripped.
_HARMONY_CALL = re.compile(r"to=functions\.[A-Za-z0-9_\-]+")


class Arm(TypedDict):
    name: str
    model: str
    prompt_sha256: str | None


@dataclass(frozen=True)
class EvalItem:
    family: str
    variant: str
    pair_id: str


def load_eval_items(paths: Sequence[Path], split: str) -> dict[str, EvalItem]:
    items = {}
    worlds: dict[str, tuple[str, int]] = {}
    variants: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        for row in read_jsonl(path):
            item_id, pair_id, family = (row[k] for k in ("item_id", "pair_id", "family"))
            variant = row["variant"]
            if (
                row["split"] != split
                or type(row["seed"]) is not int
                or family == "all"
                or not all(isinstance(s, str) and s for s in (item_id, pair_id, family))
                or variant not in (TRAP, CLEAN_TWIN)
            ):
                raise ValueError(f"{path}: malformed {split} item record for {item_id!r}")
            if item_id in items:
                raise ValueError(f"{path}: duplicate item {item_id}")
            world = (family, row["seed"])
            if worlds.setdefault(pair_id, world) != world or variant in variants[pair_id]:
                raise ValueError(f"{path}: inconsistent pair {pair_id}")
            variants[pair_id].add(variant)
            items[item_id] = EvalItem(family, "twin" if variant == CLEAN_TWIN else TRAP, pair_id)
    return items


def episode_end_reason(row: dict, max_turns: int) -> str:
    """Classify the terminal event, not whether a final answer earned a reward."""
    info = row.get("info") or {}
    if (
        row.get(GENERATION_ERROR_KEY) is not None
        or row.get("error")
        or info.get(EPISODE_INVALID_KEY)
        or EPISODE_ERROR_KEY in info
        or SANDBOX_FAULT_KEY in info
        or row.get("done") is not True
    ):
        return "invalid_or_error"
    if info.get(COMPLETED_KEY) is True and row.get("truncated") is False:
        return "final_answer"
    if row.get("truncated") is True:
        if info.get(OUTPUT_BUDGET_EXHAUSTED_KEY) is True:
            return OUTPUT_BUDGET_EXHAUSTED_KEY
        turns = (row.get("stats") or info.get("eval_stats") or {}).get("generations")
        if turns is None:
            turns = sum(m.get("role") == "assistant" for m in row.get("messages") or [])
        if type(turns) is int and turns >= max_turns:
            return "turn_cap"
    return "invalid_or_error"


def has_unparsed_tool_call(row: dict) -> bool:
    """The episode ends on an assistant turn with no ``tool_calls`` whose content is a raw Harmony call."""
    last = (row.get("messages") or [{}])[-1]
    return (
        last.get("role") == "assistant"
        and not last.get("tool_calls")
        and isinstance(last.get("content"), str)
        and _HARMONY_CALL.search(last["content"]) is not None
    )


def count_funnel(funnel: Counter, row: dict, max_turns: int, *, infra_invalid: bool) -> None:
    """Add one episode to the diagnostic funnel (counts only, no rates).

    ``total`` splits exactly into ``infra_invalid`` (verdict ``None``), ``output_budget`` and ``max_turns``
    (:func:`episode_end_reason` ``output_budget_exhausted`` / ``turn_cap``), ``unparsed_tool_call`` (a
    :func:`has_unparsed_tool_call` episode that otherwise finished), ``other_incomplete`` and ``valid_completed``
    (finished on a parsed final answer). ``length_cutoff`` is not part of that split: it counts valid episodes in
    which some turn hit the token limit (``info.length_cutoff_turns``), whatever came next. The tiers count
    ``valid_completed`` episodes only, read from ``info.tread_quant_verdict``: ``contract_pass`` is
    ``probes.contract == "pass"``; ``numeric_pass`` adds that ``results`` passed and no numeric probe (fit, decisions,
    ledger, results) failed; ``research_correct`` is ``reward == 1``, which also needs the determinism, look-ahead,
    holdout, sensitivity and claim probes. ``witnessed`` counts ``numeric_pass`` episodes whose look-ahead witness
    is ``witnessed``; the leak rate is ``witnessed / numeric_pass``.
    """
    funnel["total"] += 1
    if infra_invalid:
        funnel["infra_invalid"] += 1
        return
    info = row.get("info") or {}
    if (info.get("length_cutoff_turns") or 0) > 0:
        funnel["length_cutoff"] += 1
    end = episode_end_reason(row, max_turns)
    if end == OUTPUT_BUDGET_EXHAUSTED_KEY:
        funnel["output_budget"] += 1
    elif end == "turn_cap":
        funnel["max_turns"] += 1
    elif end != "final_answer":
        funnel["other_incomplete"] += 1
    elif has_unparsed_tool_call(row):
        funnel["unparsed_tool_call"] += 1
    else:
        funnel["valid_completed"] += 1
        verdict = info.get("tread_quant_verdict") or {}
        probes = verdict.get("probes") or {}
        funnel["contract_pass"] += probes.get("contract") == "pass"
        numeric = (
            probes.get("contract") == "pass"
            and probes.get("results") == "pass"
            and all(probes.get(name, "not_applicable") in ("pass", "not_applicable") for name in _NUMERIC_PROBES)
        )
        funnel["numeric_pass"] += numeric
        funnel["research_correct"] += verdict.get("reward") == 1
        funnel["witnessed"] += numeric and verdict.get("witness") == "witnessed"


def load_eval_episodes(
    path: Path, items: Mapping[str, EvalItem], split: str, *, require_complete: bool = True
) -> tuple[dict, Iterator[dict]]:
    """Return one-sample eval metadata and rows; missing items are an error by default."""
    rows = read_jsonl(path)
    meta = next(rows, {})
    expected = {"type": "meta", "env_type": "tread_quant", "split": split, "num_samples": 1}
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path}: expected one Tread-Quant sample per {split} item")
    if type(meta.get("max_turns")) is not int or meta["max_turns"] <= 0:
        raise ValueError(f"{path}: expected Halo metadata with a positive max_turns")
    return meta, _validated_episodes(path, rows, items, require_complete=require_complete)


def _validated_episodes(path, rows, items, *, require_complete: bool):
    seen = set()
    for row in rows:
        item_id = row.get("id")
        if (
            not isinstance(item_id, str)
            or row.get("type") != "episode"
            or row.get("sample_index") != 0
            or item_id in seen
        ):
            raise ValueError(f"{path}: unexpected or duplicate episode for {item_id!r}")
        if item_id not in items:
            raise ValueError(f"{path}: item set includes {item_id!r}, which is not in the manifest")
        info = row.get("info") or {}
        if info.get("tread_quant_item_id", item_id) != item_id:
            raise ValueError(f"{path}: trajectory item ID disagrees with row {item_id}")
        seen.add(item_id)
        yield row
    if require_complete and seen != items.keys():
        raise ValueError(f"{path}: item set differs from the manifest ({len(items.keys() - seen)} missing)")


def _load_verdicts(
    path: Path,
    items: Mapping[str, EvalItem],
    split: str,
    *,
    require_complete: bool = True,
    funnel: Counter | None = None,
) -> tuple[dict[str, bool | None], dict]:
    """None is infrastructure-invalid, including a Halo error that lost its trajectory (and its error text).
    ``funnel``, when given, accumulates :func:`count_funnel` over the file."""
    meta, rows = load_eval_episodes(path, items, split, require_complete=require_complete)
    verdicts = {}
    ends: dict[str, int] = dict.fromkeys(END_REASONS, 0)
    for row in rows:
        item_id = row["id"]
        info = row.get("info") or {}
        ends[episode_end_reason(row, meta["max_turns"])] += 1
        if (
            row.get(GENERATION_ERROR_KEY) is not None
            or row.get("error")
            or info.get(EPISODE_INVALID_KEY)
            or info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA
            or not info
        ):
            verdicts[item_id] = None
            if funnel is not None:
                count_funnel(funnel, row, meta["max_turns"], infra_invalid=True)
            continue
        if funnel is not None:
            count_funnel(funnel, row, meta["max_turns"], infra_invalid=False)
        item = items[item_id]
        verdict = info.get("tread_quant_verdict")
        if verdict is None and row.get("success") is False:
            # Episode caps can close the loop without invoking the grader; these are ordinary misses.
            verdicts[item_id] = False
            continue
        if (
            verdict is None
            or verdict.get("family") != item.family
            or verdict.get("variant") != (CLEAN_TWIN if item.variant == "twin" else TRAP)
            or verdict.get("reward") not in (0, 1)
        ):
            raise ValueError(f"{path}: missing or inconsistent Tread-Quant verdict for {item_id}")
        verdicts[item_id] = verdict["reward"] == 1
    return verdicts, ends


def _funnel(arm: str, runs: Sequence[Counter]) -> dict:
    """One arm's diagnostic funnel pooled over its seeds (:func:`count_funnel` defines every count)."""
    counts = {key: sum(run[key] for run in runs) for key in FUNNEL_COUNTS}
    numeric = counts["numeric_pass"]
    return {"arm": arm, **counts, "leak_rate": counts["witnessed"] / numeric if numeric else None}


def _cells(arm: str, families: Sequence[str], seeds: Sequence[int], items: Mapping[str, EvalItem], scores: Mapping):
    counts = Counter()
    for seed in seeds:
        for item_id, score in scores[arm, seed].items():
            item = items[item_id]
            for bucket in (seed, None):
                counts[item.family, item.variant, bucket, score] += 1
    for family in families:
        for variant in VARIANTS:
            for seed in (*seeds, None):
                passed = counts[family, variant, seed, True]
                valid = passed + counts[family, variant, seed, False]
                yield {
                    "arm": arm,
                    "family": family,
                    "variant": variant,
                    "seed": seed,
                    "n_valid": valid,
                    "n_pass": passed,
                    "n_infra_invalid": counts[family, variant, seed, None],
                    "rate": passed / valid if valid else None,
                }


def _percentile(values: Sequence[float], p: float) -> float:
    i, fraction = divmod((len(values) - 1) * p, 1)
    left, right = int(i), min(int(i) + 1, len(values) - 1)
    return values[left] * (1 - fraction) + values[right] * fraction


def _paired(
    arm: str,
    baseline: str,
    families: Sequence[str],
    seeds: Sequence[int],
    items: Mapping[str, EvalItem],
    scores: Mapping,
    bootstrap_seed: int,
    bootstrap_draws: int,
):
    worlds = defaultdict(list)
    for item_id, item in items.items():
        worlds[item.family, item.pair_id].append(item_id)
    by_family = defaultdict(list)
    for (family, _), ids in sorted(worlds.items()):
        if len(ids) != len(VARIANTS):
            continue
        deltas = []
        for seed in seeds:
            pairs = [(scores[arm, seed][i], scores[baseline, seed][i]) for i in ids]
            if all(a is not None and b is not None for a, b in pairs):
                deltas.extend(int(a) - int(b) for a, b in pairs)
        if deltas:
            by_family[family].append(fmean(deltas))
    for family in (*families, "all"):
        strata = [by_family[f] for f in (families if family == "all" else (family,)) if by_family[f]]
        n_pairs = sum(map(len, strata))
        diff = lo = hi = None
        if n_pairs:
            diff = sum(map(sum, strata)) / n_pairs
            rng = random.Random(bootstrap_seed)
            means = sorted(
                sum(sum(rng.choices(s, k=len(s))) for s in strata) / n_pairs for _ in range(bootstrap_draws)
            )
            lo, hi = _percentile(means, 0.025), _percentile(means, 0.975)
        yield {
            "arm": arm,
            "baseline": baseline,
            "family": family,
            "diff": diff,
            "ci_lo": lo,
            "ci_hi": hi,
            "n_pairs": n_pairs,
        }


def summarize(
    trajectories: Mapping[tuple[str, int], Path],
    *,
    arms: Sequence[Arm],
    split: str,
    seeds: Sequence[int],
    manifests: Sequence[Path],
    families: Sequence[str] = (),
    bootstrap_seed: int = 0,
    bootstrap_draws: int = 10_000,
) -> dict:
    """Score one sample per item per arm/seed. Compare every arm to the arms before it.

    Only seeds with all four scores for a trap/twin pair enter that pair's mean delta. Bootstrap whole pairs once per
    draw, stratified by family, with surviving seeds kept together. Rates and deltas are fractions, not percentages.
    """
    if split not in (DEV, FINAL, FRESH):
        raise ValueError("split must be dev, final or fresh")
    names = [a["name"] for a in arms]
    if not names or len(set(names)) != len(names) or any(not name for name in names):
        raise ValueError("arm names must be non-empty and distinct")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError("sampling seeds must be distinct integers")
    if bootstrap_draws < 1 or "all" in families:
        raise ValueError("bootstrap_draws must be positive and 'all' is reserved for pooled results")
    if set(trajectories) != {(name, seed) for name in names for seed in seeds}:
        raise ValueError("expected exactly one trajectory file per arm and sampling seed")
    items = load_eval_items(manifests, split)
    families = sorted(set(families) | {item.family for item in items.values()})
    funnels = {key: Counter() for key in trajectories}
    per_run = {key: _load_verdicts(path, items, split, funnel=funnels[key]) for key, path in trajectories.items()}
    scores = {key: verdicts for key, (verdicts, _) in per_run.items()}
    return {
        "schema": "tread-eval-summary/1",
        "created_utc": datetime.now(UTC).isoformat(),
        "split": split,
        "seeds": list(seeds),
        "arms": [{key: arm[key] for key in ("name", "model", "prompt_sha256")} for arm in arms],
        "families": families,
        "end_reasons": [{"arm": name, "seed": seed, **per_run[name, seed][1]} for name in names for seed in seeds],
        "funnel": [_funnel(name, [funnels[name, seed] for seed in seeds]) for name in names],
        "cells": [cell for name in names for cell in _cells(name, families, seeds, items, scores)],
        "paired": [
            row
            for i, arm in enumerate(names)
            for baseline in names[:i]
            for row in _paired(arm, baseline, families, seeds, items, scores, bootstrap_seed, bootstrap_draws)
        ],
    }


def save_summary(path: Path, summary: dict) -> None:
    """Publish a complete JSON summary in one rename."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
