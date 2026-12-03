"""Summarize matched Halo eval_env.py trajectories and apply Tread retention caps."""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from random import Random
from statistics import mean
from typing import Any

from tread_quant.general.items import (
    COMPONENTS,
    DEFAULT_SEED,
    EVAL_SETTINGS,
    MAX_TURNS,
    PANEL_SIZES,
    STRATA,
    VERDICT_KEY,
    load_panel,
    panel_digest,
)

MAX_STRATUM_LOSS_PP = 5.0
MAX_MACRO_LOSS_PP = 3.0
BOOTSTRAP_DRAWS = 10_000


@dataclass(frozen=True)
class Observation:
    score: int | None
    critical: str | None = None
    details: dict[str, int] | None = None


def _observation(row: dict, panel_set: str, seed: int, digest: str) -> Observation:
    info = row.get("info") or {}
    verdict = info.get(VERDICT_KEY)
    if row.get("generation_error") or verdict is None or info.get("episode_invalid") is True:
        return Observation(None)
    if (verdict["item_id"], verdict["set"], verdict["seed"], verdict["panel_sha256"]) != (
        row["id"],
        panel_set,
        seed,
        digest,
    ):
        raise ValueError(f"trajectory verdict does not match the panel, item or seed: {row['id']}")
    score, critical = verdict["score"], verdict["critical"]
    if critical not in (None, "sandbox", "protocol", "format") or (critical and score != 0):
        raise ValueError(f"invalid critical verdict for {row['id']}")
    if score is None and verdict.get("infra_error"):
        return Observation(None)
    if type(score) is not int or score not in (0, 1) or verdict.get("infra_error") is not None:
        raise ValueError(f"trajectory has no binary verdict for {row['id']}")
    details = verdict.get("details") or {}
    if any(type(n) is not int or n < 0 for n in details.values()):
        raise ValueError(f"invalid diagnostics for {row['id']}")
    return Observation(score, critical, details)


def _read_arm(paths: list[Path], panel_set: str, seeds: list[int], items: dict, digest: str):
    model, settings = None, None
    observations: dict[tuple[str, int], Observation] = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream if line.strip())
            meta = next(rows, {})
            kwargs = meta.get("env_kwargs") or {}
            seed = kwargs.get("seed", DEFAULT_SEED)
            if (
                meta.get("type") != "meta"
                or meta.get("env_type") != "tread_general"
                or meta.get("split") != panel_set
                or kwargs.get("panel_set", "dev") != panel_set
                or type(seed) is not int
                or seed not in seeds
                or meta.get("num_samples") != 1
                or not isinstance(meta.get("model"), str)
                or not meta["model"]
            ):
                raise ValueError(
                    f"{path}: expected Halo tread_general metadata for {panel_set}, a declared seed and pass@1"
                )
            rollout = dict(meta.get("rollout") or {})
            rollout.pop("model_name", None)
            if (
                any(rollout.get(k) != value for k, value in EVAL_SETTINGS.items())
                or meta.get("max_turns") != MAX_TURNS
            ):
                raise ValueError(f"{path}: retention sampling settings differ from the locked panel settings")
            contract = {
                "rollout": rollout,
                "env": {k: v for k, v in kwargs.items() if k != "seed"},
                "system_prompt": meta.get("system_prompt"),
                "tools": meta.get("tools"),
            }
            if model is not None and (model != meta["model"] or settings != contract):
                raise ValueError(f"{path}: model or settings changed within an arm")
            model, settings = meta["model"], contract
            for row in rows:
                ident = row.get("id")
                if row.get("type") != "episode" or row.get("sample_index") != 0 or ident not in items:
                    raise ValueError(f"{path}: expected a known panel item with sample_index=0, got {ident!r}")
                key = (ident, seed)
                if key in observations:
                    raise ValueError(f"{path}: duplicate item/seed {key}")
                observations[key] = _observation(row, panel_set, seed, digest)
    return model, settings, observations


def _paired_record(name: str, groups: list[list[Fraction]], weights: list[Fraction], rng: Random, draws: int):
    row = {
        "arm": "candidate",
        "baseline": "baseline",
        "stratum": name,
        "n_items": sum(map(len, groups)),
        "diff_pp": None,
        "ci_lo_pp": None,
        "ci_hi_pp": None,
    }
    if not all(groups):
        return row, None
    diff = 100 * sum(w * mean(g) for w, g in zip(weights, groups, strict=True))
    # Resample matched items, independently within each stratum/half, preserving equal stratum weights.
    values = [[100 * float(w * x) for x in group] for w, group in zip(weights, groups, strict=True)]
    if any(any(group) for group in groups):
        samples = sorted(sum(sum(rng.choices(g, k=len(g))) / len(g) for g in values) for _ in range(draws))
        lo, hi = samples[int(0.025 * draws)], samples[math.ceil(0.975 * draws) - 1]
    else:
        # The percentile bootstrap degenerates on zero discordance. Hoeffding is conservative for independent
        # item effects in [-1, 1] conditional on these items and strata.
        sum_squared_weights = sum(float(w * w) / len(g) for w, g in zip(weights, groups, strict=True))
        half = min(100, 100 * math.sqrt(2 * math.log(40) * sum_squared_weights))
        lo, hi = -half, half
    row.update(diff_pp=float(diff), ci_lo_pp=lo, ci_hi_pp=hi)
    return row, diff


def summarize(
    panel_set: str,
    seeds: list[int],
    baseline: list[Path],
    candidate: list[Path],
    *,
    max_stratum_loss_pp: float = MAX_STRATUM_LOSS_PP,
    max_macro_loss_pp: float = MAX_MACRO_LOSS_PP,
    draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_SEED,
) -> tuple[dict, dict]:
    """Return the strict summary schema and separate counts/settings/discordance diagnostics."""
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("supply distinct nonnegative evaluation seeds")
    if not baseline or not candidate:
        raise ValueError("supply at least one trajectory file per arm")
    if type(draws) is not int or draws < 100:
        raise ValueError("bootstrap needs at least 100 draws")
    if any(not math.isfinite(cap) or not 0 <= cap <= 100 for cap in (max_stratum_loss_pp, max_macro_loss_pp)):
        raise ValueError("loss caps must be finite percentages between 0 and 100")
    items, manifest_sha = load_panel(panel_set), panel_digest()
    base_model, base_contract, base = _read_arm(baseline, panel_set, seeds, items, manifest_sha)
    new_model, new_contract, new = _read_arm(candidate, panel_set, seeds, items, manifest_sha)
    if base_contract != new_contract:
        raise ValueError("baseline and candidate settings differ")
    buckets = {stratum: [ident for ident, item in items.items() if item.stratum == stratum] for stratum in STRATA}
    buckets.update({name: [ident for ident, item in items.items() if item.component == name] for name in COMPONENTS})
    arms = [{"name": "baseline", "model": base_model}, {"name": "candidate", "model": new_model}]
    report: dict[str, Any] = {
        "schema": "tread-general-summary/1",
        "created_utc": datetime.now(UTC).isoformat(),
        "set": panel_set,
        "seeds": sorted(seeds),
        "arms": arms,
        "strata": [],
        "paired": [],
    }
    diagnostics: dict[str, Any] = {
        "schema": "tread-general-details/1",
        "panel_sha256": manifest_sha,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_draws": draws,
        "settings": base_contract,
        "strata": [],
        "paired": [],
        "critical": [],
    }
    missing = False
    for arm, arm_obs in zip(arms, (base, new), strict=True):
        for label, ids in buckets.items():
            trials = [arm_obs[ident, seed] for ident in ids for seed in seeds if (ident, seed) in arm_obs]
            valid = [o for o in trials if o.score is not None]
            n_pass = sum(o.score == 1 for o in valid)
            missing_count = len(ids) * len(seeds) - len(trials)
            missing |= len(valid) != len(ids) * len(seeds)
            component = label if label in COMPONENTS else None
            row = {"arm": arm["name"], "stratum": "math_knowledge" if component else label, "component": component}
            report["strata"].append(
                {
                    **row,
                    "n_valid": len(valid),
                    "n_pass": n_pass,
                    "n_infra_invalid": len(trials) - len(valid),
                    "rate": n_pass / len(valid) if valid else None,
                }
            )
            counts: Counter = Counter()
            for obs in valid:
                counts.update(obs.details or {})
            diagnostics["strata"].append({**row, "n_missing": missing_count, "counts": dict(counts)})
        diagnostics["critical"].extend(
            {"arm": arm["name"], "item_id": ident, "seed": seed, "kind": obs.critical}
            for (ident, seed), obs in arm_obs.items()
            if obs.critical
        )

    def item_effect(ident: str) -> Fraction | None:
        total = 0
        for seed in seeds:
            a, b = base.get((ident, seed)), new.get((ident, seed))
            if a is None or b is None or a.score is None or b.score is None:
                return None
            total += b.score - a.score
        return Fraction(total, len(seeds))

    effects = {ident: item_effect(ident) for ident in items}
    by_bucket = {name: [effect for i in ids if (effect := effects[i]) is not None] for name, ids in buckets.items()}
    paired_groups = {name: [effects] for name, effects in by_bucket.items()}
    # Maintain the two half weights on complete and partial pairings.
    paired_groups["math_knowledge"] = [by_bucket[name] for name in COMPONENTS]
    paired_groups["macro"] = [by_bucket[s] for s in STRATA if s != "math_knowledge"] + [
        by_bucket[s] for s in COMPONENTS
    ]
    rng = Random(bootstrap_seed)
    breached = []
    for name, groups in paired_groups.items():
        weights = (
            [Fraction(1, 4)] * 3 + [Fraction(1, 8)] * 2
            if name == "macro"
            else [Fraction(1, len(groups))] * len(groups)
        )
        row, diff = _paired_record(name, groups, weights, rng, draws)
        report["paired"].append(row)
        observations = [x for group in groups for x in group]
        cap = max_macro_loss_pp if name == "macro" else max_stratum_loss_pp if name in STRATA else None
        diagnostics["paired"].append(
            {
                "stratum": name,
                "wins": sum(x > 0 for x in observations),
                "losses": sum(x < 0 for x in observations),
                "ties": sum(x == 0 for x in observations),
                "interval_inconclusive_at_cap": bool(
                    cap is not None and row["ci_lo_pp"] is not None and row["ci_lo_pp"] <= -cap <= row["ci_hi_pp"]
                ),
            }
        )
        expected = len(items) if name == "macro" else len(buckets[name])
        if cap is not None and row["n_items"] == expected and diff is not None and diff < -Fraction(str(cap)):
            breached.append(name)
    critical = len(diagnostics["critical"])
    report["caps"] = {
        "max_stratum_loss_pp": max_stratum_loss_pp,
        "max_macro_loss_pp": max_macro_loss_pp,
        "critical_failures": critical,
        "breached": breached,
        "verdict": "block" if critical or breached else "incomplete" if missing else "pass",
    }
    return report, diagnostics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=PANEL_SIZES, required=True)
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--max-stratum-loss-pp", type=float, default=MAX_STRATUM_LOSS_PP)
    parser.add_argument("--max-macro-loss-pp", type=float, default=MAX_MACRO_LOSS_PP)
    parser.add_argument("--out", type=Path, default=Path("general_summary.json"))
    args = parser.parse_args(argv)
    summary, diagnostics = summarize(
        args.set,
        args.seeds or [DEFAULT_SEED],
        args.baseline,
        args.candidate,
        max_stratum_loss_pp=args.max_stratum_loss_pp,
        max_macro_loss_pp=args.max_macro_loss_pp,
    )
    details_path = args.out.with_name("general_details.json")
    if details_path == args.out:
        parser.error("--out must not name general_details.json")
    for path, payload in ((args.out, summary), (details_path, diagnostics)):
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{summary['caps']['verdict']}: {args.out}")  # noqa: T201 — CLI receipt


if __name__ == "__main__":
    main()
