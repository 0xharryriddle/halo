"""Analyze locked final trajectories without substituting the pooled eval summary."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
from ruamel.yaml import YAML, YAMLError

from scripts.tread.eval_matrix import METHODOLOGY_SHA256, RECEIPT_FILE
from tread_quant.evalsum import VARIANTS, EvalItem, _load_verdicts, load_eval_items, save_summary
from tread_quant.refresh import connected_lineages
from tread_quant.store import read_jsonl

_CONFIGS = Path(__file__).with_name("configs")
PRIMARY_PREREGISTRATION = _CONFIGS / "primary-preregistration.yaml"
_MATRIX_RECEIPTS = {RECEIPT_FILE: "tread-eval-run/1", "eval_summary.json": "tread-eval-summary/1"}
_MISSING, _INFRA_INVALID = -2, -1
# Do not turn floating-point cancellation into a confidence bound strictly above zero.
_PP_DECIMALS = 12


@dataclass(frozen=True)
class _Panel:
    scores: np.ndarray
    cluster: np.ndarray
    draws: np.ndarray
    singleton: np.ndarray
    arms: tuple[str, ...]
    interval: dict


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _load_matrix_receipts(matrix: Path, arms: tuple[str, ...], seeds: Sequence[int], split: str) -> tuple[list, dict]:
    reference = None
    hashes = {}
    for name, schema in _MATRIX_RECEIPTS.items():
        try:
            data = (matrix / name).read_bytes()
        except FileNotFoundError:
            continue
        receipt = json.loads(data)
        recorded = receipt.get("arms", [])
        recorded_seeds = receipt.get("seeds")
        if (
            receipt.get("schema") != schema
            or receipt.get("split") != split
            or recorded_seeds != seeds
            or any(type(seed) is not int for seed in recorded_seeds)
            or tuple(entry["name"] for entry in recorded) != arms
        ):
            raise ValueError(f"{name} does not describe the locked {split} arm/seed schedule")
        raw, prompted, trained = recorded
        if (
            raw["model"] != prompted["model"]
            or raw["prompt_sha256"] is not None
            or prompted["prompt_sha256"] != METHODOLOGY_SHA256
            or trained["prompt_sha256"] is not None
        ):
            raise ValueError(f"{name}: only the matched prompted base may use the frozen methodology prompt")
        if reference is not None and reference != recorded:
            raise ValueError("eval-plan.json and eval_summary.json disagree on arm identity")
        reference = recorded
        hashes[name] = hashlib.sha256(data).hexdigest()
    if reference is None:
        raise ValueError("expected an eval-plan.json or eval_summary.json identifying the matrix arms and seeds")
    return reference, hashes


def _load_scores(matrix: Path, items: Mapping[str, EvalItem], arms: tuple[str, ...], seeds: Sequence[int], split: str):
    ids = tuple(items)
    index = {item_id: i for i, item_id in enumerate(ids)}
    scores = np.full((len(ids), len(arms), len(seeds)), _MISSING, dtype=np.int8)
    runs = []
    for a, arm in enumerate(arms):
        for s, seed in enumerate(seeds):
            path = matrix / arm / f"seed-{seed}.jsonl"
            try:
                verdicts, ends = _load_verdicts(path, items, split, require_complete=False)
            except FileNotFoundError:
                verdicts, ends, digest = {}, None, None
            else:
                digest = _sha256(path)
            for item_id, verdict in verdicts.items():
                scores[index[item_id], a, s] = _INFRA_INVALID if verdict is None else int(verdict)
            runs.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "sha256": digest,
                    "end_reasons": ends,
                    "missing_item_ids": [i for i in ids if i not in verdicts],
                    "infra_invalid_item_ids": [i for i in ids if i in verdicts and verdicts[i] is None],
                }
            )
    return scores, runs


def _cluster_draws(items: Mapping[str, EvalItem], records: list[dict], rule: dict):
    lineages = connected_lineages(records)
    index = {cluster: i for i, cluster in enumerate(sorted(set(lineages.values())))}
    cluster = np.array([index[lineages[item_id]] for item_id in items], dtype=np.intp)
    families = [set() for _ in index]
    for c, item in zip(cluster, items.values(), strict=True):
        families[c].add(item.family)
    strata = defaultdict(list)
    for c, members in enumerate(families):
        strata[tuple(sorted(members))].append(c)
    rng = np.random.Generator(np.random.PCG64(rule["seed"]))
    draws = np.empty((rule["draws"], len(index)))
    singleton = np.zeros(len(index), dtype=bool)
    # One multiplicity per component, including components that link different families or variants.
    for _, columns in sorted(strata.items()):
        n = len(columns)
        if n == 1:
            draws[:, columns[0]] = 1
            singleton[columns[0]] = True
        else:
            draws[:, columns] = rng.multinomial(n, [1 / n] * n, size=rule["draws"])
    return cluster, draws, singleton


def _arm_accuracy(scores: np.ndarray, scheduled: int) -> dict:
    eligible = int(np.count_nonzero(scores >= 0))
    passes = int(np.count_nonzero(scores == 1))
    invalid = int(np.count_nonzero(scores == _INFRA_INVALID))
    return {
        "scheduled": scheduled,
        "eligible": eligible,
        "passes": passes,
        "misses": eligible - passes,
        "missing": scheduled - eligible - invalid,
        "infra_invalid": invalid,
        "research_correct_percent": 100 * passes / scheduled if eligible == scheduled else None,
    }


def _effect(totals, boot_means, counts, share, discordant_clusters, panel: _Panel) -> dict:
    family_mass = counts / counts.sum(axis=0)
    mass = family_mass @ share
    mass_squared = mass @ mass
    effective = 1 / mass_squared
    point = float(totals @ share)
    rule = panel.interval
    conditional = bool(
        np.any(panel.singleton & (mass > 0))
        or effective < rule["min_effective_clusters"]
        or np.any((family_mass**2).sum(axis=0) > 1 / rule["min_effective_clusters"])
    )
    alpha = rule["alpha"]
    method = rule["fallback"]
    if not conditional and discordant_clusters >= rule["min_discordant_clusters"]:
        lo, hi = np.quantile(np.einsum("df,f->d", boot_means, share), [alpha / 2, 1 - alpha / 2], method="linear")
        if round(100 * lo, _PP_DECIMALS) < round(100 * hi, _PP_DECIMALS):
            method = rule["method"]
    if method == rule["fallback"]:
        # Each independent component mean is in [-1, 1]; its fixed mass scales that full range.
        radius = sqrt(2 * log(2 / alpha) * mass_squared)
        lo, hi = max(-1.0, point - radius), min(1.0, point + radius)
    return {
        "effect_pp": round(100 * point, _PP_DECIMALS),
        "ci95_pp": [round(100 * float(bound), _PP_DECIMALS) for bound in (lo, hi)],
        "interval_method": method,
        "effective_clusters": float(effective),
        "scope": "conditional_on_lineages" if conditional else "fixed_families",
    }


def _slice(panel: _Panel, groups: Sequence[np.ndarray], targets: Sequence[int]) -> dict:
    rows = np.concatenate(groups)
    scores, cluster = panel.scores[rows], panel.cluster[rows]
    n_items, n_seeds = sum(targets), scores.shape[2]
    scheduled = n_items * n_seeds
    complete_manifest = tuple(map(len, groups)) == tuple(targets)
    n_clusters = panel.draws.shape[1]
    counts = np.column_stack([np.bincount(panel.cluster[ids], minlength=n_clusters) for ids in groups])
    draw_counts = None
    n_present_clusters = int(np.count_nonzero(counts.any(axis=1)))
    effects = {}
    for a, name in enumerate(panel.arms[:-1]):
        trained, comparator = scores[:, -1, :], scores[:, a, :]
        matched = (trained >= 0) & (comparator >= 0)
        delta = trained - comparator
        discordant = matched & (delta != 0)
        n_discordant = int(np.unique(cluster[discordant.any(axis=1)]).size)
        wins = int(np.count_nonzero(discordant & (delta > 0)))
        losses = int(np.count_nonzero(discordant & (delta < 0)))
        available = int(np.count_nonzero(matched))
        complete = complete_manifest and available == scheduled
        item_weighted = equal_family = {
            "effect_pp": None,
            "ci95_pp": None,
            "interval_method": None,
            "effective_clusters": None,
            "scope": None,
        }
        if complete:
            if draw_counts is None:
                # Normalize each family by its resampled item count, not its locked population share.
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
        effects[name] = {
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
        }
    return {
        "scheduled_items": n_items,
        "manifest_items": len(rows),
        "arms": {name: _arm_accuracy(scores[:, a, :], scheduled) for a, name in enumerate(panel.arms)},
        "contrasts": effects,
    }


def _endpoint(panel: _Panel, row_ids: dict, targets: Mapping[str, int], variants: Sequence[str], *, per_family: bool):
    groups = {
        family: np.array([i for variant in variants for i in row_ids[family, variant]], dtype=np.intp)
        for family in sorted(targets)
    }
    scheduled = {name: targets[name] * len(variants) for name in groups}
    report = _slice(panel, list(groups.values()), list(scheduled.values()))
    if per_family:
        report["by_family"] = {f: _slice(panel, [indices], [scheduled[f]]) for f, indices in groups.items()}
    return report


def _trap_twin_outcomes(panel: _Panel, pairs: Mapping[str, dict[str, int]], scheduled: int) -> dict:
    complete = [pair for pair in pairs.values() if len(pair) == len(VARIANTS)]
    trap = panel.scores[np.array([pair["trap"] for pair in complete], dtype=np.intp)]
    twin = panel.scores[np.array([pair["twin"] for pair in complete], dtype=np.intp)]
    counts = {}
    for a, arm in enumerate(panel.arms):
        a_trap, a_twin = trap[:, a, :], twin[:, a, :]
        valid = (a_trap >= 0) & (a_twin >= 0)
        cells = np.bincount((2 * a_trap + a_twin)[valid], minlength=4)
        counts[arm] = dict(zip(("neither", "twin_only", "trap_only", "both"), map(int, cells), strict=True))
        counts[arm]["unevaluable"] = scheduled * panel.scores.shape[2] - int(cells.sum())
    return counts


def _minimum_detectable_effect(primary_units: int, pooled_units: int, power: dict, alpha: float) -> dict:
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power["target"])
    result = {
        "method": "paired_normal_approximation_per_contrast",
        "assumption": "independent units; variance of one seed-averaged paired difference, not of episode scores",
        "alpha_two_sided": alpha,
        "power": power["target"],
    }
    for key, units, unit in (("primary", primary_units, "trap_item"), ("pooled", pooled_units, "trap_twin_pair")):
        coefficient = 100 * z / sqrt(units)
        result[key] = {
            "units": units,
            "unit": unit,
            "pp_per_sqrt_unit_variance": coefficient,
            "sensitivity": [
                {"assumed_variance": v, "mde_pp": coefficient * sqrt(v)} for v in power["assumed_unit_variances"]
            ],
        }
    return result


def analyze_matrix(matrix: Path, manifests: Sequence[Path]) -> dict:
    """Read the final schedule and emit estimates only for completely paired, locked cohorts."""
    yaml = YAML(typ="safe")
    registered = PRIMARY_PREREGISTRATION.read_bytes()
    cfg = yaml.load(registered)
    split_spec = (_CONFIGS / "final-split.yaml").read_bytes()
    split_sha = hashlib.sha256(split_spec).hexdigest()
    if cfg["version"] != 1 or split_sha != cfg["final_split_sha256"]:
        raise ValueError("the locked final split does not match primary-preregistration.yaml")
    split_weights = yaml.load(split_spec)
    eval_in, eval_out = (split_weights[key] for key in ("eval-in", "eval-out"))
    locked_pairs = eval_in | eval_out
    primary_cfg, seeds, split = cfg["primary"], cfg["seeds"], cfg["split"]
    arms = (*primary_cfg["comparators"], primary_cfg["candidate"])
    recorded_arms, receipts = _load_matrix_receipts(matrix, arms, seeds, split)
    items = dict(sorted(load_eval_items(manifests, split).items()))
    records = [row for path in manifests for row in read_jsonl(path)]
    row_ids, pairs = defaultdict(list), defaultdict(dict)
    worlds_by_family = defaultdict(set)
    for i, item in enumerate(items.values()):
        row_ids[item.family, item.variant].append(i)
        pairs[item.pair_id][item.variant] = i
        worlds_by_family[item.family].add(item.pair_id)
    for family, worlds in worlds_by_family.items():
        if family not in locked_pairs or len(worlds) > locked_pairs[family]:
            raise ValueError(f"{family}: manifest contains worlds outside the locked final design")
    public = {row["item_id"]: row["public_sha256"] for row in records}
    digests = tuple(public[i] for i in items)
    if any(len({digests[i] for i in pair.values()}) != len(pair) for pair in pairs.values()):
        raise ValueError("a final trap and its clean twin have identical public content")
    cluster, draws, singleton = _cluster_draws(items, records, cfg["interval"])
    scores, runs = _load_scores(matrix, items, arms, seeds, split)
    panel = _Panel(scores, cluster, draws, singleton, arms, cfg["interval"])
    held_out = _endpoint(
        panel, row_ids, split_weights[primary_cfg["cohort"]], (primary_cfg["variant"],), per_family=True
    )
    held_out.update(
        {key: primary_cfg[key] for key in ("cohort", "variant", "decision_weighting", "superiority_boundary_pp")}
    )
    boundary = primary_cfg["superiority_boundary_pp"]
    for contrast in held_out["contrasts"].values():
        ci = contrast[primary_cfg["decision_weighting"]]["ci95_pp"]
        contrast["interpretation"] = (
            "incomplete"
            if ci is None
            else "positive"
            if ci[0] > boundary
            else "adverse"
            if ci[1] < boundary
            else "inconclusive"
        )
    n_pairs = sum(locked_pairs.values())
    pooled = _endpoint(panel, row_ids, locked_pairs, VARIANTS, per_family=True)
    pooled["per_seed"] = {
        arm: {str(seed): _arm_accuracy(scores[:, a, s], 2 * n_pairs) for s, seed in enumerate(seeds)}
        for a, arm in enumerate(arms)
    }
    complete = all(arm["eligible"] == arm["scheduled"] for arm in pooled["arms"].values())
    positive = all(c["interpretation"] == "positive" for c in held_out["contrasts"].values())
    return {
        "schema": "tread-primary-analysis/1",
        "endpoint": "research_correct",
        "split": split,
        "seeds": seeds,
        "arms": recorded_arms,
        "preregistration_sha256": hashlib.sha256(registered).hexdigest(),
        "final_split_sha256": split_sha,
        "interval": cfg["interval"],
        "inputs": {
            "manifests": [{"name": path.name, "sha256": _sha256(path)} for path in manifests],
            "matrix_receipts": receipts,
            "trajectories": runs,
        },
        "decision": "incomplete" if not complete else "superior" if positive else "not_shown",
        "primary": held_out,
        "secondary": {
            "pooled": pooled,
            "eval_in": _endpoint(panel, row_ids, eval_in, VARIANTS, per_family=False),
            "eval_out": _endpoint(panel, row_ids, eval_out, VARIANTS, per_family=False),
            "clean_twin": _endpoint(panel, row_ids, locked_pairs, ("twin",), per_family=True),
            "trap_twin_outcomes": _trap_twin_outcomes(panel, pairs, n_pairs),
        },
        "minimum_detectable_effect": _minimum_detectable_effect(
            held_out["scheduled_items"], n_pairs, cfg["power"], cfg["interval"]["alpha"]
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="Final eval_matrix output directory")
    parser.add_argument("--manifest", type=Path, nargs="+", required=True, help="Frozen final manifest(s)")
    args = parser.parse_args(argv)
    destination = args.matrix / "primary_analysis.json"
    try:
        report = analyze_matrix(args.matrix, args.manifest)
        save_summary(destination, report)
    except (OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
        parser.error(str(exc))
    sys.stdout.write(f"{destination}\n")


if __name__ == "__main__":
    main()
