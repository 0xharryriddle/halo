"""Read complete matched dev panels without changing the evaluate-and-score path."""

import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from tread_quant.evalsum import load_eval_episodes, load_eval_items, save_summary, summarize
from tread_quant.gate_policy import file_sha256, read_object, write_receipt
from tread_quant.refresh import connected_lineages
from tread_quant.store import read_jsonl

RAW, PROMPTED, TRAINED, SFT = "raw-base", "prompted-base", "trained", "sft"
INPUT_SCHEMA = "tread-gate-eval-inputs/1"
LOCK_SCHEMA = "tread-dev-panel-lock/1"


class IncompleteEvidence(ValueError):
    """The requested comparison cannot yet be judged."""


def require_seeds(seeds: list[int]) -> list[int]:
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("sampling seeds must be nonnegative, distinct integers")
    return seeds


def verify_disjoint(first: Path, second: Path) -> None:
    old = list(read_jsonl(first))
    new = list(read_jsonl(second))
    groups = connected_lineages([*old, *new])
    if {groups[v["item_id"]] for v in old} & {groups[v["item_id"]] for v in new}:
        raise ValueError("development panels reuse a world or connected input lineage")


class Panel:
    def __init__(self, summary: Path, manifest: Path):
        self.source, self.manifest = summary, manifest
        self.summary = read_object(summary, "tread-eval-summary/1")
        if self.summary["split"] != "dev":
            raise ValueError("this gate only accepts admitted dev, not final or fresh results")
        self.seeds = require_seeds(self.summary["seeds"])
        self.items = load_eval_items([manifest], "dev")
        self.expected = Counter((item.family, item.variant) for item in self.items.values())
        if not self.items or any(n != 2 for n in Counter(i.pair_id for i in self.items.values()).values()):
            raise ValueError("dev manifest must contain complete trap/twin pairs")
        self.pairs = len(self.items) // 2
        rows = self.summary["arms"]
        self.arms = {row["name"]: row for row in rows}
        if len(self.arms) != len(rows):
            raise ValueError("duplicate evaluation arms")
        inputs = summary.with_suffix(".inputs.json")
        self.inputs = read_object(inputs, INPUT_SCHEMA) if inputs.is_file() else None
        if self.inputs is not None:
            if self.inputs["summary_sha256"] != file_sha256(summary) or self.inputs["manifest_sha256"] != file_sha256(
                manifest
            ):
                raise ValueError("dev manifest or evaluation summary differs from the paired input receipt")
        elif (plan_path := summary.with_name("eval-plan.json")).is_file():
            plan = read_object(plan_path)
            if (plan["arms"], plan["seeds"], plan["split"]) != (rows, self.seeds, "dev") or file_sha256(
                Path(plan["manifest"])
            ) != file_sha256(manifest):
                raise ValueError("manifest, arms or sampling seeds differ from Halo's eval plan")

    def model(self, arm: str) -> str:
        if arm not in self.arms:
            raise IncompleteEvidence(f"missing evaluation arm {arm}")
        model = self.arms[arm]["model"]
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{arm}: missing model identity")
        return model

    def verify_matched_bases(self) -> None:
        if (
            self.model(RAW) != self.model(PROMPTED)
            or self.arms[RAW]["prompt_sha256"] is not None
            or not self.arms[PROMPTED]["prompt_sha256"]
        ):
            raise ValueError("expected same-model raw and methodology-prompted base arms")

    def rate(self, arm: str, variant: str | None = None) -> Fraction:
        self.model(arm)
        expected = {
            (family, kind, seed): n
            for (family, kind), n in self.expected.items()
            for seed in self.seeds
            if variant in (None, kind)
        }
        seen = set()
        passed = 0
        for row in self.summary["cells"]:
            if row["arm"] != arm or row["seed"] is None or variant not in (None, row["variant"]):
                continue
            key = row["family"], row["variant"], row["seed"]
            valid, invalid, successes = (row[k] for k in ("n_valid", "n_infra_invalid", "n_pass"))
            if (
                key not in expected
                or key in seen
                or type(key[2]) is not int
                or any(type(n) is not int or n < 0 for n in (valid, invalid, successes))
                or successes > valid
                or valid + invalid > expected[key]
            ):
                raise ValueError(f"{arm}: malformed or duplicated dev cell {key}")
            if invalid or valid < expected[key]:
                raise IncompleteEvidence(f"{arm}: missing or infrastructure-invalid scheduled rows in {key}")
            seen.add(key)
            passed += successes
        if seen != expected.keys():
            raise IncompleteEvidence(f"{arm}: missing matched dev cells")
        return Fraction(passed, sum(expected.values()))

    def contrast(self, arm: str, baseline: str) -> dict:
        diff = self.rate(arm) - self.rate(baseline)
        rows = [
            r for r in self.summary["paired"] if r["family"] == "all" and (r["arm"], r["baseline"]) == (arm, baseline)
        ]
        if not rows:
            raise IncompleteEvidence(f"missing paired effect for {arm} versus {baseline}")
        if len(rows) != 1:
            raise ValueError("duplicate pooled paired effects")
        effect = rows[0]
        if effect["n_pairs"] != self.pairs or effect["ci_lo"] is None or effect["ci_hi"] is None:
            raise IncompleteEvidence(f"{arm} versus {baseline}: incomplete pairs or missing paired interval")
        lo, hi = effect["ci_lo"], effect["ci_hi"]
        if not -1 <= lo <= hi <= 1 or not math.isclose(effect["diff"], diff, rel_tol=0, abs_tol=1e-12):
            raise ValueError("paired effect contradicts the complete dev cells or has an invalid interval")
        return {"arm": arm, "baseline": baseline, "diff": float(diff), "ci_lo": lo, "ci_hi": hi, "n_pairs": self.pairs}

    def witnesses(self, arm: str) -> set[tuple[int, str, str]]:
        results = set()
        for seed in self.seeds:
            if self.inputs is not None:
                entry = self.inputs["trajectories"][arm][str(seed)]
                path = Path(entry["path"])
                if file_sha256(path) != entry["sha256"]:
                    raise ValueError(f"{path}: changed since scoring")
            else:
                path = self.source.parent / arm / f"seed-{seed}.jsonl"
            _, rows = load_eval_episodes(path, self.items, "dev")
            for row in rows:
                verdict = (row.get("info") or {}).get("tread_quant_verdict") or {}
                probes = verdict.get("probes") or {}
                if verdict.get("witness") == "witnessed":
                    results.add((seed, row["id"], "future_perturbation"))
                if probes.get("holdout_touch") == "fail":
                    results.add((seed, row["id"], "holdout_touch"))
        return results


def pair_summary(manifest: Path, seeds: list[int], arms: list[list[str]], output: Path) -> None:
    """Use the same scoring code with directories already run by Halo eval_env.py."""
    seeds = require_seeds(seeds)
    items = load_eval_items([manifest], "dev")
    manifest_digest = file_sha256(manifest)
    descriptors, trajectories, evidence = [], {}, {}
    common = system_prompt = None
    for name, model, directory in arms:
        if not name or Path(name).name != name or name in evidence:
            raise ValueError("arm names must be distinct simple path components")
        source = Path(directory).resolve(strict=True)
        plan_path = source.parent / "eval-plan.json"
        plan = read_object(plan_path) if plan_path.is_file() else None
        prompt = None
        if plan is not None:
            planned = [a for a in plan["arms"] if a["name"] == source.name]
            if (
                len(planned) != 1
                or planned[0]["model"] != model
                or plan["split"] != "dev"
                or not set(seeds) <= set(plan["seeds"])
                or file_sha256(Path(plan["manifest"])) != manifest_digest
            ):
                raise ValueError(f"{source}: arm, model, seeds or manifest disagree with the eval plan")
            prompt = planned[0]["prompt_sha256"]
        if (name == PROMPTED) != bool(prompt):
            raise ValueError(f"{source}: only the frozen prompted base may carry a methodology prompt")
        descriptors.append({"name": name, "model": model, "prompt_sha256": prompt})
        evidence[name] = {}
        for seed in seeds:
            path = (source / f"seed-{seed}.jsonl").resolve(strict=True)
            meta, _ = load_eval_episodes(path, items, "dev")
            if plan is None and meta["model"] != model:
                raise ValueError(f"{path}: trajectory model differs from the named model")
            if file_sha256(Path(meta["env_kwargs"]["manifest"])) != manifest_digest:
                raise ValueError(f"{path}: trajectory manifest differs from the admitted dev manifest")
            if name != PROMPTED:
                if system_prompt is None:
                    system_prompt = meta["system_prompt"]
                elif meta["system_prompt"] != system_prompt:
                    raise ValueError(f"{path}: the raw system prompt is not matched")
            env = {k: v for k, v in meta["env_kwargs"].items() if k != "manifest"}
            rollout = {k: v for k, v in meta["rollout"].items() if k != "model_name"}
            settings = (meta["max_turns"], meta["tools"], rollout, env)
            if common is None:
                common = settings
            elif settings != common:
                raise ValueError(f"{path}: evaluator budgets, tools or environment are not matched")
            trajectories[name, seed] = path
            evidence[name][str(seed)] = {"path": str(path), "sha256": file_sha256(path)}
    if len(set(trajectories.values())) != len(trajectories):
        raise ValueError("each arm and seed needs its own scored trajectory file")
    save_summary(output, summarize(trajectories, arms=descriptors, split="dev", seeds=seeds, manifests=[manifest]))
    write_receipt(
        output.with_suffix(".inputs.json"),
        {
            "schema": INPUT_SCHEMA,
            "summary_sha256": file_sha256(output),
            "manifest_sha256": manifest_digest,
            "trajectories": evidence,
        },
    )
