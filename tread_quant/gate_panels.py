"""Read complete matched dev panels without changing the evaluate-and-score path."""

import hashlib
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts.tread.eval_matrix import METHODOLOGY_SHA256, RECEIPT_FILE, SERVED_MODEL, require_commit
from scripts.tread.modal_app import ARM_SCHEMA, declared_model_revision, eval_launch_binding
from tread_quant.contract import parse_json_object
from tread_quant.evalsum import load_eval_episodes, load_eval_items, save_summary, summarize
from tread_quant.gate_policy import file_sha256, read_object, write_receipt
from tread_quant.halo_env import SYSTEM_PROMPT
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


def _modal_arm(
    source: Path, model: str, seeds: list[int], manifest_digest: str, context: dict, split: str
) -> tuple[dict, str]:
    arm_path, launch_path = source / "arm.json", source / "launch.json"
    arm_bytes, launch_bytes = arm_path.read_bytes(), launch_path.read_bytes()
    arm = parse_json_object(arm_bytes.decode(), str(arm_path))
    launch = parse_json_object(launch_bytes.decode(), str(launch_path))
    if arm.get("schema") != ARM_SCHEMA or arm.get("launch_sha256") != hashlib.sha256(launch_bytes).hexdigest():
        raise ValueError(f"{source}: missing or changed completed Modal arm or launch receipt")
    require_commit(launch["commit"])
    if not re.fullmatch(r"[0-9a-f]{64}", launch.get("snapshot_sha256", "")):
        raise ValueError(f"{source}: expected the recorded Modal launch, not a preview")
    binding = eval_launch_binding(launch)
    scheduled = require_seeds(arm["seeds"])
    if any(arm[key] != value for key, value in binding.items()) or arm["model"] != model or arm["split"] != split:
        raise ValueError(f"{source}: checkpoint, served alias, split, family or seeds disagree with the launch")
    pin = arm["checkpoint_pin"]
    expected_pin = declared_model_revision(model)
    if (
        not isinstance(pin, str)
        or not re.fullmatch(r"[0-9a-f]{40}|tree-sha256:[0-9a-f]{64}", pin)
        or (expected_pin is not None and pin != expected_pin)
    ):
        raise ValueError(f"{source}: missing or inconsistent checkpoint pin")
    if (
        not isinstance(scheduled, list)
        or require_seeds(launch["seeds"]) != scheduled
        or not set(seeds) <= set(scheduled)
        or not isinstance(arm["trajectories"], dict)
        or arm["trajectories"].keys() != {str(seed) for seed in scheduled}
        or {p.name for p in source.glob("seed-*.jsonl")} != {f"seed-{seed}.jsonl" for seed in scheduled}
        or (launch["prompt"] is None) != (arm["prompt_sha256"] is None)
        or not isinstance(arm["manifest"], str)
        or not arm["manifest"]
        or arm["manifest_sha256"] != manifest_digest
    ):
        raise ValueError(f"{source}: checkpoint, manifest, prompt or seeds disagree with the completed Modal run")
    for key in (
        "commit",
        "snapshot_sha256",
        "dirty",
        "image",
        "server_image",
        "gpu",
        "cwd",
        "env",
        "server_env",
        "seeds",
        "max_workers",
        "keep_reasoning",
    ):
        if context.setdefault(key, launch[key]) != launch[key]:
            raise ValueError(f"{source}: Modal execution contexts differ at {key}")
    return arm, hashlib.sha256(arm_bytes).hexdigest()


def pair_summary(manifest: Path, seeds: list[int], arms: list[list[str]], output: Path, split: str = "dev") -> None:
    """Use the same scoring code with directories already run by Halo eval_env.py."""
    seeds = require_seeds(seeds)
    arm_receipts, checkpoints, families, modal_context = {}, {}, set(), {}
    manifest_digest = file_sha256(manifest)
    descriptors, trajectories, evidence = [], {}, {}
    common = None
    for name, model, directory in arms:
        if not name or Path(name).name != name or name in evidence:
            raise ValueError("arm names must be distinct simple path components")
        source = Path(directory).resolve(strict=True)
        plan_path = source.parent / RECEIPT_FILE
        portable = (source / "arm.json").exists() or (source / "launch.json").exists()
        receipt, prompt, alias = None, None, model
        if portable:
            if plan_path.exists() or (source / RECEIPT_FILE).exists():
                raise ValueError(f"{source}: ambiguous Modal and matrix receipts")
            receipt, digest = _modal_arm(source, model, seeds, manifest_digest, modal_context, split)
            arm_receipts[name] = {"path": str(source / "arm.json"), "sha256": digest}
            prompt, alias = receipt["prompt_sha256"], receipt["served_model"]
            families.add(receipt["family"])
            if checkpoints.setdefault(model, receipt["checkpoint_pin"]) != receipt["checkpoint_pin"]:
                raise ValueError(f"{source}: the same named checkpoint has different pins across Modal runs")
        elif plan_path.is_file():
            plan = read_object(plan_path)
            planned = [a for a in plan["arms"] if a["name"] == source.name]
            if (
                len(planned) != 1
                or planned[0]["model"] != model
                or plan["split"] != split
                or not set(seeds) <= set(plan["seeds"])
                or file_sha256(Path(plan["manifest"])) != manifest_digest
            ):
                raise ValueError(f"{source}: arm, model, seeds or manifest disagree with the eval plan")
            prompt, alias = planned[0]["prompt_sha256"], SERVED_MODEL
            families.add(plan["family"])
        elif model == SERVED_MODEL:
            raise ValueError(f"{source}: the shared serving alias does not identify a checkpoint without a receipt")
        if prompt != (METHODOLOGY_SHA256 if name == PROMPTED else None):
            raise ValueError(f"{source}: only the frozen prompted base may carry a methodology prompt")
        descriptors.append({"name": name, "model": model, "prompt_sha256": prompt})
        evidence[name] = {}
        for seed in receipt["seeds"] if receipt else seeds:
            path = (source / f"seed-{seed}.jsonl").resolve(strict=True)
            digest = file_sha256(path)
            with path.open(encoding="utf-8") as stream:
                meta = parse_json_object(next((line for line in stream if line.strip()), None), str(path))
            env, rollout = meta["env_kwargs"], meta["rollout"]
            if (
                not isinstance(env, dict)
                or not isinstance(rollout, dict)
                or not isinstance(meta["system_prompt"], str)
            ):
                raise ValueError(f"{path}: expected Halo environment, rollout and system prompt metadata")
            remote_manifest = env.pop("manifest")
            rollout_model = rollout.pop("model_name", None if alias == SERVED_MODEL else alias)
            if meta["model"] != alias or rollout_model != alias:
                raise ValueError(f"{path}: trajectory does not name the expected served model")
            effective = meta["system_prompt"]
            if receipt:
                if digest != receipt["trajectories"][str(seed)] or remote_manifest != receipt["manifest"]:
                    raise ValueError(f"{path}: trajectory bytes or recorded manifest disagree with the Modal receipt")
                if (meta["type"], meta["env_type"], meta["split"], meta["num_samples"]) != (
                    "meta",
                    "tread_quant",
                    receipt["split"],
                    1,
                ) or type(meta["num_samples"]) is not int:
                    raise ValueError(f"{path}: unexpected Modal evaluation header")
            elif file_sha256(Path(remote_manifest)) != manifest_digest:
                raise ValueError(f"{path}: trajectory manifest differs from the admitted dev manifest")
            if name != PROMPTED and alias == SERVED_MODEL and effective != SYSTEM_PROMPT:
                raise ValueError(f"{path}: unexpected raw system prompt")
            if env.pop("system_prompt", None if name == PROMPTED else effective) != effective:
                raise ValueError(f"{path}: effective and configured system prompts disagree")
            if name == PROMPTED:
                prefix = SYSTEM_PROMPT + "\n\n"
                if not effective.startswith(prefix) or (
                    hashlib.sha256(effective[len(prefix) :].encode()).hexdigest() != METHODOLOGY_SHA256
                ):
                    raise ValueError(f"{path}: system prompt does not append the frozen methodology")
                effective = SYSTEM_PROMPT
            settings = (meta["max_turns"], meta["tools"], rollout, env, effective)
            if common is None:
                common = settings
            elif settings != common:
                raise ValueError(f"{path}: evaluator budgets, tools or environment are not matched")
            if seed in seeds:
                trajectories[name, seed] = path
                evidence[name][str(seed)] = {"path": str(path), "sha256": digest}
    models = {arm["name"]: arm["model"] for arm in descriptors}
    if len(families) > 1 or (RAW in models and PROMPTED in models and models[RAW] != models[PROMPTED]):
        raise ValueError("model families differ or raw and prompted bases are not the same checkpoint")
    if len(set(trajectories.values())) != len(trajectories):
        raise ValueError("each arm and seed needs its own scored trajectory file")
    save_summary(output, summarize(trajectories, arms=descriptors, split=split, seeds=seeds, manifests=[manifest]))
    write_receipt(
        output.with_suffix(".inputs.json"),
        {
            "schema": INPUT_SCHEMA,
            "summary_sha256": file_sha256(output),
            "manifest_sha256": manifest_digest,
            "trajectories": evidence,
            "arm_receipts": arm_receipts,
        },
    )
