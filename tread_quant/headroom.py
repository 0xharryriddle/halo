"""Measure post-SFT train headroom using only the executable oracle verdict."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from math import comb
from pathlib import Path
from statistics import fmean
from typing import Any

from ruamel.yaml import YAML, YAMLError

from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, EPISODE_INVALID_KEY, SANDBOX_FAULT_KEY
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from tread_quant.families import FAMILIES
from tread_quant.halo_env import ITEM_ID_FIELD, ITEM_KEY, VERDICT_KEY
from tread_quant.items import TRAIN
from tread_quant.store import Manifest, read_episodes, read_jsonl, write_jsonl

PREREGISTRATION = Path(__file__).with_name("configs") / "headroom-preregistration.yaml"
_CLASSES = ("all_pass", "all_fail", "mixed", "insufficient")
_META_SETUP_FIELDS = ("model", "rollout", "max_turns", "system_prompt", "tools", "env_kwargs", "num_samples")


@dataclass(frozen=True)
class Thresholds:
    samples_per_prompt: int
    min_mixed_share: float
    min_mixed_prompts: int
    min_mixed_families: int
    min_all_fail_share: float
    min_cell_all_fail_share: float


@dataclass
class PromptSamples:
    family: str
    variant: str
    prompt: str
    valid: int = 0
    passes: int = 0
    invalid: int = 0
    meta_setup: dict | None = None
    recorded_setup: tuple | None = None

    def classify(self, k: int) -> str:
        if self.valid < k:
            return "insufficient"
        if self.passes == self.valid:
            return "all_pass"
        return "mixed" if self.passes else "all_fail"


def load_preregistration(path: Path) -> tuple[Thresholds, str]:
    """Refuse unsupported keys or values and hash the exact YAML bytes used."""
    source = path.read_bytes()
    try:
        raw = YAML(typ="safe").load(source)
    except YAMLError as exc:
        raise ValueError(f"{path}: invalid headroom preregistration YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: headroom preregistration must be a mapping")
    schema = {f.name: f.type for f in fields(Thresholds)}
    if raw.keys() != schema.keys():
        missing, unknown = sorted(schema.keys() - raw.keys()), sorted(raw.keys() - schema.keys(), key=str)
        raise ValueError(f"{path}: missing keys {missing}; unknown keys {unknown}")
    for name, kind in schema.items():
        value = raw[name]
        if kind is int and (type(value) is not int or value < 1):
            raise ValueError(f"{path}: {name} must be a positive integer")
        if kind is float and (type(value) not in (int, float) or not 0 < value <= 1):
            raise ValueError(f"{path}: {name} must be a share in (0, 1]")
    return Thresholds(**raw), hashlib.sha256(source).hexdigest()


def _train_identity(manifest: Manifest, item_id: str) -> tuple[str, str]:
    record = manifest.record(item_id)
    if record.get("split") != TRAIN:
        raise ValueError(f"item {item_id!r} is on the {record.get('split')!r} split, not train")
    family, variant = record.get("family"), record.get("variant")
    if not isinstance(family, str) or family not in FAMILIES or FAMILIES[family].protected:
        raise ValueError(f"item {item_id!r} does not belong to a train family: {family!r}")
    if variant not in FAMILIES[family].variants:
        raise ValueError(f"item {item_id!r} has an invalid variant: {variant!r}")
    return family, variant


def _load_population(dataset: Path, manifest: Manifest) -> tuple[dict[str, PromptSamples], list[dict]]:
    prompts, rows = {}, []
    for row in read_jsonl(dataset):
        if not isinstance(row, dict):
            raise ValueError(f"{dataset}: expected a train dataset row object")
        item_id, prompt = row.get(ITEM_ID_FIELD), row.get("prompt")
        if not isinstance(item_id, str) or not item_id or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{dataset}: train rows need a nonempty item_id and prompt")
        if item_id in prompts:
            raise ValueError(f"{dataset}: duplicate train row {item_id!r}")
        prompts[item_id] = PromptSamples(*_train_identity(manifest, item_id), prompt)
        rows.append(row)
    if not prompts:
        raise ValueError(f"{dataset}: no train rows")
    return prompts, rows


def _prompt_setup(messages: Any, effort: Any, prompt: str, where: str) -> tuple:
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and m.get("role") in ("system", "user", "assistant", "tool") for m in messages
    ):
        raise ValueError(f"{where}: malformed trajectory messages")
    if effort is not None and not isinstance(effort, str):
        raise ValueError(f"{where}: malformed reasoning_effort")
    first_reply = next((i for i, message in enumerate(messages) if message["role"] == "assistant"), len(messages))
    prefix = messages[:first_reply]
    if not prefix or prefix[-1]["role"] != "user" or not isinstance(prefix[-1].get("content"), str):
        raise ValueError(f"{where}: missing trajectory user prompt")
    if prefix[-1]["content"].strip() != prompt.strip():
        raise ValueError(f"{where}: sampling setup prompt differs from the train dataset")
    return prefix, effort


def _is_lost_eval(row: dict, sample_index: int | None) -> bool:
    # Halo's eval writer can persist an error stub without the trajectory or the original error text.
    return (
        sample_index is not None
        and row.get("reward") == 0
        and row.get("success") is False
        and row.get("stats") == {}
        and not any(key in row for key in ("info", "messages", "done", "truncated"))
    )


def _collect_samples(paths: list[Path], manifest: Manifest, prompts: dict[str, PromptSamples]) -> None:
    seen_episodes: set[tuple[str, int]] = set()
    seen_samples: set[tuple[str, int]] = set()
    for path, meta, row in read_episodes(paths, expected_meta={"env_type": "tread_quant", "split": TRAIN}):
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"{path}: episode row needs a nonempty id (the dataset item_id)")
        where = f"{path}: item {item_id!r}"
        if item_id not in prompts:
            _train_identity(manifest, item_id)
            raise ValueError(f"{where} is not in the train dataset")
        prompt = prompts[item_id]
        info = row.get("info", {})
        if not isinstance(info, dict) or info.get(ITEM_KEY, item_id) != item_id:
            raise ValueError(f"{where}: malformed info or mismatched {ITEM_KEY}")
        meta_setup = {key: meta[key] for key in _META_SETUP_FIELDS if key in meta}
        if prompt.meta_setup is None:
            prompt.meta_setup = meta_setup
        elif prompt.meta_setup != meta_setup:
            raise ValueError(f"{where}: differing sampling setup in trajectory metadata")

        # Halo uses an environment-local counter, so episode IDs are unique per capture, not across workers.
        sample_index = row.get("sample_index")
        if "num_samples" in meta or "sample_index" in row:
            n = meta.get("num_samples")
            if type(n) is not int or type(sample_index) is not int or not 0 <= sample_index < n:
                raise ValueError(f"{where}: invalid sample_index or num_samples")
            key = (item_id, sample_index)
            if key in seen_samples:
                raise ValueError(f"{where}: duplicate sample_index {sample_index}")
            seen_samples.add(key)
        if "episode_id" in info:
            episode_id = info["episode_id"]
            if type(episode_id) is not int or episode_id < 0:
                raise ValueError(f"{where}: invalid episode id {episode_id!r}")
            if (path, episode_id) in seen_episodes:
                raise ValueError(f"{where}: duplicate episode id {episode_id}")
            seen_episodes.add((path, episode_id))
        elif sample_index is None:
            raise ValueError(f"{where}: missing episode id")

        invalid = (
            row.get(GENERATION_ERROR_KEY) is not None
            or row.get(EPISODE_ERROR_KEY)
            or info.get(EPISODE_ERROR_KEY)
            or info.get(EPISODE_INVALID_KEY)
            or info.get(SANDBOX_FAULT_KEY)
            or _is_lost_eval(row, sample_index)
        )
        if "messages" in row:
            setup = _prompt_setup(row["messages"], row.get("reasoning_effort"), prompt.prompt, where)
            if prompt.recorded_setup is None:
                prompt.recorded_setup = setup
            elif prompt.recorded_setup != setup:
                raise ValueError(f"{where}: differing prompt or reasoning effort in sampling setup")
        if invalid:
            prompt.invalid += 1
            continue
        if row.get("done") is not True or type(row.get("truncated")) is not bool or "messages" not in row:
            raise ValueError(f"{where}: expected a settled episode with messages and done/truncated flags")
        verdict = info.get(VERDICT_KEY)
        if not isinstance(verdict, dict):
            raise ValueError(f"{where}: expected a binary oracle verdict object")
        reward = verdict.get("reward")
        if type(reward) not in (int, float) or reward not in (0, 1):
            raise ValueError(f"{where}: expected a binary oracle verdict reward, got {reward!r}")
        if (verdict.get("family"), verdict.get("variant")) != (prompt.family, prompt.variant):
            raise ValueError(f"{where}: oracle family/variant disagrees with the manifest")
        prompt.valid += 1
        prompt.passes += int(reward)


def _summarize(prompts: list[PromptSamples], k: int, *, estimate_pass: bool = True) -> dict:
    counts = Counter(prompt.classify(k) for prompt in prompts)
    sufficient = len(prompts) - counts["insufficient"]
    shares = {name: counts[name] / sufficient if sufficient else None for name in _CLASSES[:-1]}
    shares["insufficient"] = counts["insufficient"] / len(prompts) if prompts else None
    valid = sum(prompt.valid for prompt in prompts)
    summary = {
        "counts": {name: counts[name] for name in _CLASSES},
        "shares": shares,
        "sufficient_prompts": sufficient,
        "valid_episodes": valid,
        "invalid_episodes": sum(p.invalid for p in prompts),
    }
    if estimate_pass:
        summary["pass@1"] = sum(p.passes for p in prompts) / valid if valid else None
        summary[f"pass@{k}"] = (
            fmean(1 - comb(p.valid - p.passes, k) / comb(p.valid, k) for p in prompts if p.valid >= k)
            if sufficient
            else None
        )
    return summary


def _decision(overall: dict, mixed_families: list[str], thresholds: Thresholds, round_number: int) -> str:
    shares, counts = overall["shares"], overall["counts"]
    if (
        shares["mixed"] is not None
        and shares["mixed"] >= thresholds.min_mixed_share
        and counts["mixed"] >= thresholds.min_mixed_prompts
        and len(mixed_families) >= thresholds.min_mixed_families
    ):
        return "online_grpo"
    if round_number == 1 and shares["all_fail"] is not None and shares["all_fail"] >= thresholds.min_all_fail_share:
        return "targeted_teacher_refresh"
    return "keep_sft"


def _report(prompts: dict[str, PromptSamples], thresholds: Thresholds, round_number: int) -> dict:
    k = thresholds.samples_per_prompt
    cells: dict[tuple[str, str], list[PromptSamples]] = defaultdict(list)
    families: dict[str, list[PromptSamples]] = defaultdict(list)
    for prompt in prompts.values():
        cells[prompt.family, prompt.variant].append(prompt)
        families[prompt.family].append(prompt)
    mixed = sorted(item_id for item_id, prompt in prompts.items() if prompt.classify(k) == "mixed")
    mixed_families = sorted({prompts[item_id].family for item_id in mixed})
    train_families = {name: family for name, family in sorted(FAMILIES.items()) if not family.protected}
    by_family = {name: _summarize(families[name], k) for name in train_families}
    by_cell = {
        name: {variant: _summarize(cells[name, variant], k, estimate_pass=False) for variant in family.variants}
        for name, family in train_families.items()
    }
    failing = []
    for name, variants in by_cell.items():
        for variant, cell in variants.items():
            fail_share = cell["shares"]["all_fail"]
            if fail_share is not None and fail_share >= thresholds.min_cell_all_fail_share:
                failing.append(
                    {
                        "family": name,
                        "variant": variant,
                        "all_fail_share": fail_share,
                        "all_fail_prompts": cell["counts"]["all_fail"],
                        "sufficient_prompts": cell["sufficient_prompts"],
                    }
                )
    overall = _summarize(list(prompts.values()), k)
    return {
        "decision": _decision(overall, mixed_families, thresholds, round_number),
        "round": round_number,
        "thresholds": asdict(thresholds),
        "overall": overall,
        "by_family": by_family,
        "by_cell": by_cell,
        "mixed_prompts": mixed,
        "mixed_families": mixed_families,
        "insufficient_prompts": [
            {"item_id": item_id, "valid_episodes": prompt.valid, "invalid_episodes": prompt.invalid}
            for item_id, prompt in sorted(prompts.items())
            if prompt.valid < k
        ],
        "failing_cells": failing,
    }


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, nargs="+", required=True, help="Train rollout or eval JSONL")
    parser.add_argument("--manifest", type=Path, required=True, help="Trusted Tread item manifest JSONL")
    parser.add_argument("--dataset", type=Path, required=True, help="Original train prompt JSONL")
    parser.add_argument("--preregistration", type=Path, default=PREREGISTRATION)
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--report", type=Path, required=True, help="New report JSON path")
    parser.add_argument(
        "--subset", type=Path, required=True, help="New GRPO dataset JSONL path, used only on online_grpo"
    )
    args = parser.parse_args(argv)
    try:
        if args.report.resolve() == args.subset.resolve() or any(
            path.exists() or path.is_symlink() for path in (args.report, args.subset)
        ):
            raise ValueError("--report and --subset must name distinct new output files")
        thresholds, preregistration_sha256 = load_preregistration(args.preregistration)
        trajectory_hashes = {str(path): _sha256(path) for path in args.trajectories}
        if len(set(trajectory_hashes.values())) != len(args.trajectories):
            raise ValueError("duplicate trajectory input files")
        input_sha256 = {
            "manifest": _sha256(args.manifest),
            "dataset": _sha256(args.dataset),
            "trajectories": trajectory_hashes,
        }
        manifest = Manifest.load(args.manifest)
        prompts, rows = _load_population(args.dataset, manifest)
        _collect_samples(args.trajectories, manifest, prompts)
        report = _report(prompts, thresholds, args.round)
        report.update(preregistration_sha256=preregistration_sha256, input_sha256=input_sha256)
        report["subset"] = None
        if report["decision"] == "online_grpo":
            mixed = set(report["mixed_prompts"])
            count = write_jsonl(args.subset, (row for row in rows if row[ITEM_ID_FIELD] in mixed), exclusive=True)
            report["subset"] = {"path": str(args.subset), "rows": count, "sha256": _sha256(args.subset)}
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    counts = "  ".join(f"{name}={count}" for name, count in report["overall"]["counts"].items())
    sys.stdout.write(
        f"Round {args.round}: {report['decision']}  {counts}  failing_cells={len(report['failing_cells'])}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
