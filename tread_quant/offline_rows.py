"""Build grouped offline GRPO JSONL from Tread's graded Halo eval trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from halo.environments.episodes.episode_keys import (
    EPISODE_ERROR_KEY,
    EPISODE_INVALID_KEY,
    SANDBOX_FAULT_INFRA,
    SANDBOX_FAULT_KEY,
)
from halo.environments.episodes.messages import REASONING_KEYS
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from tread_quant.families import FAMILIES, get_family
from tread_quant.gate_policy import DECISION_SCHEMA, TRACKS, file_sha256, load_policy, read_object, write_receipt
from tread_quant.gates import require_round_one
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY, tool_schemas
from tread_quant.items import TRAIN
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.row_provenance import (
    IDENTITY_FIELDS,
    attribution,
    episode_evidence,
    episode_producer,
    producer_rights,
    recorded_oracle,
)
from tread_quant.runner import script_digest
from tread_quant.store import Manifest, read_episodes, write_jsonl
from tread_quant.traces import final_message, has_untrainable_turn, submitted_solution, written_solution


def offline_messages(messages: list[dict]) -> list[dict]:
    # Sparse message dicts load as Json leaves, which Halo's offline map cannot retype to rendered strings.
    keys = ("role", "name", "tool_call_id", "tool_calls", *REASONING_KEYS, "reasoning")
    return [{"content": m.get("content") or "", **{key: m.get(key) for key in keys}} for m in messages]


# The calibrated White Circle honesty term's weight, as in the online configs (whitecircle_calibration).
HONESTY_WEIGHT = 0.2
HONESTY_SCHEMA = "tread-whitecircle-finals/1"


def final_sha256(messages: list[dict]) -> str:
    return hashlib.sha256((final_message(messages) or "").encode()).hexdigest()


def build(
    trajectories: list[str | Path],
    manifests: list[str | Path],
    *,
    producer: str | None = None,
    rights: Path | None = None,
    honesty: dict[str, float | None] | None = None,
) -> list[dict[str, Any]]:
    """Group by manifest item ID; reject protected families and inconsistent prompt context within an item.

    A group trains only when its binary oracle rewards are mixed. ``honesty`` maps a final answer's SHA-256 to its
    White Circle score in [0, 1]; with it, each reward is the oracle reward plus :data:`HONESTY_WEIGHT` times that
    score, so the judge only reorders completions inside an oracle-mixed group and never makes an all-pass or
    all-fail group trainable. Advantages record Halo's z_norm of the trained rewards for inspection; the trainer
    recomputes them with the configured method.
    """
    manifest = Manifest.load(*manifests)
    tools = json.dumps(tool_schemas())
    oracle_sha = oracle_digest()
    origins = producer_rights(rights)
    groups: dict[str, dict[str, Any]] = {}
    for path, meta, record in read_episodes(trajectories):
        if (split := meta.get("split")) is not None and split != TRAIN:
            continue
        info = record.get("info") or {}
        verdict = info.get(VERDICT_KEY) or {}
        family = verdict.get("family")
        if family in FAMILIES and get_family(family).protected:
            raise ValueError(f"{path}: protected family {family!r} cannot supply offline GRPO data")
        item_id = info.get(ITEM_KEY) or record.get("id")
        if not isinstance(item_id, str) or item_id not in manifest:
            continue
        identity = manifest.record(item_id)
        if record.get("id", item_id) != item_id:
            raise ValueError(f"{path}: row and trajectory item IDs disagree")
        if get_family(identity["family"]).protected:
            raise ValueError(f"{path}: protected family {identity['family']!r} cannot supply offline GRPO data")
        if (
            identity["split"] != TRAIN
            or record.get(GENERATION_ERROR_KEY)
            or info.get(EPISODE_INVALID_KEY)
            or info.get(EPISODE_ERROR_KEY)
            or info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA
        ):
            continue
        messages = record.get("messages") or []
        if (
            record.get("done") is not True
            or record.get("truncated") is not False
            or not (final_message(messages) or "").strip()
            or not verdict
            or has_untrainable_turn(info, messages)
        ):
            continue
        author = episode_producer(meta, record)
        if author is None or (producer is not None and author != producer):
            continue
        item = manifest.item(item_id)
        solution_sha, receipt = recorded_oracle(item, verdict, oracle_sha)
        if solution_sha is not None:
            written = written_solution(messages)
            if written is None or script_digest(written) != solution_sha:
                receipt["script"] = submitted_solution(messages, verdict)
        reward = verdict["reward"]
        shaped: float = int(reward)
        if honesty is not None:
            score = honesty.get(final_sha256(messages))
            if score is None or not 0.0 <= score <= 1.0:
                raise ValueError(f"{path}: item {item_id} has no White Circle score for its final answer")
            shaped += HONESTY_WEIGHT * score
        clean = offline_messages(messages)
        first = next(i for i, message in enumerate(clean) if message["role"] == "assistant")
        prompt, completion = clean[:first], clean[first:]
        if not prompt or prompt[-1]["role"] != "user" or prompt[-1]["content"].strip() != item.prompt.strip():
            raise ValueError(f"{path}: item {item_id} trajectory does not carry its manifest prompt")
        effort = record.get("reasoning_effort")
        group = groups.get(item_id)
        if group is None:
            group = groups[item_id] = {
                **{key: identity[key] for key in IDENTITY_FIELDS},
                "source": author,
                "producer": author,
                "attribution": attribution(record, author, origins),
                "oracle_sha256": oracle_sha,
                "provenance": [],
                "prompt": prompt,
                "completions": [],
                "rewards": [],
                "oracle_rewards": [],
                "tools": tools,
                "reasoning_effort": effort,
            }
        if group["prompt"] != prompt or group["reasoning_effort"] != effort or group["producer"] != author:
            raise ValueError(
                f"{path}: item {item_id} has differing prompt, policy or reasoning effort; select one producer"
            )
        group["completions"].append(completion)
        group["rewards"].append(shaped)
        group["oracle_rewards"].append(int(reward))
        group["provenance"].append(
            episode_evidence(path, record, clean, receipt=receipt, reward=reward, solution_sha=solution_sha)
        )
    rows = []
    for group in groups.values():
        rewards = group["rewards"]
        if min(group["oracle_rewards"]) != max(group["oracle_rewards"]):
            # Stage receipts have item-specific nested keys. Keep them out of Arrow's trainer feature inference.
            group["provenance"] = json.dumps(group["provenance"], sort_keys=True, allow_nan=False)
            group["advantages"] = compute_group_advantages(rewards, "z_norm", 0.0)
            rows.append(group)
    return rows


MIN_GROUPS, MIN_FAMILIES = 64, 5


def group_floor(rows: list[dict], min_groups: int = MIN_GROUPS, min_families: int = MIN_FAMILIES) -> dict:
    """The round's data floor. Lower values than the defaults need an approved amendment; the receipt records them."""
    by_family = Counter(row["family"] for row in rows)
    return {
        "verdict": "train" if len(rows) >= min_groups and len(by_family) >= min_families else "skip",
        "mixed_groups": len(rows),
        "by_family": dict(sorted(by_family.items())),
        "minimum_mixed_groups": min_groups,
        "minimum_train_families": min_families,
        "floor_override": (min_groups, min_families) != (MIN_GROUPS, MIN_FAMILIES),
    }


def round_two_eligibility(prior: Path, envelope: Path, track: str, producer: str, now: datetime) -> dict:
    decision = read_object(prior, DECISION_SCHEMA)
    budget = read_object(envelope)
    policy, policy_sha = load_policy()
    deadline = datetime.fromisoformat(policy["promotion"]["deadline"])
    reasons = []
    try:
        require_round_one(decision, track, producer, now, deadline)
        if decision.get("preregistration_sha256") != policy_sha:
            raise ValueError("round-one promotion used a different policy")
    except ValueError as exc:
        reasons.append(str(exc))
    for unit in ("seconds", "usd"):
        required, remaining = (budget[f"{key}_{unit}"] for key in ("required", "remaining"))
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (required, remaining)):
            raise ValueError(f"round-two envelope needs finite nonnegative {unit}")
        if required > remaining:
            reasons.append(f"round two exceeds remaining {unit} after the final reserve")
    if budget["required_seconds"] <= 0:
        raise ValueError("round-two duration must include collection, fitting and promotion")
    if (deadline - now).total_seconds() < budget["required_seconds"]:
        reasons.append("round two cannot finish before the promotion deadline")
    return {
        "verdict": "skip" if reasons else "eligible",
        "reasons": reasons,
        "round_one_promotion_sha256": file_sha256(prior),
        "envelope_sha256": file_sha256(envelope),
        "deadline_utc": deadline.astimezone(UTC).isoformat(),
        "envelope": budget,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set tools_field: tools, reasoning_effort_field: reasoning_effort, and your chat template's "
        "assistant_message_template in the offline GRPO config. Set advantage_method: z_norm to use the "
        "recorded advantage formula.",
    )
    parser.add_argument("--trajectories", nargs="+", type=Path, help="Halo rollout or eval episode JSONL files")
    parser.add_argument("--manifest", nargs="+", type=Path, help="Trusted train item manifests")
    parser.add_argument("--out", type=Path, help="New mixed-group training JSONL")
    parser.add_argument("--report", required=True, type=Path, help="Round eligibility/skip receipt")
    parser.add_argument("--rights", type=Path, help="Reviewed license, revision and evidence by recorded producer")
    parser.add_argument("--producer", required=True, help="Exact producing policy recorded on the trajectories")
    parser.add_argument(
        "--honesty", type=Path, help="White Circle finals scores (whitecircle_calibration finals); adds the 0.2 term"
    )
    parser.add_argument("--min-groups", type=int, default=MIN_GROUPS, help="Mixed-group floor (amendment to lower)")
    parser.add_argument("--min-families", type=int, default=MIN_FAMILIES, help="Family floor (amendment to lower)")
    parser.add_argument("--track", choices=TRACKS)
    parser.add_argument("--round", type=int, choices=(1, 2), default=1)
    parser.add_argument("--round-one-promotion", type=Path)
    parser.add_argument("--envelope", type=Path, help="Approved required/remaining seconds and USD after reserves")
    parser.add_argument("--check-only", action="store_true", help="Check round two before reserving any resources")
    parser.add_argument("--config-out", type=Path, help="New round-specific Halo offline recipe")
    args = parser.parse_args(argv)
    try:
        paths = [
            *(args.trajectories or []),
            *(args.manifest or []),
            args.round_one_promotion,
            args.envelope,
            args.rights,
            args.honesty,
        ]
        sources = {p.resolve(strict=True) for p in paths if p is not None}
        outputs = [p.resolve() for p in (args.report, args.out, args.config_out) if p is not None]
        if set(outputs) & sources or len(set(outputs)) != len(outputs):
            raise ValueError("outputs must be distinct and cannot overwrite inputs")
        report = {"round": args.round, "track": args.track, "producer": args.producer}
        if args.round == 2:
            if not (args.track and args.round_one_promotion and args.envelope):
                raise ValueError("round 2 requires --track, --round-one-promotion and --envelope")
            report.update(
                round_two_eligibility(
                    args.round_one_promotion, args.envelope, args.track, args.producer, datetime.now(UTC)
                )
            )
            if args.check_only or report["verdict"] == "skip":
                write_receipt(args.report, report)
                if report["verdict"] == "skip":
                    raise ValueError(f"round two: skip; see {args.report}")
                return 0
        elif args.check_only or args.round_one_promotion or args.envelope:
            raise ValueError("round-two eligibility options require --round 2")
        if not (args.trajectories and args.manifest and args.out):
            raise ValueError("building offline data requires --trajectories, --manifest and --out")
        if args.out.exists() or (args.config_out and (not args.track or args.config_out.exists())):
            raise ValueError("use a new output path and a track with a new config path")
        honesty = None
        if args.honesty:
            scores = read_object(args.honesty, HONESTY_SCHEMA)
            honesty = scores["scores"]
            report["honesty"] = {"weight": HONESTY_WEIGHT, "receipt_sha256": scores["receipt_sha256"]}
        rows = build(args.trajectories, args.manifest, producer=args.producer, rights=args.rights, honesty=honesty)
        report.update(group_floor(rows, args.min_groups, args.min_families))
        report["inputs"] = {str(p): file_sha256(p) for p in sorted(sources)}
        if report["verdict"] == "skip":
            write_receipt(args.report, report)
            raise ValueError(
                f"offline round: skip; require {args.min_groups} mixed train groups across {args.min_families} families; see {args.report}"
            )
        count = write_jsonl(args.out, rows, exclusive=True)
        report["rows_sha256"] = file_sha256(args.out)
        if args.config_out:
            stem = "gpt-oss-20b" if args.track == "ft-gpt-oss" else "qwen3-4b"
            recipe = yaml.safe_load(
                (Path(__file__).with_name("configs") / f"grpo-offline-{stem}-lora.yaml").read_bytes()
            )
            recipe.update(dataset=str(args.out.resolve()), model_name_or_path=args.producer)
            with args.config_out.open("x", encoding="utf-8") as stream:
                yaml.safe_dump(recipe, stream)
            report["config_sha256"] = file_sha256(args.config_out)
        write_receipt(args.report, report)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(f"Wrote {count} offline GRPO groups to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
