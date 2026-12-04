"""Build grouped offline GRPO JSONL from Tread's graded Halo eval trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY, tool_schemas
from tread_quant.items import TRAIN
from tread_quant.store import Manifest, read_episodes, write_jsonl
from tread_quant.traces import final_message, has_untrainable_turn


def _offline_message(message: dict[str, Any]) -> dict[str, Any]:
    # Sparse message dicts load as Json leaves, which Halo's offline map cannot retype to rendered strings.
    keys = ("role", "name", "tool_call_id", "tool_calls", *REASONING_KEYS, "reasoning")
    return {"content": message.get("content") or "", **{key: message.get(key) for key in keys}}


def build(trajectories: list[str | Path], manifests: list[str | Path]) -> list[dict[str, Any]]:
    """Group by manifest item ID; reject protected families and inconsistent prompt context within an item.

    Advantages record Halo's z_norm (no best-completion emphasis) for inspection. The trainer consumes the
    original binary rewards and computes the configured advantages itself.
    """
    manifest = Manifest.load(*manifests)
    tools = json.dumps(tool_schemas())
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
        reward = verdict.get("reward")
        if type(reward) not in (int, float) or reward not in (0, 1):
            raise ValueError(f"{path}: item {item_id} needs an exact binary oracle reward, got {reward!r}")
        clean = [_offline_message(message) for message in messages]
        first = next(i for i, message in enumerate(clean) if message["role"] == "assistant")
        prompt, completion = clean[:first], clean[first:]
        item = manifest.item(item_id)
        if not prompt or prompt[-1]["role"] != "user" or prompt[-1]["content"].strip() != item.prompt.strip():
            raise ValueError(f"{path}: item {item_id} trajectory does not carry its manifest prompt")
        effort = record.get("reasoning_effort")
        group = groups.setdefault(
            item_id,
            {
                "item_id": item_id,
                "prompt": prompt,
                "completions": [],
                "rewards": [],
                "tools": tools,
                "reasoning_effort": effort,
            },
        )
        if group["prompt"] != prompt or group["reasoning_effort"] != effort:
            raise ValueError(
                f"{path}: item {item_id} has differing prompt or reasoning effort; collect it with one setup"
            )
        group["completions"].append(completion)
        group["rewards"].append(int(reward))
    rows = []
    for group in groups.values():
        rewards = group["rewards"]
        if min(rewards) != max(rewards):
            group["advantages"] = compute_group_advantages(rewards, "z_norm", 0.0)
            rows.append(group)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Set tools_field: tools, reasoning_effort_field: reasoning_effort, and your chat template's "
        "assistant_message_template in the offline GRPO config. Set advantage_method: z_norm to use the "
        "recorded advantage formula.",
    )
    parser.add_argument("--trajectories", nargs="+", required=True, help="Halo eval --save_trajectories JSONL files")
    parser.add_argument("--manifest", nargs="+", required=True, help="Trusted Tread item manifest JSONL files")
    parser.add_argument("--out", required=True, help="Output JSONL: one mixed-reward group per item")
    args = parser.parse_args(argv)
    try:
        out = Path(args.out).resolve()
        if out in {Path(path).resolve(strict=True) for path in (*args.trajectories, *args.manifest)}:
            raise ValueError("--out cannot overwrite a trajectory or manifest")
        rows = build(args.trajectories, args.manifest)
        if not rows:
            raise ValueError("no mixed-reward train groups survived; collect more train rollouts or use SFT refresh")
        count = write_jsonl(out, rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.stdout.write(f"Wrote {count} offline GRPO groups to {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
