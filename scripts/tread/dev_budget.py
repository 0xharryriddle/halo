"""Print the preregistered generation-budget decision for a completed dev matrix."""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from transformers import AutoTokenizer

from halo.data.chat_render import render_chat_template
from halo.environments.episodes.episode_keys import OUTPUT_BUDGET_EXHAUSTED_KEY
from scripts.tread.eval_matrix import FAMILIES, RECEIPT_FILE, SEEDS, option
from tread_quant.budgets import load_budget_preregistration
from tread_quant.evalsum import episode_end_reason, load_eval_episodes, load_eval_items
from tread_quant.traces import render_assistant_turn_lengths, training_messages


def _trajectory_tokens(tokenizer, row: dict, meta: dict, *, harmony: bool) -> int:
    messages = row.get("messages")
    stats = row.get("stats") or {}
    generated = stats.get("completion_tokens")
    if not messages or type(generated) is not int or generated < 0:
        raise ValueError(f"missing dev trajectory or completion usage for {row['id']}")
    if messages[0] != {"role": "system", "content": meta["system_prompt"]}:
        raise ValueError(f"dev trajectory does not contain its recorded system prompt: {row['id']}")
    messages = training_messages(messages, drop_reasoning=not harmony)
    tools = meta["tools"] or None
    # Tread-Quant has one real user turn; recovery nudges can close the active Harmony analysis in history.
    # Each prefix is therefore checked, as well as the whole trajectory including a terminal tool output.
    lengths = render_assistant_turn_lengths(tokenizer, messages, tools, harmony=harmony)
    if not lengths or generated == 0 or stats.get("generations") != len(lengths):
        raise ValueError(f"missing or inconsistent sampled usage for {row['id']}")
    longest = 0
    sampled_lengths = iter(lengths)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = render_chat_template(tokenizer, messages[:i], tools=tools, add_generation_prompt=True)
        longest = max(longest, len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + next(sampled_lengths))
    visible = training_messages(messages, drop_reasoning=True) if harmony else messages
    visible_lengths = render_assistant_turn_lengths(tokenizer, visible, tools, harmony=harmony) if harmony else lengths
    full = render_chat_template(tokenizer, visible, tools=tools)
    context = len(tokenizer(full, add_special_tokens=False)["input_ids"]) - sum(visible_lengths)
    # Include all sampled tokens even when the server no longer carries earlier analysis or the parser normalized it.
    return max(longest, context + max(generated, sum(lengths)))


def decide(matrix: Path, tokenizer_path: Path) -> dict:
    """Use only a complete dev run at the original caps; never apply a raise."""
    preregistration = load_budget_preregistration()
    if preregistration.version != 1:
        raise ValueError("the one preregistered raise is already applied (amendment 3); no further raise exists")
    rule = preregistration.raise_rule
    receipt = json.loads((matrix / RECEIPT_FILE).read_text(encoding="utf-8"))
    if receipt.get("split") != rule.split or receipt.get("schema") != "tread-eval-run/1":
        raise ValueError("expected a completed dev evaluation matrix receipt")
    family = receipt["family"]
    if family not in FAMILIES:
        raise ValueError(f"unknown dev model family: {family}")
    budget = preregistration.families[family]
    per_turn, original = budget.rollout_max_tokens, budget.rollout_max_episode_tokens
    contract = receipt["contract"]
    if (contract["rollout_max_tokens"], contract["rollout_max_episode_tokens"]) != (per_turn, original):
        raise ValueError("the dev matrix must use the original preregistered generation budgets")
    harmony = family == "gpt-oss"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    items = load_eval_items([Path(receipt["manifest"])], rule.split)
    arms, seeds = [entry["name"] for entry in receipt["arms"]], receipt["seeds"]
    if not items or arms != ["raw-base", "prompted-base", "trained"] or tuple(seeds) != SEEDS:
        raise ValueError("dev matrix must contain every scheduled arm and seed")
    servers = receipt["servers"]
    if [entry["name"] for entry in servers] != arms:
        raise ValueError("dev receipt does not describe every arm's server")
    exhausted: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    longest = 0
    incomplete_context = False
    for server in servers:
        arm = server["name"]
        if int(option(server["argv"], "--max-model-len")) != rule.serving_window:
            raise ValueError(f"{arm}: dev server did not use the preregistered serving window")
        if [run["seed"] for run in server["runs"]] != seeds:
            raise ValueError(f"{arm}: dev receipt does not describe every seed")
        if harmony:
            tokenizer.chat_template = option(server["argv"], "--chat-template")
        template = tokenizer.chat_template
        if (
            not isinstance(template, str)
            or hashlib.sha256(template.encode()).hexdigest()
            != (receipt["arm_receipts"][arm]["chat_template"]["sha256"])
        ):
            raise ValueError(f"{arm}: tokenizer cannot reproduce the recorded serving template")
        for seed in seeds:
            meta, rows = load_eval_episodes(matrix / arm / f"seed-{seed}.jsonl", items, rule.split)
            rollout = meta["rollout"]
            if (meta["max_turns"], rollout["max_tokens"], rollout["max_episode_tokens"]) != (
                budget.max_turns,
                per_turn,
                original,
            ):
                raise ValueError(f"{arm} seed {seed}: dev trajectories differ from the frozen budget")
            if harmony and meta.get("keep_reasoning") is not True:
                raise ValueError(f"{arm} seed {seed}: GPT-OSS dev trajectories require --keep-reasoning")
            for row in rows:
                totals[arm] += 1
                reason = episode_end_reason(row, budget.max_turns)
                exhausted[arm] += reason == OUTPUT_BUDGET_EXHAUSTED_KEY
                if reason == "invalid_or_error":
                    incomplete_context = True
                else:
                    longest = max(longest, _trajectory_tokens(tokenizer, row, meta, harmony=harmony))
    raised = int(original * Fraction(str(rule.episode_budget_multiplier)))
    threshold = Fraction(rule.exhaustion_threshold_percent, 100)
    triggered = any(Fraction(exhausted[arm], totals[arm]) > threshold for arm in arms)
    fits = not incomplete_context and longest + raised - original <= rule.serving_window
    return {
        "family": family,
        "split": rule.split,
        "arms": {arm: {"episodes": totals[arm], "output_budget_exhausted": exhausted[arm]} for arm in arms},
        "threshold_exceeded": triggered,
        "longest_dev_trajectory_tokens": None if incomplete_context else longest,
        "extra_tokens": raised - original,
        "serving_window": rule.serving_window,
        "fits_window": fits,
        "decision": "raise_once" if triggered and fits else "no_raise",
        "recommended_episode_tokens": raised if triggered and fits else original,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="Completed dev eval_matrix output directory")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer snapshot used for serving")
    args = parser.parse_args(argv)
    try:
        result = decide(args.matrix, args.tokenizer.resolve(strict=True))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
