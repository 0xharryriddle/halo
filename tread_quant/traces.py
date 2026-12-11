"""Supervised traces from verified episodes, and a check that a chat template trains what rollouts emit.

``build`` turns episode records (``eval_env.py --keep_reasoning`` trajectory JSONL, from any model or hosted teacher
run through the ``tread_quant`` environment) into SFT rows. ``--keep_reasoning`` preserves Harmony analysis targets.
An episode is kept only when all of these hold:

- its item is on the train split of the given manifests (dev, final and fresh items never become targets);
- it finished with a final answer, untruncated and not invalid, and the environment's verdict was reward 1;
- the ``solution.py`` it graded is the content of its last ``write_file`` call, byte for byte (same digest), so the
  trace shows the program that earned the reward;
- regrading that program and final message now, under the current oracles in a confined executor, still gives 1.

At most ``per_item`` distinct solutions are kept per item. Every drop is counted by reason in the report.

``render-check`` renders rows with a tokenizer and chat template through Halo's SFT row tokenizer, labels them with
Halo's own completion-span code, and checks that every assistant turn (its text, each call's name and the written
program) is trained while no prompt or tool output is, that call arguments are not double-encoded, and that the final
answer opens as the checkpoint's own template writes it.

    python -m tread_quant.traces build --trajectories runs/*.jsonl --manifest data/tread_quant/train.manifest.jsonl \
        --out traces/sft.jsonl --report traces/report.json
    python -m tread_quant.traces render-check --rows traces/sft.jsonl --model openai/gpt-oss-20b \
        --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --marker "<|start|>assistant"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from datasets import Dataset, DatasetDict, Features, Value
from jinja2 import TemplateError
from ruamel.yaml import YAML, YAMLError
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.checkpoint.reading import detect_model_type
from halo.data.chat_render import render_chat_template
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    build_training_labels,
    reject_untrainable_text_completions,
    resolve_eos_token_ids,
    resolve_span_bounds,
)
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, EPISODE_INVALID_KEY, SANDBOX_FAULT_KEY
from halo.environments.episodes.messages import REASONING_KEYS, Message, engine_view
from halo.environments.episodes.turn_recovery import EMPTY_TURNS_KEY, LENGTH_CUTOFF_TURNS_KEY
from halo.rewards.samples import CUT_TOOL_CALLS_KEY, REFUSED_CALL_IDS_KEY
from tread_quant.budgets import BUDGET_PREREGISTRATION, TRACK_FAMILIES, EpisodeBudget, load_budget_preregistration
from tread_quant.families import get_family
from tread_quant.halo_env import ITEM_KEY, VERDICT_KEY, tool_schemas
from tread_quant.items import TRAIN
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import grade, grade_seed
from tread_quant.refresh import (
    REFRESH_PREREGISTRATION,
    apply_refresh_gate,
    build_lineages,
    load_refresh_preregistration,
)
from tread_quant.row_provenance import (
    IDENTITY_FIELDS,
    attribution,
    episode_evidence,
    episode_producer,
    json_digest,
    producer_rights,
    replay_arguments,
)
from tread_quant.runner import SCRIPT_NAME, script_digest
from tread_quant.sandbox import build_executor
from tread_quant.store import Manifest, StoreError, read_episodes, read_jsonl, write_jsonl

MAX_SFT_TOKENS = 16_384  # Full SFT row, including prompt and tool outputs, not the generation budget.
BUDGET_DROP_REASONS = ("max_turns", "rollout_max_tokens", "rollout_max_episode_tokens")
HARMONY_TEMPLATE = Path(__file__).resolve().parents[1] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
ANALYSIS_CONTENT = "content_is_analysis"
_KEPT_MESSAGE_KEYS = ("role", "tool_calls", "tool_call_id", "name", *REASONING_KEYS, "reasoning", ANALYSIS_CONTENT)


@dataclass(frozen=True)
class TrackRender:
    model: str
    model_type: str
    chat_template: str | None
    marker: str
    packing: bool
    sft_recipe: str


TRACKS = {
    "ft-gpt-oss": TrackRender(
        "openai/gpt-oss-20b",
        "gpt_oss",
        str(HARMONY_TEMPLATE),
        "<|start|>assistant",
        False,
        "sft-gpt-oss-20b-lora.yaml",
    ),
    "ft-hf": TrackRender(
        "Qwen/Qwen3-4B-Instruct-2507", "qwen3", None, "<|im_start|>assistant\n", False, "sft-qwen3-4b-lora.yaml"
    ),
}


def harmony_assistant(content: str, calls: list[dict], reasoning: str) -> dict[str, Any]:
    """A Harmony training target with analysis separate from visible text."""
    if calls and (len(calls) != 1 or content):
        raise ValueError("Harmony tool turns require exactly one call and no visible text")
    return {"role": "assistant", "content": content, "thinking": reasoning, **({"tool_calls": calls} if calls else {})}


def training_messages(messages: list[dict], *, drop_reasoning: bool = False) -> list[dict]:
    """Canonical HF-renderable assistant history; convert marked legacy analysis without losing visible text."""
    result = []
    for source in messages:
        message = dict(source)
        marked = message.pop(ANALYSIS_CONTENT, False)
        if marked and (message.get("role") != "assistant" or not message.get("tool_calls")):
            raise ValueError(f"{ANALYSIS_CONTENT} must mark an assistant tool-call turn")
        if marked:
            message["thinking"] = message["content"]
            message["content"] = ""
        reasoning = next((message[key] for key in (*REASONING_KEYS, "reasoning") if message.get(key)), "")
        for field in (*REASONING_KEYS, "reasoning"):
            message.pop(field, None)
        if reasoning.strip() and not drop_reasoning:
            message["thinking"] = reasoning.strip()
        if calls := message.get("tool_calls"):
            message["tool_calls"] = [_canonical_call(call) for call in calls]
        result.append(message)
    return result


def _function(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function")
    return function if isinstance(function, dict) else call


def _clean_message(message: dict[str, Any]) -> dict[str, Any]:
    """The fields a chat template reads; empty optional fields are left out, ``content`` is always a string."""
    clean = {key: message[key] for key in _KEPT_MESSAGE_KEYS if message.get(key) not in (None, "", [])}
    clean["content"] = message.get("content") or ""
    return clean


def _arguments(call: dict[str, Any]) -> dict[str, Any] | None:
    arguments = _function(call).get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return None
    return arguments if isinstance(arguments, dict) else None


def _canonical_call(call: dict[str, Any]) -> dict[str, Any]:
    function = _function(call)
    arguments = _arguments(call)
    if arguments is None:
        raise ValueError(f"Tool call {function.get('name')!r} needs JSON object arguments")
    # vLLM's HF renderer parses history arguments; both Jinja templates use HF's tojson for objects.
    normalized = {**function, "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False)}
    return normalized if function is call else {**call, "function": normalized}


def _call_name(call: dict[str, Any]) -> str | None:
    name = _function(call).get("name")
    return name if isinstance(name, str) else None


def written_solution(messages: list[dict[str, Any]]) -> str | None:
    """The content of the last ``write_file`` call to ``solution.py``."""
    content = None
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            arguments = _arguments(call)
            if (
                _call_name(call) == "write_file"
                and arguments
                and arguments.get("path") in (SCRIPT_NAME, f"./{SCRIPT_NAME}")
            ):
                content = arguments.get("content")
    return content if isinstance(content, str) else None


def submitted_solution(messages: list[dict], verdict: dict) -> str | None:
    """Recover exactly the bytes graded, even when a shell or Python tool authored the final program."""
    expected = verdict.get("solution")
    if expected == "missing":
        return None
    written = written_solution(messages)
    if written is not None and script_digest(written) == expected:
        return written
    captured = verdict.get("script")
    if isinstance(captured, str) and script_digest(captured) == expected:
        return captured
    raise ValueError("trajectory has no digest-matched copy of the submitted program")


def final_message(messages: list[dict[str, Any]]) -> str | None:
    last = messages[-1] if messages else None
    if last is None or last.get("role") != "assistant" or last.get("tool_calls"):
        return None
    return last.get("content") if isinstance(last.get("content"), str) else None


def _episode_item_id(record: dict[str, Any]) -> str | None:
    item_id = (record.get("info") or {}).get(ITEM_KEY) or record.get("id")
    return item_id if isinstance(item_id, str) else None


def supervised_messages(messages: list[dict], *, drop_reasoning: bool = False) -> list[dict]:
    return training_messages([_clean_message(message) for message in messages], drop_reasoning=drop_reasoning)


def _build(
    episodes: Iterable[tuple[str, dict[str, Any], dict[str, Any]]],
    manifest: Manifest,
    *,
    per_item: int,
    grader_backend: str,
    rights: dict | None,
    allow_unconfined_grader: bool = False,
    grader_timeout: float = 60.0,
    source: str | None = None,
    renderer: TraceRenderer | None = None,
    budget: EpisodeBudget | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if per_item < 1:
        raise ValueError("--per-item must be positive")
    grader = build_executor(grader_backend)
    if not grader.confined and not allow_unconfined_grader:
        raise ValueError(f"grader backend {grader_backend!r} is unconfined; pass allow_unconfined_grader to use it")
    tools = json.dumps(tool_schemas())
    oracle_sha = oracle_digest()
    drops: Counter[str] = Counter()
    budget_drops: dict[str, int] = dict.fromkeys(BUDGET_DROP_REASONS, 0)
    kept_per_item: dict[str, set[str]] = defaultdict(set)
    rows: list[dict[str, Any]] = []
    seen = 0
    for path, meta, record in episodes:
        seen += 1
        if (split := meta.get("split")) is not None and split != TRAIN:
            drops[f"trajectory file is on the {split} split, not train"] += 1
            continue
        info = record.get("info") or {}
        verdict = info.get(VERDICT_KEY) or {}
        messages = record.get("messages") or []
        item_id = _episode_item_id(record)
        reason = _first_failure(record, info, verdict, messages)
        if reason is None and item_id is None:
            reason = "no item id"
        if reason is None and record.get("id", item_id) != item_id:
            reason = "trajectory item IDs disagree"
        if reason is None and item_id not in manifest:
            reason = "item not in the given manifests"
        if reason is not None or item_id is None:
            drops[reason or "no item id"] += 1
            continue
        try:
            item = manifest.item(item_id)
        except StoreError:
            drops["item could not be rebuilt from its manifest record"] += 1
            continue
        if item.split != TRAIN:
            drops[f"item is on the {item.split} split, not train"] += 1
            continue
        family = get_family(item.family)
        if family.protected:
            drops["protected family"] += 1
            continue
        users = [m.get("content") for m in messages if m.get("role") == "user"]
        if len(users) != 1 or not isinstance(users[0], str) or users[0].strip() != item.prompt.strip():
            drops["trajectory does not carry its manifest prompt"] += 1
            continue
        producer = episode_producer(meta, record)
        if not producer:
            drops["episode has no single recorded producer"] += 1
            continue
        if source is not None and source != producer:
            raise ValueError(f"{path}: --source does not match recorded producer {producer!r}")
        solution = written_solution(messages)
        digest = script_digest(solution) if solution is not None else None
        if solution is None or digest != verdict.get("solution"):
            drops["graded solution is not the last write_file of solution.py"] += 1
            continue
        stage = verdict.get("stage")
        try:
            options = replay_arguments(item, stage, digest)
        except ValueError as exc:
            drops[str(exc)] += 1
            continue
        if options is None or verdict.get("oracle_sha256", oracle_sha) != oracle_sha:
            drops["stage rejected or stale oracle digest"] += 1
            continue
        if renderer is not None and budget is not None:
            # Count a budget breach before a duplicate or per-item cap hides it: the frozen-budget
            # report is what the SFT recipe is audited against, and a duplicate row can still breach it.
            try:
                provisional = supervised_messages(messages, drop_reasoning=renderer.chat_template is None)
            except ValueError:
                drops["tool arguments or analysis annotations cannot be rendered"] += 1
                continue
            try:
                checked = render_check(
                    [{"messages": provisional, "tools": tools, "item_id": item_id}],
                    renderer.model,
                    renderer.chat_template,
                    renderer.marker,
                    renderer.packing,
                    renderer=renderer,
                    budget=budget,
                )
            except (TemplateError, TypeError, ValueError) as exc:
                drops[f"unrenderable episode: {type(exc).__name__}"] += 1
                continue
            if checked["problems"] or checked["tokens"]["max"] > MAX_SFT_TOKENS:
                drops["episode failed track mask, prefix or length check"] += 1
                continue
            if checked["budget_dropped"]:
                drops["episode exceeded frozen generation budget"] += 1
                for reason, count in checked["budget_drops"].items():
                    budget_drops[reason] += count
                continue
        if digest in kept_per_item[item_id] or len(kept_per_item[item_id]) >= per_item:
            drops["duplicate solution or per-item cap reached"] += 1
            continue
        message = final_message(messages)
        started = perf_counter()
        regrade = grade(
            grader,
            solution,
            item,
            family,
            message=message,
            seed=grade_seed(item.item_id),
            timeout=grader_timeout,
            **options,
        )
        regrade_seconds = perf_counter() - started
        if regrade.infra_error is not None:
            drops["regrade hit a grader infrastructure failure"] += 1
            continue
        if regrade.reward != 1:
            drops[f"regrade failed: {','.join(regrade.failed()) or 'inconclusive'}"] += 1
            continue
        probes = {name: probe.status for name, probe in regrade.probes.items()}
        if "probes" in verdict and verdict["probes"] != probes:
            drops["recorded probes differ from regrade"] += 1
            continue
        try:
            canonical = supervised_messages(
                messages, drop_reasoning=renderer is not None and renderer.chat_template is None
            )
        except ValueError:
            drops["tool arguments or analysis annotations cannot be rendered"] += 1
            continue
        identity = manifest.record(item_id)
        row = {
            "messages": canonical,
            "tools": tools,
            **{key: identity[key] for key in IDENTITY_FIELDS},
            "source": producer,
            "producer": producer,
            "oracle_sha256": oracle_sha,
            **episode_evidence(
                path,
                record,
                canonical,
                receipt={"disposition": "graded", "seed": grade_seed(item_id), "probes": probes, "stage": stage},
                reward=regrade.reward,
                solution_sha=digest,
                regrade_seconds=regrade_seconds,
            ),
        }
        if origin := attribution(record, producer, rights):
            row["attribution"] = origin
        if renderer is not None:
            try:
                checked = render_check(
                    [row],
                    renderer.model,
                    renderer.chat_template,
                    renderer.marker,
                    renderer.packing,
                    renderer=renderer,
                    budget=budget,
                )
            except (TemplateError, TypeError, ValueError) as exc:
                drops[f"unrenderable episode: {type(exc).__name__}"] += 1
                continue
            if checked["problems"] or checked["tokens"]["max"] > MAX_SFT_TOKENS:
                drops["episode failed track mask, prefix or length check"] += 1
                continue
            if budget is not None and checked["budget_dropped"]:
                drops["episode exceeded frozen generation budget"] += 1
                for reason, count in checked["budget_drops"].items():
                    budget_drops[reason] += count
                continue
        kept_per_item[item_id].add(digest)
        rows.append(row)
    report = {
        "episodes_read": seen,
        "rows_kept": len(rows),
        "items_covered": len(kept_per_item),
        "drops": dict(sorted(drops.items())),
        "by_family": dict(Counter(row["family"] for row in rows)),
        "by_variant": dict(Counter(row["variant"] for row in rows)),
        "by_source": dict(Counter(row["source"] for row in rows)),
        "per_item_cap": per_item,
    }
    if budget is not None:
        report["budget_drops"] = budget_drops
    return rows, report


def build(
    trajectories: list[str | Path],
    manifests: list[str | Path],
    *,
    per_item: int = 2,
    grader_backend: str = "bwrap",
    allow_unconfined_grader: bool = False,
    grader_timeout: float = 60.0,
    source: str | None = None,
    rights: Path | None = None,
    renderer: TraceRenderer | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Regrade train trajectories; with a renderer, require every row to pass the track's mask and prefix checks."""
    return _build(
        read_episodes(trajectories),
        Manifest.load(*manifests),
        per_item=per_item,
        grader_backend=grader_backend,
        allow_unconfined_grader=allow_unconfined_grader,
        grader_timeout=grader_timeout,
        source=source,
        rights=producer_rights(rights),
        renderer=renderer,
    )


def _refresh(args: argparse.Namespace, renderer: TraceRenderer) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    preregistration = load_refresh_preregistration()
    budget = load_budget_preregistration().families[TRACK_FAMILIES[args.track]]
    manifest = Manifest.load(*args.manifest)
    lineages = build_lineages(manifest.records(), preregistration)
    attempts = Counter(
        item_id
        for _, _, record in read_episodes(args.trajectories)
        if (item_id := _episode_item_id(record)) is not None and item_id in lineages
    )
    over_cap = {item_id: count for item_id, count in attempts.items() if count > preregistration.max_attempts_per_item}

    def attempt_bounded_episodes():
        observed: Counter[str] = Counter()
        for entry in read_episodes(args.trajectories):
            item_id = _episode_item_id(entry[2])
            if item_id is not None and item_id in lineages:
                observed[item_id] += 1
                if observed[item_id] > attempts[item_id]:
                    raise ValueError("train trajectory inputs changed during refresh")
                if item_id in over_cap:
                    continue
            yield entry
        if observed != attempts:
            raise ValueError("train trajectory inputs changed during refresh")

    rows, report = _build(
        attempt_bounded_episodes(),
        manifest,
        per_item=args.per_item,
        grader_backend=args.grader,
        renderer=renderer,
        budget=budget,
        rights=producer_rights(args.rights),
    )
    if over_cap:
        refused = sum(over_cap.values())
        report["episodes_read"] += refused
        report["drops"]["attempt cap exceeded for train item"] = refused
    return apply_refresh_gate(rows, report, preregistration, lineages, over_cap)


def _first_failure(record, info, verdict, messages) -> str | None:
    if record.get("generation_error") or info.get(EPISODE_ERROR_KEY):
        return "generation error"
    if info.get(EPISODE_INVALID_KEY) or info.get(SANDBOX_FAULT_KEY):
        return "episode invalid"
    if record.get("done") is not True or record.get("truncated") is not False:
        return "did not finish untruncated"
    if not verdict:
        return "no tread_quant verdict (not a tread_quant episode)"
    reward = verdict.get("reward")
    if type(reward) not in (int, float) or reward != 1:
        return "verdict reward 0"
    if not (final_message(messages) or "").strip():
        return "no final assistant message"
    if has_untrainable_turn(info, messages):
        return "episode contains an untrainable turn"
    return None


def has_untrainable_turn(info: dict, messages: list[dict]) -> bool:
    """A saved trajectory contains a recovery turn or a turn flagged as unfit for supervision."""
    return bool(info.get(EMPTY_TURNS_KEY) or info.get(LENGTH_CUTOFF_TURNS_KEY)) or any(
        m.get(CUT_TOOL_CALLS_KEY)
        or m.get(REFUSED_CALL_IDS_KEY)
        or m.get("untrainable")
        or m.get("role") not in {"system", "user", "assistant", "tool"}
        or (
            m.get("thinking_cap") is not None
            and m.get("reasoning_tokens") is not None
            and m["reasoning_tokens"] >= m["thinking_cap"]
        )
        for m in messages
    )


# --- render check ---


class TraceRenderer:
    """Resolve exactly the template, terminators and completion labels used for a track's SFT rows."""

    def __init__(self, model: str, chat_template: str | None, marker: str, packing: bool, *, local_only: bool = False):
        self.model, self.chat_template, self.marker, self.packing = model, chat_template, marker, packing
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=local_only)
        self.builtin = None
        if chat_template:
            self.builtin = AutoTokenizer.from_pretrained(model, local_files_only=local_only)
            self.tokenizer.chat_template = Path(chat_template).read_text()
        self.policy = PACKED_SPAN_POLICY if packing else PADDED_SPAN_POLICY
        self.eos = resolve_eos_token_ids(
            self.tokenizer,
            AutoConfig.from_pretrained(model, local_files_only=local_only),
            _generation_config(model, local_only=local_only),
        )
        reject_untrainable_text_completions(self.tokenizer, marker, self.eos, self.policy, "tread_quant render check")
        self.bounds = resolve_span_bounds(self.tokenizer, marker, self.eos)

    def render(self, row: dict) -> tuple[list[int], Any]:
        ids = tokenize_training_row(row, self.tokenizer, self.eos, conversation_field="messages", tools_field="tools")[
            "input_ids"
        ]
        labels = build_training_labels(
            torch.tensor([ids]),
            self.tokenizer,
            self.marker,
            True,
            eos_token_ids=self.eos,
            span_policy=self.policy,
            span_bounds=self.bounds,
        )[0]
        return ids, labels


def render_assistant_turn_lengths(tokenizer, messages: list[dict], tools: Any, *, harmony: bool) -> list[int]:
    """Count sampled tokens after the generation prompt, through the rendered stop, for each assistant turn."""
    schemas = json.loads(tools) if isinstance(tools, str) else tools
    lengths = []
    for i, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        history = messages[:i]
        if harmony and len(message.get("tool_calls") or []) > 1:
            raise ValueError("Harmony renders at most one tool call per assistant turn")
        prompt = render_chat_template(tokenizer, history, tools=schemas, add_generation_prompt=True)
        completed = render_chat_template(tokenizer, [*history, message], tools=schemas)
        if not completed.startswith(prompt):
            raise ValueError("completed assistant turn does not extend its generation prompt")
        # Qwen's template inserts a separator after the sampled stop token.
        if not harmony:
            completed = completed.removesuffix("\n")
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        tokens = tokenizer(completed, add_special_tokens=False)["input_ids"]
        if tokens[: len(prefix)] != prefix:
            raise ValueError("completed assistant turn does not preserve the generation prompt token prefix")
        lengths.append(len(tokens) - len(prefix))
    return lengths


def budget_violations(lengths: list[int], budget: EpisodeBudget) -> tuple[str, ...]:
    return tuple(
        name
        for name, exceeded in zip(
            BUDGET_DROP_REASONS,
            (
                len(lengths) > budget.max_turns,
                max(lengths, default=0) > budget.rollout_max_tokens,
                sum(lengths) > budget.rollout_max_episode_tokens,
            ),
            strict=True,
        )
        if exceeded
    )


def render_check(
    rows: list[dict[str, Any]],
    model: str,
    chat_template: str | None,
    marker: str,
    packing: bool = True,
    *,
    renderer: TraceRenderer | None = None,
    budget: EpisodeBudget | None = None,
) -> dict[str, Any]:
    renderer = renderer or TraceRenderer(model, chat_template, marker, packing)
    if (model, chat_template, marker, packing) != (
        renderer.model,
        renderer.chat_template,
        renderer.marker,
        renderer.packing,
    ):
        raise ValueError("render_check and its tokenizer must use the same track render settings")
    tokenizer, builtin, eos = renderer.tokenizer, renderer.builtin, renderer.eos
    problems: Counter[str] = Counter()
    lengths: list[int] = []
    examples: dict[str, str] = {}
    openers: Counter[str] = Counter()
    served_turns = served_mismatches = 0
    flagged = budget_dropped = 0
    budget_drops: dict[str, int] = dict.fromkeys(BUDGET_DROP_REASONS, 0)
    harmony = chat_template is not None and Path(chat_template).resolve() == HARMONY_TEMPLATE
    for row in rows:
        messages = training_messages(row["messages"], drop_reasoning=marker == TRACKS["ft-hf"].marker)
        halo_row = {"messages": messages, "tools": row.get("tools")}
        ids, labels = renderer.render(halo_row)
        text = tokenizer.decode(ids)
        lengths.append(len(ids))
        trained = _segments(tokenizer, ids, labels.tolist())
        opener = _final_opener(text, marker, messages)
        openers[opener] += 1
        failed = {name for name, ok in _row_checks(messages, trained) if not ok}
        turns, mismatches = _served_prefix_mismatches(tokenizer, messages, row.get("tools"), ids, harmony=harmony)
        served_turns, served_mismatches = served_turns + turns, served_mismatches + mismatches
        if mismatches:
            # The model trains on a history the server never shows it: e.g. a training template that writes the tool
            # namespace or earlier reasoning differently from the template vLLM is given.
            failed.add("served prompt is not a token prefix of the training render")
        if builtin is not None:
            native = tokenize_training_row(halo_row, builtin, eos, conversation_field="messages", tools_field="tools")
            if _final_opener(builtin.decode(native["input_ids"]), marker, messages) != opener:
                failed.add("final answer opens unlike the checkpoint's own template")
        if budget is not None and not failed:
            violations = budget_violations(
                render_assistant_turn_lengths(tokenizer, messages, row.get("tools"), harmony=harmony), budget
            )
            budget_dropped += bool(violations)
            for name in violations:
                budget_drops[name] += 1
        flagged += bool(failed)
        for name in failed:
            problems[name] += 1
            examples.setdefault(name, row["item_id"])
    lengths.sort()
    return {
        **({"budget_drops": budget_drops, "budget_dropped": budget_dropped} if budget is not None else {}),
        "model": model,
        "chat_template": chat_template,
        "marker": marker,
        "span_policy": "packed" if packing else "padded",
        "rows": len(rows),
        "rows_with_problems": flagged,
        "problems": dict(problems),
        "first_item_per_problem": examples,
        # How the final answer's turn opens, to compare with what the served model emits (a harmony final channel).
        "final_answer_openers": dict(openers),
        # Each assistant turn's served prompt (the same template over the history, with the generation prompt) must
        # be a token prefix of the training render.
        "served_prefix": {"assistant_turns": served_turns, "mismatches": served_mismatches},
        "tokens": {
            "p50": lengths[len(lengths) // 2] if lengths else 0,
            "p95": lengths[int(len(lengths) * 0.95)] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
        },
    }


def _served_prefix_mismatches(
    tokenizer: Any, messages: list[dict[str, Any]], tools: Any, ids: list[int], *, harmony: bool
) -> tuple[int, int]:
    """Assistant turns, and those whose served prompt's token IDs are not a prefix of the training row's ``ids``. The
    active Harmony analysis must be present until its user turn closes."""
    schemas = json.loads(tools) if isinstance(tools, str) else tools
    turns = mismatches = 0
    for k, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        turns += 1
        history = messages[:k]
        if harmony:
            view = engine_view([Message.from_dict(m) for m in history], "current_turn")
            history = [m.to_dict(include_thinking=True) for m in view]
        served = (
            render_chat_template(tokenizer, history, tools=schemas, add_generation_prompt=True)
            if harmony
            else (tokenizer.apply_chat_template(history, tools=schemas, tokenize=False, add_generation_prompt=True))
        )
        prefix = tokenizer(served, add_special_tokens=False)["input_ids"]
        mismatches += ids[: len(prefix)] != prefix
    return turns, mismatches


def _generation_config(model: str, *, local_only: bool):
    try:
        return GenerationConfig.from_pretrained(model, local_files_only=local_only)
    except OSError:  # a checkpoint without generation_config.json
        return None


def _final_opener(text: str, marker: str, messages: list[dict[str, Any]]) -> str:
    """The rendered text from the final answer turn's marker to its content."""
    answer = (final_message(messages) or "").strip()[:40]
    end = text.rfind(answer) if answer else -1
    start = text.rfind(marker, 0, end) if end >= 0 else -1
    return text[start:end] if start >= 0 else "(not found)"


def _segments(tokenizer, ids: list[int], labels: list[int]) -> list[str]:
    segments, current = [], []
    for token, label in zip(ids, labels, strict=True):
        if label != -100:
            current.append(token)
        elif current:
            segments.append(tokenizer.decode(current))
            current = []
    if current:
        segments.append(tokenizer.decode(current))
    return segments


def _row_checks(messages: list[dict[str, Any]], trained: list[str]) -> Iterator[tuple[str, bool]]:
    trained_text = "\n".join(trained)
    assistant_text = "\n".join(
        str(field)
        for message in messages
        if message.get("role") == "assistant"
        for field in (
            message.get("content"),
            message.get("thinking"),
            *(_function(call).get("arguments") for call in message.get("tool_calls") or []),
        )
        if field
    )
    final = messages[-1] if messages and messages[-1].get("role") == "assistant" else None
    reasoning = (final or {}).get("thinking") or ""
    if reasoning.strip() and not final.get("tool_calls"):  # type: ignore[union-attr]
        yield "final reasoning not trained", reasoning.strip()[:80] in trained_text
    for message in messages:
        role, content = message.get("role"), message.get("content") or ""
        probe = content.strip()[:120]
        if role == "assistant":
            if message.get("tool_calls") and message.get("thinking"):
                yield "tool-call reasoning not trained", message["thinking"][:80] in trained_text
            if probe:
                yield "assistant text not trained", probe in trained_text
            for call in message.get("tool_calls") or []:
                yield "call name not trained", (_call_name(call) or "") in trained_text
                arguments = _function(call).get("arguments")
                if isinstance(arguments, str):
                    # Check the call target, not escaped JSON in context (Harmony quotes tool results).
                    yield (
                        "call arguments not trained as a JSON object",
                        (_arguments(call) is not None and arguments.strip() in trained_text),
                    )
                code = (_arguments(call) or {}).get("content")
                if isinstance(code, str) and code.strip():
                    first = code.strip().splitlines()[0][:80]
                    yield "written program not trained", first in trained_text
        elif role in ("user", "tool", "system") and len(probe) >= 40:
            # An assistant may quote a tool reply verbatim (e.g. its results file); the reply itself is masked only if
            # the probe occurs in trained text no more often than in the assistant's own trainable fields.
            yield f"{role} text trained", trained_text.count(probe[:80]) <= assistant_text.count(probe[:80])


def bundle(
    row_files: list[str | Path],
    out: str | Path,
    test_fraction: float = 0.05,
    drop_reasoning: bool = False,
    *,
    tokenizer: str | Path,
    min_replay_share: Fraction | float = Fraction(1, 4),
) -> dict[str, Any]:
    """Save an item-split Halo dataset only if its train split meets both replay floors."""
    if not 0 <= test_fraction < 1:
        raise ValueError(f"test_fraction must be in [0, 1), got {test_fraction}")
    if not 0 <= min_replay_share <= 1:
        raise ValueError("min_replay_share must be between 0 and 1")
    min_replay_share = Fraction(str(min_replay_share))
    track = "ft-hf" if drop_reasoning else "ft-gpt-oss"
    spec = TRACKS[track]
    budget = load_budget_preregistration().families[TRACK_FAMILIES[track]]
    budget_drops: dict[str, int] = dict.fromkeys(BUDGET_DROP_REASONS, 0)
    budget_dropped = 0
    renderer = TraceRenderer(str(tokenizer), spec.chat_template, spec.marker, spec.packing, local_only=True)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "test": []}
    train_tokens = replay_rows = replay_tokens = 0
    for path in row_files:
        for row in read_jsonl(path):
            if not isinstance(row.get("messages"), list):
                raise ValueError(f"{path}: a row without a messages list")
            key = str(row.get("item_id") or json.dumps(row["messages"], sort_keys=True))
            bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
            split = "test" if bucket < test_fraction else "train"
            tools = row.get("tools")
            messages = training_messages(row["messages"], drop_reasoning=drop_reasoning)
            violations = budget_violations(
                render_assistant_turn_lengths(renderer.tokenizer, messages, tools, harmony=not drop_reasoning), budget
            )
            if violations:
                budget_dropped += 1
                for reason in violations:
                    budget_drops[reason] += 1
                continue
            provenance = {
                key: value
                for key, value in row.items()
                if key not in {"messages", "tools", "item_id", "source", "attribution", "replay_mode"}
            }
            if row.get("replay_mode"):
                provenance.update(
                    producer=(row["attribution"].get("generated_by") or row["source"]),
                    oracle_receipt={"disposition": "not_applicable"},
                    oracle_sha256=None,
                    reward=None,
                )
            if "trace_sha256" in row:
                if row["trace_sha256"] != json_digest(row["messages"]):
                    raise ValueError(f"{path}: row {key} has a mismatched trace_sha256")
                provenance["source_trace_sha256"] = row["trace_sha256"]
            provenance["trace_sha256"] = json_digest(messages)
            saved = {
                "messages": json.dumps(messages),
                "tools": tools if isinstance(tools, str) or tools is None else json.dumps(tools),
                "item_id": row.get("item_id"),
                "source": row.get("source"),
                "attribution": json.dumps(row["attribution"], sort_keys=True) if "attribution" in row else None,
                "replay_mode": row.get("replay_mode"),
                "provenance": json.dumps(provenance, sort_keys=True),
            }
            ids, labels = renderer.render({"messages": saved["messages"], "tools": saved["tools"]})
            trained = int((labels != -100).sum().item())
            if len(ids) > MAX_SFT_TOKENS or not trained:
                raise ValueError(
                    f"{path}: row {key} has {len(ids)} tokens and {trained} targets; would not train intact"
                )
            if split == "train":
                train_tokens += trained
                if str(saved["source"] or "").startswith("replay:"):
                    replay_rows += 1
                    replay_tokens += trained
            splits[split].append(saved)
    train_rows = len(splits["train"])
    episode_share = Fraction(replay_rows, train_rows) if train_rows else Fraction(0)
    token_share = Fraction(replay_tokens, train_tokens) if train_tokens else Fraction(0)
    if not train_rows or min(episode_share, token_share) < min_replay_share:
        raise ValueError(
            f"Train replay below minimum {float(min_replay_share):.2%}: "
            f"episodes {replay_rows}/{train_rows} ({float(episode_share):.2%}), "
            f"supervised target tokens {replay_tokens}/{train_tokens} ({float(token_share):.2%}); "
            f"frozen budget excluded {budget_dropped} rows: {budget_drops}"
        )
    features = Features({field: Value("string") for field in splits["train"][0]})
    DatasetDict(
        {
            name: Dataset.from_list(rows, features=features)
            if rows
            else Dataset.from_dict({field: [] for field in features}, features=features)
            for name, rows in splits.items()
        }
    ).save_to_disk(str(out), num_shards=dict.fromkeys(splits, 1))
    return {
        "train": train_rows,
        "test": len(splits["test"]),
        "budget_dropped": budget_dropped,
        "budget_drops": budget_drops,
        "train_target_tokens": train_tokens,
        "replay_episodes": replay_rows,
        "replay_target_tokens": replay_tokens,
        "replay_episode_share": float(episode_share),
        "replay_token_share": float(token_share),
    }


def write_refresh_config(track: str, dataset: Path, warm_start: Path, output: Path) -> None:
    """Copy the track recipe with only the dataset and new LoRA base changed."""
    spec = TRACKS[track]
    if not (dataset / "dataset_dict.json").is_file():
        raise ValueError("--dataset must be a completed traces bundle")
    if detect_model_type(str(warm_start)) != spec.model_type or (warm_start / "adapter_config.json").exists():
        raise ValueError(f"--warm-start must be the standalone {spec.model_type} export")
    recipe = Path(__file__).with_name("configs") / spec.sft_recipe
    yaml = YAML(typ="safe")
    config = yaml.load(recipe)
    config.update(dataset=[str(dataset)], model_name_or_path=str(warm_start))
    config.pop("model_revision", None)
    if output.suffix not in (".yaml", ".yml"):
        raise ValueError("--out must name a new YAML file")
    with output.open("x", encoding="utf-8") as f:
        yaml.dump(config, f)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tread_quant.traces", description="Verified SFT traces and render checks.")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "refresh"):
        b = commands.add_parser(command, help=f"{command.capitalize()} SFT rows from oracle-verified train episodes")
        b.add_argument("--trajectories", nargs="+", required=True, help="Structured Halo episode JSONL input files")
        b.add_argument("--manifest", nargs="+", required=True, help="Trusted item manifest JSONL files")
        b.add_argument("--out", required=True, help="Output SFT row JSONL")
        b.add_argument("--report", required=True, help="Output JSON with accepted counts and drop reasons")
        b.add_argument("--per-item", type=int, default=2, help="Maximum distinct passing solutions per item")
        b.add_argument("--rights", type=Path, help="Reviewed license, revision and evidence by recorded producer")
        b.add_argument("--grader", default="bwrap", help="Confined oracle replay backend (default: bwrap)")
        if command == "build":
            b.add_argument("--allow-unconfined-grader", action="store_true", help="Allow trusted local fixtures only")
            b.add_argument("--source", help="Require this recorded producer; never relabel another policy's episodes")
        else:
            b.add_argument("--track", choices=TRACKS, required=True, help="Use this track's SFT template and mask")
            b.add_argument("--tokenizer", required=True, help="Local tokenizer snapshot for the target SFT track")
    config = commands.add_parser("refresh-config", help="Write the Halo SFT recipe for a refresh bundle")
    config.add_argument("--track", choices=TRACKS, required=True, help="SFT track to copy")
    config.add_argument("--dataset", type=Path, required=True, help="Completed refresh bundle directory")
    config.add_argument("--warm-start", type=Path, required=True, help="Standalone SFT checkpoint used as the base")
    config.add_argument("--out", type=Path, required=True, help="New training YAML path")
    d = commands.add_parser("bundle")
    d.add_argument("--rows", nargs="+", required=True, help="trace rows, then any replay rows in the same format")
    d.add_argument("--out", required=True)
    d.add_argument("--test-fraction", type=float, default=0.05)
    d.add_argument("--tokenizer", required=True, help="local tokenizer snapshot or already cached model ID")
    d.add_argument("--min_replay_share", "--min-replay-share", type=Fraction, default=Fraction(1, 4))
    d.add_argument("--drop-reasoning", action="store_true", help="for a model whose template writes no reasoning")
    r = commands.add_parser("render-check")
    r.add_argument("--rows", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--chat-template", default=None)
    r.add_argument("--marker", required=True)
    r.add_argument("--padded", action="store_true", help="check the padded span policy instead of the packed one")
    r.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command in ("build", "refresh"):
        try:
            sources = {Path(path).resolve(strict=True) for path in (*args.trajectories, *args.manifest)}
            if args.rights:
                sources.add(args.rights.resolve(strict=True))
            output, report_path = (Path(path).resolve() for path in (args.out, args.report))
            if args.command == "refresh":
                sources.update((REFRESH_PREREGISTRATION.resolve(), BUDGET_PREREGISTRATION.resolve()))
            if output == report_path or {output, report_path} & sources:
                raise ValueError("--out and --report must be distinct and not overwrite inputs")
            if args.command == "refresh":
                if output.exists():
                    raise ValueError("--out must name a new path for refresh rows")
                spec = TRACKS[args.track]
                tokenizer = str(Path(args.tokenizer).resolve(strict=True))
                if detect_model_type(tokenizer) != spec.model_type:
                    raise ValueError(f"--tokenizer must be a local {spec.model_type} snapshot for {args.track}")
                renderer = TraceRenderer(tokenizer, spec.chat_template, spec.marker, spec.packing, local_only=True)
                rows, report = _refresh(args, renderer)
            else:
                rows, report = build(
                    args.trajectories,
                    args.manifest,
                    rights=args.rights,
                    per_item=args.per_item,
                    grader_backend=args.grader,
                    allow_unconfined_grader=args.allow_unconfined_grader,
                    source=args.source,
                )
            report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if report.get("verdict") == "skip":
                raise ValueError(f"refresh verdict: skip; see {report_path}")
            if not rows:
                raise ValueError(f"no verified train rows survived; see {report_path}")
            write_jsonl(output, rows)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return 0
    if args.command == "refresh-config":
        try:
            write_refresh_config(args.track, args.dataset.resolve(), args.warm_start.resolve(), args.out)
        except (OSError, ValueError, YAMLError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "bundle":
        try:
            report = bundle(
                args.rows,
                args.out,
                args.test_fraction,
                args.drop_reasoning,
                tokenizer=args.tokenizer,
                min_replay_share=args.min_replay_share,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        sys.stdout.write(json.dumps(report) + "\n")
        return 0
    rows = list(read_jsonl(args.rows))
    if args.limit:
        rows = rows[: args.limit]
    report = render_check(rows, args.model, args.chat_template, args.marker, packing=not args.padded)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
