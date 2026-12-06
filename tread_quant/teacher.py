"""Collect oracle-verified train episodes from a GPT-OSS teacher or a JSONL replay."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from decimal import Decimal
from itertools import islice
from pathlib import Path
from time import sleep
from typing import Any
from urllib.parse import urlsplit

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SANDBOX_FAULT_INFRA, SANDBOX_FAULT_KEY
from halo.environments.episodes.messages import REASONING_KEYS, EnvStep
from halo.environments.rollouts.episode_loop import TurnGeneration, step_context_from_generation
from halo.environments.rollouts.eval_runner import serialize_trajectory
from tread_quant.budgets import load_budget_preregistration
from tread_quant.families import FAMILIES
from tread_quant.halo_env import ITEM_ID_FIELD, VERDICT_KEY, TreadQuantEnvironment
from tread_quant.items import TRAIN, Item
from tread_quant.openai_compat import (
    DEFAULT_API_KEY_ENV as DEFAULT_API_KEY_ENV,
)
from tread_quant.openai_compat import (
    DEFAULT_BASE_URL as DEFAULT_BASE_URL,
)
from tread_quant.openai_compat import (
    ChatAbort as TeacherAbort,
)
from tread_quant.openai_compat import (
    ChatTransport as TeacherTransport,
)
from tread_quant.openai_compat import (
    OpenAITransport as OpenAITransport,
)
from tread_quant.openai_compat import (
    ReplayTransport as ReplayTransport,
)
from tread_quant.openai_compat import (
    RequestLimit,
    RequestUsage,
    SpendMeter,
    contains_secret,
    get_api_key,
    quiet_http_logs,
    validate_client,
)
from tread_quant.runner import script_digest
from tread_quant.store import Manifest, allowed, read_jsonl
from tread_quant.traces import TRACKS, TraceRenderer, render_check, training_messages, written_solution

# https://docs.tokenfactory.nebius.com/ai-models-inference/json
DEFAULT_MODEL = "openai/gpt-oss-120b"
GPT_OSS_RENDER = TRACKS["ft-gpt-oss"]
STUDENT_MODEL = GPT_OSS_RENDER.model
GPT_OSS_CONTEXT_TOKENS = 131_072
# Twice the largest student turn cap leaves room for the teacher to finish its reasoning and tool call.
# The gpt-oss student's preregistered caps, so every collected trace fits the student (no paid drops at bundling).
_STUDENT_BUDGET = load_budget_preregistration().families["gpt-oss"]
TEACHER_MAX_TURN_TOKENS = _STUDENT_BUDGET.rollout_max_tokens
TEACHER_MAX_EPISODE_TOKENS = _STUDENT_BUDGET.rollout_max_episode_tokens
MAX_ATTEMPTS = 4
MAX_CONCURRENCY = 8


@dataclass(frozen=True)
class TeacherOptions:
    tokenizer: Path  # Local student snapshot; render checks never download a tokenizer.
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    api_key_env: str = DEFAULT_API_KEY_ENV
    reasoning_effort: str = "medium"
    probe_responses: int = 3
    attempts_per_item: int = 1
    concurrency: int = 1
    max_usd: Decimal | None = None
    price_in_per_m: Decimal | None = None
    price_out_per_m: Decimal | None = None
    prompt_token_bound: int | None = None

    def validate(self, *, live: bool) -> str:
        if not 1 <= self.attempts_per_item <= MAX_ATTEMPTS:
            raise ValueError(f"attempts_per_item must be between 1 and {MAX_ATTEMPTS}")
        if not 1 <= self.concurrency <= MAX_CONCURRENCY:
            raise ValueError(f"concurrency must be between 1 and {MAX_CONCURRENCY}")
        if self.probe_responses < 1:
            raise ValueError("probe_responses must be positive")
        if self.reasoning_effort not in ("low", "medium", "high"):
            raise ValueError("reasoning_effort must be low, medium or high")
        if not self.model.strip():
            raise ValueError("--model must not be empty")
        if not self.tokenizer.is_dir():
            raise ValueError("Supply a local GPT-OSS student tokenizer directory")
        prices = self.price_in_per_m, self.price_out_per_m
        if (live or self.max_usd is not None or any(p is not None for p in prices)) and any(
            p is None or not p.is_finite() or p < 0 for p in prices
        ):
            raise ValueError("Set both --price_in_per_m and --price_out_per_m to finite nonnegative USD prices")
        if live and self.max_usd is None:
            raise ValueError("Live collection requires --max_usd")
        if self.prompt_token_bound is not None and self.prompt_token_bound <= 0:
            raise ValueError("--prompt_token_bound must be positive")
        if self.max_usd is not None and self.model != DEFAULT_MODEL and self.prompt_token_bound is None:
            raise ValueError(
                "A custom teacher model needs --prompt_token_bound from its endpoint's hard context limit"
            )
        if self.max_usd is not None and (not self.max_usd.is_finite() or self.max_usd <= 0):
            raise ValueError("--max_usd must be finite and positive")
        try:
            url = urlsplit(self.base_url)
            host = url.hostname
        except ValueError:
            host = None
        if not host or url.scheme not in ("http", "https") or url.username is not None or url.query or url.fragment:
            raise ValueError(
                "--base_url must be an HTTP(S) API root without embedded credentials, queries or fragments"
            )
        return host


def select_items(
    manifest_path: Path, *, split: str = TRAIN, families: list[str] | None = None, max_items: int | None = None
) -> list[Item]:
    """Use sealed manifest order. Refuse non-train/held-out records before rebuilding any item."""
    if split != TRAIN:
        raise ValueError("Teacher collection accepts the train split only")
    if max_items is not None and max_items < 1:
        raise ValueError("max_items must be positive")
    requested = set(families or ())
    invalid = requested - FAMILIES.keys()
    if invalid:
        raise ValueError(f"Unknown teacher families: {sorted(invalid)}")
    for family in sorted(requested):
        if not allowed(family, TRAIN):
            raise ValueError(f"Teacher family {family} is held out")
    records = list(read_jsonl(manifest_path))
    for record in records:
        if record["split"] != TRAIN:
            raise ValueError("Teacher manifest must contain only the train split")
        if not allowed(record["family"], TRAIN):
            raise ValueError("Teacher manifest contains a held out family")
    manifest = Manifest(records)
    matches = (r["item_id"] for r in records if not requested or r["family"] in requested)
    items = [manifest.item(item_id) for item_id in islice(matches, max_items)]
    if not items:
        raise ValueError("No training items matched --families in the manifest")
    return items


@dataclass
class _Episode:
    item: Item
    index: int
    ids: list[int]
    step: EnvStep
    attempt: int = 1
    usage: RequestUsage = field(default_factory=RequestUsage)
    raw_reasoning: list[dict[str, Any]] = field(default_factory=list)
    responses: list[dict[str, Any]] = field(default_factory=list)
    missing_reasoning: bool = False


def assistant_turn(reply: dict[str, Any], output_tokens: int = 0) -> tuple[TurnGeneration, dict[str, Any]]:
    """Decode a native assistant turn, including either provider spelling of Harmony analysis."""
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise TeacherAbort("Teacher response must contain exactly one choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise TeacherAbort("Teacher response has no assistant message")
    raw = {key: message[key] for key in ("reasoning_content", "reasoning") if key in message}
    reasoning = next((value for value in raw.values() if isinstance(value, str) and value.strip()), "")
    content = message.get("content")
    calls = message.get("tool_calls")
    finish = choice.get("finish_reason")
    if (content is not None and not isinstance(content, str)) or (calls is not None and not isinstance(calls, list)):
        raise TeacherAbort("Teacher response has malformed assistant content or tool calls")
    if message.get("role") != "assistant" or finish not in ("stop", "tool_calls", "length", "abort"):
        raise TeacherAbort("Teacher response did not finish with a supported assistant turn")
    if any(
        not isinstance(call, dict)
        or call.get("type") != "function"
        or not isinstance(call.get("id"), str)
        or not isinstance(call.get("function"), dict)
        or not isinstance(call["function"].get("name"), str)
        or not isinstance(call["function"].get("arguments"), str)
        for call in calls or []
    ):
        raise TeacherAbort("Teacher response contains a malformed native tool call")
    if finish == "tool_calls" and not calls:
        raise TeacherAbort("Teacher response reported tool_calls but supplied no native calls")
    return TurnGeneration(content or "", calls or [], reasoning, output_tokens, finish), raw


@dataclass
class _Meter:
    options: TeacherOptions
    funnel: dict[str, Any]
    secret: str = field(repr=False)
    spend: SpendMeter = field(init=False)
    limit: RequestLimit = field(init=False)

    def __post_init__(self) -> None:
        self.spend = SpendMeter(self.options.max_usd, self.funnel, self.secret, "Teacher")
        self.limit = RequestLimit(
            self.options.prompt_token_bound or GPT_OSS_CONTEXT_TOKENS,
            TEACHER_MAX_TURN_TOKENS,
            self.options.price_in_per_m or Decimal(0),
            self.options.price_out_per_m or Decimal(0),
        )

    def complete(self, transport: TeacherTransport, episode: _Episode, tools: list[dict]) -> TurnGeneration:
        remaining = TEACHER_MAX_EPISODE_TOKENS - episode.usage.output_tokens
        limit = replace(self.limit, output_bound=min(self.limit.output_bound, remaining))
        request = {
            "model": self.options.model,
            "messages": episode.step.observation,
            "tools": tools,
            "tool_choice": "auto",
            "reasoning_effort": self.options.reasoning_effort,
            "max_completion_tokens": limit.output_bound,
            "n": 1,
            "stream": False,
        }
        try:
            reply = self.spend.complete(transport, request, limit, episode.usage, backoff=sleep)
            if reply["usage"]["completion_tokens"] > limit.output_bound:
                raise TeacherAbort("Teacher response exceeded the requested completion-token limit; payload withheld")
            return self._turn(episode, reply)
        except BaseException:
            self.spend.stop()
            raise

    def _turn(self, episode: _Episode, reply: dict[str, Any]) -> TurnGeneration:
        turn, raw = assistant_turn(reply, reply["usage"]["completion_tokens"])
        episode.raw_reasoning.append(raw)
        # Provider identity of this exact response, for release provenance (D-051).
        episode.responses.append({key: reply.get(key) for key in ("id", "model", "system_fingerprint")})
        if not turn.reasoning:
            episode.missing_reasoning = True
            with self.spend.condition:
                self.funnel["missing_reasoning"] += 1
                if self.spend.responses <= self.options.probe_responses:
                    raise TeacherAbort(f"Missing teacher reasoning text in probe response {self.spend.responses}")
        return turn


def bare_string_parameter(tool: dict) -> str | None:
    """The one required string parameter of an OpenAI tool schema, if that is its only required parameter.

    Same rule as ``TreadQuantEnvironment._coerce_tool_calls``, which repairs execution; this repairs training history.
    """
    function = tool.get("function", tool)
    parameters = function.get("parameters") or {}
    required = parameters.get("required") or []
    properties = parameters.get("properties") or {}
    if len(required) == 1 and (properties.get(required[0]) or {}).get("type") == "string":
        return required[0]
    return None


def _repair_bare_arguments(messages: list[dict], tools: list[dict]) -> list[dict]:
    """Rewrite bare-string arguments the environment executed as ``{param: raw}``; return the originals."""
    single = {tool.get("function", tool)["name"]: name for tool in tools if (name := bare_string_parameter(tool))}
    repairs = []
    for index, message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            raw, name = function.get("arguments"), function.get("name")
            if isinstance(raw, str) and raw.strip() and not raw.lstrip().startswith("{") and name in single:
                function["arguments"] = json.dumps({single[name]: raw}, ensure_ascii=False)
                repairs.append({"message": index, "tool": name, "original": raw})
    return repairs


_NUDGES = frozenset(
    getattr(TreadQuantEnvironment, name)
    for name in (
        "LENGTH_CUTOFF_NUDGE",
        "LENGTH_CUTOFF_IN_CALL_NUDGE",
        "LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING",
        "EMPTY_TURN_NUDGE",
        "EMPTY_TURN_NUDGE_NO_REASONING",
    )
)


def _drop_empty_turns(trajectory, messages: list[dict]) -> list[int] | None:
    """Remove each untrainable assistant turn (no call, no answer: nothing reached the environment) together with the
    environment's nudge that follows it, so a recovered win trains only on effectual turns, as RL masks them. Returns
    the removed assistant indices, or None if an untrainable turn is not such a pair."""
    if len(messages) != len(trajectory.messages):
        return None
    drop = []
    for index, message in enumerate(trajectory.messages):
        if message.role != "assistant" or not message.untrainable:
            continue
        following = messages[index + 1] if index + 1 < len(messages) else None
        if messages[index].get("tool_calls") or (messages[index].get("content") or "").strip():
            return None
        if following is None or following.get("role") != "user" or following.get("content") not in _NUDGES:
            return None
        drop.append(index)
    for index in reversed(drop):
        del messages[index : index + 2]
    return drop


def _renderable_episode(episode: _Episode, tools: list[dict], renderer: TraceRenderer) -> tuple[str, dict | None]:
    trajectory = episode.step.trajectory
    record = serialize_trajectory(trajectory, include_reasoning=True)
    messages = record["messages"]
    dropped = _drop_empty_turns(trajectory, messages)
    if dropped is None:
        return "untrainable_turn", None
    if dropped:
        record["dropped_empty_turns"] = dropped
    # A tool-call turn without analysis means the provider dropped reasoning; a final answer may carry none.
    if any(
        m.get("tool_calls") and not any(str(m.get(k) or "").strip() for k in (*REASONING_KEYS, "reasoning"))
        for m in messages
    ):
        return "missing_reasoning", None
    if repairs := _repair_bare_arguments(messages, tools):
        record["argument_repairs"] = repairs
    verdict = record["info"][VERDICT_KEY]
    script = written_solution(messages)
    if script is None or script_digest(script) != verdict.get("solution"):
        return "written_solution_mismatch", None
    if any(len(m["tool_calls"]) != 1 or m["content"] for m in messages if m.get("tool_calls")):
        return "unsupported_harmony_tool_turn", None
    try:
        record["messages"] = training_messages(messages)
    except ValueError:
        return "invalid_tool_arguments", None
    row = {"messages": record["messages"], "tools": tools, "item_id": episode.item.item_id}
    report = render_check(
        [row],
        renderer.model,
        GPT_OSS_RENDER.chat_template,
        GPT_OSS_RENDER.marker,
        GPT_OSS_RENDER.packing,
        renderer=renderer,
    )
    if report["rows_with_problems"]:
        return "render_check_failed", None
    record.update(
        type="episode",
        id=episode.item.item_id,
        index=episode.index,
        sample_index=episode.attempt - 1,
        stats={"completion_tokens": episode.usage.output_tokens},
    )
    return "accepted", record


def _disposition(
    episode: _Episode, tools: list[dict], meter: _Meter, renderer: TraceRenderer
) -> tuple[str, dict | None]:
    trajectory = episode.step.trajectory
    if trajectory.episode_invalid or trajectory.info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA:
        raise TeacherAbort("The teacher sandbox or oracle grader reported an infrastructure failure")
    if trajectory.truncated or not trajectory.info.get(COMPLETED_KEY):
        return "incomplete", None
    meter.funnel["graded"] += 1
    if trajectory.total_reward != 1 or trajectory.info[VERDICT_KEY].get("reward") != 1:
        return "oracle_failed", None
    meter.funnel["passed"] += 1
    meter.funnel["by_family"][episode.item.family]["passed"] += 1
    return _renderable_episode(episode, tools, renderer)


def _episode_log(episode: _Episode, status: str) -> dict[str, Any]:
    verdict = episode.step.trajectory.info.get(VERDICT_KEY) or {}
    return {
        "item_id": episode.item.item_id,
        "family": episode.item.family,
        "attempt": episode.attempt,
        "status": status,
        "turns": len(episode.raw_reasoning),
        "raw_reasoning": episode.raw_reasoning,
        "responses": episode.responses,
        "api_errors": episode.usage.api_errors,
        "api_retries": episode.usage.api_retries,
        "input_tokens": episode.usage.input_tokens,
        "output_tokens": episode.usage.output_tokens,
        "reward": verdict.get("reward"),
        "solution_sha256": verdict.get("solution") if verdict.get("reward") == 1 else None,
        "probes": verdict.get("probes"),
    }


def _start_episode(env: TreadQuantEnvironment, item: Item, index: int, attempt: int, funnel: dict) -> _Episode:
    ids, (step,) = env.reset([item.prompt], [{ITEM_ID_FIELD: item.item_id}])
    funnel["attempted"] += 1
    family = funnel["by_family"].setdefault(item.family, {"attempted": 0, "passed": 0, "accepted": 0})
    family["attempted"] += 1
    return _Episode(item, index, ids, step, attempt)


def collect(
    transport: TeacherTransport, env: TreadQuantEnvironment, items: list[Item], out: Path, options: TeacherOptions
) -> dict[str, Any]:
    """Collect using Halo's reset/step/grading path; take ownership of the environment for this run."""
    try:
        host = options.validate(live=transport.live)
        secret = get_api_key(options.api_key_env)
        if isinstance(transport, OpenAITransport):
            validate_client(transport, secret, options.base_url)
        if transport.live and not (env.sandbox.isolated and env.grader.confined):
            raise ValueError("Live teacher collection requires an isolated tool sandbox and confined grader")
        if env.max_turns != TreadQuantEnvironment.DEFAULT_MAX_TURNS or env.carry_reasoning not in (
            False,
            "current_turn",
        ):
            raise ValueError("Teacher requires the standard turn cap and at most the current turn's carried reasoning")
        if contains_secret([options.model, options.base_url], secret):
            raise ValueError("Credential detected in model or endpoint; supply it only through the API key env")
        if not items or len({item.item_id for item in items}) != len(items):
            raise ValueError("Provide distinct train items")
        for item in items:
            record = env.manifest.record(item.item_id)
            if record["split"] != TRAIN or item.split != TRAIN:
                raise ValueError("Teacher collection accepts the train split only")
            if record["family"] != item.family or not allowed(record["family"], TRAIN):
                raise ValueError("Teacher collection refuses mismatched or held out families")
        renderer = TraceRenderer(
            str(options.tokenizer),
            GPT_OSS_RENDER.chat_template,
            GPT_OSS_RENDER.marker,
            GPT_OSS_RENDER.packing,
            local_only=True,
        )
        with quiet_http_logs():
            return _collect(
                transport, env, items, out, _Meter(options, _funnel(options.model, host), secret), renderer
            )
    finally:
        env.close()


def _funnel(model: str, host: str) -> dict[str, Any]:
    return {
        "schema": "tread-teacher-funnel/1",
        "model": model,
        "base_url_host": host,
        "attempted": 0,
        "api_errors": 0,
        "missing_reasoning": 0,
        "graded": 0,
        "passed": 0,
        "accepted": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "est_usd": 0.0,
        "by_family": {},
    }


def _write_record(handle, record: dict, secret: str) -> None:
    if contains_secret(record, secret):
        raise TeacherAbort("Credential detected in an output record; payload withheld")
    handle.write(json.dumps(record, allow_nan=False) + "\n")
    handle.flush()


def _collect(
    transport: TeacherTransport,
    env: TreadQuantEnvironment,
    items: list[Item],
    out: Path,
    meter: _Meter,
    renderer: TraceRenderer,
) -> dict[str, Any]:
    options = meter.options
    tools = env.get_tools_schema()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("--out_dir must be new or empty so runs cannot overwrite or duplicate traces")
    active: list[_Episode] = []
    pending = iter(enumerate(items))
    with (
        (out / "teacher_episodes.jsonl").open("x", encoding="utf-8") as log,
        (out / "teacher_traces.jsonl").open("x", encoding="utf-8") as traces,
        (out / "teacher_funnel.json").open("x", encoding="utf-8") as funnel_file,
        ThreadPoolExecutor(max_workers=options.concurrency) as pool,
    ):
        try:
            _write_record(traces, {"type": "meta", "model": options.model}, meter.secret)
            while True:
                serial = meter.spend.responses < options.probe_responses or isinstance(transport, ReplayTransport)
                limit = 1 if serial else options.concurrency
                for index, item in islice(pending, limit - len(active)):
                    active.append(_start_episode(env, item, index, 1, meter.funnel))
                if not active:
                    break
                # Workers only make HTTP requests. Reset, tool execution (ContextVar-bound), grading
                # and record writes stay on the collector thread in episode order.
                batch = list(active)
                if len(batch) == 1:
                    turns = iter((meter.complete(transport, batch[0], tools),))
                else:
                    futures = [pool.submit(meter.complete, transport, episode, tools) for episode in batch]
                    turns = (future.result() for future in futures)
                for episode, turn in zip(batch, turns, strict=True):
                    exhausted = episode.usage.output_tokens >= TEACHER_MAX_EPISODE_TOKENS
                    (episode.step,) = env.step(
                        episode.ids, [turn.text], [step_context_from_generation(None, turn, last_turn=exhausted)]
                    )
                    if exhausted and not episode.step.done:
                        (episode.step,) = env.finalize_truncated(episode.ids)
                    if not episode.step.done:
                        continue
                    status, record = _disposition(episode, tools, meter, renderer)
                    if record is not None:
                        _write_record(traces, record, meter.secret)
                        meter.funnel["accepted"] += 1
                        meter.funnel["by_family"][episode.item.family]["accepted"] += 1
                    _write_record(log, _episode_log(episode, status), meter.secret)
                    active.remove(episode)
                    env.cleanup(episode.ids)
                    if record is None and episode.attempt < options.attempts_per_item:
                        active.append(
                            _start_episode(env, episode.item, episode.index, episode.attempt + 1, meter.funnel)
                        )
        finally:
            meter.spend.stop()
            pool.shutdown(wait=True)
            for episode in active:
                _write_record(log, _episode_log(episode, "aborted"), meter.secret)
            _write_record(funnel_file, meter.funnel, meter.secret)
    return meter.funnel
