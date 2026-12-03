"""Collect oracle-verified train episodes from a GPT-OSS teacher or a JSONL replay."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import islice
from pathlib import Path
from time import sleep
from typing import Any, Protocol, cast
from urllib.parse import urlsplit

from httpx import URL
from openai import APIError, APIStatusError, OpenAI
from openai.types.chat import ChatCompletion

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SANDBOX_FAULT_INFRA, SANDBOX_FAULT_KEY
from halo.environments.episodes.messages import EnvStep
from halo.environments.rollouts.episode_loop import TurnGeneration, step_context_from_generation
from halo.environments.rollouts.eval_runner import serialize_trajectory
from tread_quant.families import FAMILIES
from tread_quant.halo_env import ITEM_ID_FIELD, VERDICT_KEY, TreadQuantEnvironment
from tread_quant.items import TRAIN, Item
from tread_quant.runner import script_digest
from tread_quant.store import Manifest, allowed, read_jsonl
from tread_quant.traces import render_check, written_solution

# https://docs.tokenfactory.nebius.com/api-reference/introduction.md
DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
# https://docs.tokenfactory.nebius.com/ai-models-inference/json
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_API_KEY_ENV = "NEBIUS_API_KEY"
STUDENT_MODEL = "openai/gpt-oss-20b"
HARMONY_TEMPLATE = Path(__file__).resolve().parents[1] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
MAX_SFT_TOKENS = 16_384
MAX_ATTEMPTS = 4
MAX_CONCURRENCY = 8


class TeacherAbort(RuntimeError):
    """The run stopped before sending another request; the funnel records observed usage."""


class TeacherTransport(Protocol):
    live: bool

    def complete(self, **request: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class OpenAITransport:
    client: OpenAI = field(repr=False)
    live = True

    def complete(self, **request: Any) -> dict[str, Any]:
        response = self.client.chat.completions.create(**request)
        if not isinstance(response, ChatCompletion):
            raise TeacherAbort("Teacher API returned a non-Chat-Completion response")
        # model_dump retains provider extensions such as reasoning_content in SDK 1.109.1.
        return response.model_dump(mode="json")


class ReplayTransport:
    """Read one raw OpenAI Chat Completion JSON object per request, in request order."""

    live = False

    def __init__(self, path: Path):
        self._records = cast(Generator[dict[str, Any], None, None], read_jsonl(path))

    def complete(self, **request: Any) -> dict[str, Any]:
        try:
            return next(self._records)
        except (StopIteration, OSError, ValueError):
            raise TeacherAbort("Replay is exhausted or unreadable; supply a complete Chat Completion JSONL") from None

    def close(self) -> None:
        self._records.close()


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


def _contains_secret(value: Any, secret: str) -> bool:
    if not secret:
        return False
    if isinstance(value, str):
        return secret in value
    if isinstance(value, dict):
        return any(_contains_secret(k, secret) or _contains_secret(v, secret) for k, v in value.items())
    if isinstance(value, list | tuple):
        return any(_contains_secret(v, secret) for v in value)
    return False


@contextmanager
def _quiet_http_logs() -> Iterator[None]:
    # SDK debug logs may include arbitrary provider bodies; log only our sanitized status/accounting.
    loggers = [(logging.getLogger(name), logging.getLogger(name).level) for name in ("openai", "httpx", "httpcore")]
    try:
        for logger, _ in loggers:
            logger.setLevel(logging.CRITICAL + 1)
        yield
    finally:
        for logger, level in loggers:
            logger.setLevel(level)


@dataclass
class _Episode:
    item: Item
    index: int
    ids: list[int]
    step: EnvStep
    attempt: int = 1
    api_errors: int = 0
    api_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    raw_reasoning: list[dict[str, Any]] = field(default_factory=list)
    missing_reasoning: bool = False


@dataclass
class _Meter:
    options: TeacherOptions
    funnel: dict[str, Any]
    secret: str = field(repr=False)
    responses: int = 0
    cost: Decimal = Decimal(0)

    def complete(self, transport: TeacherTransport, episode: _Episode, tools: list[dict]) -> dict[str, Any]:
        for retry in range(3):
            cap = self.options.max_usd
            if cap is not None and self.cost >= cap:
                raise TeacherAbort("Teacher budget exhausted; no further requests sent")
            request = {
                "model": self.options.model,
                "messages": episode.step.observation,
                "tools": tools,
                "tool_choice": "auto",
                "reasoning_effort": self.options.reasoning_effort,
                "max_completion_tokens": MAX_SFT_TOKENS,
                "n": 1,
                "stream": False,
            }
            if _contains_secret(request, self.secret):
                raise TeacherAbort("Credential detected in the episode request; payload withheld")
            try:
                return transport.complete(**request)
            except APIError as exc:
                episode.api_errors += 1
                self.funnel["api_errors"] += 1
                status = exc.status_code if isinstance(exc, APIStatusError) else None
                if retry == 2 or status is None or not (status == 429 or 500 <= status < 600):
                    reason = f"HTTP {status}" if status is not None else "transport or response failure"
                    raise TeacherAbort(f"Teacher API {reason}; no further requests sent") from None
            episode.api_retries += 1
            sleep(2**retry)
        raise AssertionError("API retry loop exhausted without a verdict")

    def account(self, episode: _Episode, reply: dict[str, Any]) -> None:
        usage = reply.get("usage") if isinstance(reply, dict) else None
        prompt = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        output = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if type(prompt) is not int or type(output) is not int or min(prompt, output) < 0:
            raise TeacherAbort("Teacher response lacks valid usage tokens; cannot enforce the budget")
        episode.input_tokens += prompt
        episode.output_tokens += output
        self.funnel["input_tokens"] += prompt
        self.funnel["output_tokens"] += output
        self.cost += (
            prompt * (self.options.price_in_per_m or 0) + output * (self.options.price_out_per_m or 0)
        ) / Decimal(1_000_000)
        self.funnel["est_usd"] = float(self.cost)
        self.responses += 1

    def turn(self, episode: _Episode, reply: dict[str, Any]) -> TurnGeneration:
        self.account(episode, reply)
        choices = reply.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise TeacherAbort("Teacher response must contain exactly one choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise TeacherAbort("Teacher response has no assistant message")
        if _contains_secret(message, self.secret):
            raise TeacherAbort("Credential detected in the teacher response; payload withheld")
        raw = {key: message[key] for key in ("reasoning_content", "reasoning") if key in message}
        episode.raw_reasoning.append(raw)
        reasoning = next((value for value in raw.values() if isinstance(value, str) and value.strip()), "")
        if not reasoning:
            episode.missing_reasoning = True
            self.funnel["missing_reasoning"] += 1
            if self.responses <= self.options.probe_responses:
                raise TeacherAbort(f"Missing teacher reasoning text in probe response {self.responses}")
        if self.options.max_usd is not None and self.cost > self.options.max_usd:
            raise TeacherAbort("Teacher budget exceeded by returned usage; no further requests sent")
        content = message.get("content")
        calls = message.get("tool_calls")
        finish = choice.get("finish_reason")
        if (content is not None and not isinstance(content, str)) or (
            calls is not None and not isinstance(calls, list)
        ):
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
        return TurnGeneration(content or "", calls or [], reasoning, reply["usage"]["completion_tokens"], finish)


def _renderable_episode(episode: _Episode, tools: list[dict], tokenizer: Path) -> tuple[str, dict | None]:
    trajectory = episode.step.trajectory
    if episode.missing_reasoning:
        return "missing_reasoning", None
    if any(m.untrainable for m in trajectory.messages if m.role == "assistant"):
        return "untrainable_turn", None
    record = serialize_trajectory(trajectory, include_reasoning=True)
    messages = record["messages"]
    verdict = record["info"][VERDICT_KEY]
    script = written_solution(messages)
    if script is None or script_digest(script) != verdict.get("solution"):
        return "written_solution_mismatch", None
    for message in messages:
        if calls := message.get("tool_calls"):
            if len(calls) != 1 or message["content"]:
                return "unsupported_harmony_tool_turn", None
            # Halo Harmony reads call analysis from content; native Harmony rejects both content and thinking.
            message["content"] = message.pop("thinking")
            message.pop("reasoning_content", None)
    row = {"messages": messages, "tools": tools, "item_id": episode.item.item_id}
    report = render_check([row], str(tokenizer), str(HARMONY_TEMPLATE), "<|start|>assistant", packing=False)
    if report["rows_with_problems"]:
        return "render_check_failed", None
    if report["tokens"]["max"] > MAX_SFT_TOKENS:
        return "row_too_long", None
    record.update(type="episode", id=episode.item.item_id, index=episode.index, sample_index=episode.attempt - 1)
    return "accepted", record


def _disposition(episode: _Episode, tools: list[dict], meter: _Meter) -> tuple[str, dict | None]:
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
    return _renderable_episode(episode, tools, meter.options.tokenizer)


def _episode_log(episode: _Episode, status: str) -> dict[str, Any]:
    verdict = episode.step.trajectory.info.get(VERDICT_KEY) or {}
    return {
        "item_id": episode.item.item_id,
        "family": episode.item.family,
        "attempt": episode.attempt,
        "status": status,
        "turns": len(episode.raw_reasoning),
        "raw_reasoning": episode.raw_reasoning,
        "api_errors": episode.api_errors,
        "api_retries": episode.api_retries,
        "input_tokens": episode.input_tokens,
        "output_tokens": episode.output_tokens,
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
        secret = os.environ.get(options.api_key_env, "")
        if isinstance(transport, OpenAITransport):
            if not secret or transport.client.api_key != secret or transport.client.max_retries != 0:
                raise ValueError("Live teacher needs the configured API key env and SDK max_retries=0")
            if transport.client.base_url != URL(options.base_url.rstrip("/") + "/"):
                raise ValueError("Live SDK base URL must match the teacher configuration")
        if transport.live and not (env.sandbox.isolated and env.grader.confined):
            raise ValueError("Live teacher collection requires an isolated tool sandbox and confined grader")
        if env.max_turns != TreadQuantEnvironment.DEFAULT_MAX_TURNS or env.carry_reasoning:
            raise ValueError("Teacher requires the standard turn cap and an observation without carried reasoning")
        if _contains_secret([options.model, options.base_url], secret):
            raise ValueError("Credential detected in model or endpoint; supply it only through the API key env")
        if not items or len({item.item_id for item in items}) != len(items):
            raise ValueError("Provide distinct train items")
        for item in items:
            record = env.manifest.record(item.item_id)
            if record["split"] != TRAIN or item.split != TRAIN:
                raise ValueError("Teacher collection accepts the train split only")
            if record["family"] != item.family or not allowed(record["family"], TRAIN):
                raise ValueError("Teacher collection refuses mismatched or held out families")
        render_check([], str(options.tokenizer), str(HARMONY_TEMPLATE), "<|start|>assistant", packing=False)
        with _quiet_http_logs():
            return _collect(transport, env, items, out, _Meter(options, _funnel(options.model, host), secret))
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
    if _contains_secret(record, secret):
        raise TeacherAbort("Credential detected in an output record; payload withheld")
    handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    handle.flush()


def _collect(
    transport: TeacherTransport, env: TreadQuantEnvironment, items: list[Item], out: Path, meter: _Meter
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
    ):
        try:
            _write_record(traces, {"type": "meta", "model": options.model}, meter.secret)
            while True:
                # Serial probe and one unpriced HTTP request at a time, even with multiple open episodes.
                limit = 1 if meter.responses < options.probe_responses else options.concurrency
                for index, item in islice(pending, limit - len(active)):
                    active.append(_start_episode(env, item, index, 1, meter.funnel))
                if not active:
                    break
                episode = active[0]
                turn = meter.turn(episode, meter.complete(transport, episode, tools))
                (episode.step,) = env.step(episode.ids, [turn.text], [step_context_from_generation(None, turn)])
                if not episode.step.done:
                    active.append(active.pop(0))
                    continue
                status, record = _disposition(episode, tools, meter)
                if record is not None:
                    _write_record(traces, record, meter.secret)
                    meter.funnel["accepted"] += 1
                    meter.funnel["by_family"][episode.item.family]["accepted"] += 1
                _write_record(log, _episode_log(episode, status), meter.secret)
                active.pop(0)
                env.cleanup(episode.ids)
                if record is None and episode.attempt < options.attempts_per_item:
                    active.append(_start_episode(env, episode.item, episode.index, episode.attempt + 1, meter.funnel))
        finally:
            for episode in active:
                _write_record(log, _episode_log(episode, "aborted"), meter.secret)
            _write_record(funnel_file, meter.funnel, meter.secret)
    return meter.funnel
