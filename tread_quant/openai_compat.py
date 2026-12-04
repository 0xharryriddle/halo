"""OpenAI-compatible transports, credential guards and fail-closed request metering."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from threading import Condition
from typing import Any, Protocol, cast

from httpx import URL
from openai import APIError, APIStatusError, OpenAI
from openai.types.chat import ChatCompletion

from tread_quant.store import read_jsonl

# https://docs.tokenfactory.nebius.com/api-reference/introduction.md
DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
DEFAULT_API_KEY_ENV = "NEBIUS_API_KEY"


class ChatAbort(RuntimeError):
    """The run cannot send another completion request."""


class ChatTransport(Protocol):
    live: bool

    def complete(self, **request: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class OpenAITransport:
    client: OpenAI = field(repr=False)
    live = True

    def complete(self, **request: Any) -> dict[str, Any]:
        response = self.client.chat.completions.create(**request)
        if not isinstance(response, ChatCompletion):
            raise ChatAbort("API returned a non-Chat-Completion response")
        # model_dump retains provider extensions such as reasoning_content in SDK 1.109.1.
        return response.model_dump(mode="json")


class ReplayTransport:
    """Read one raw OpenAI Chat Completion JSON object per request, in request order."""

    live = False

    def __init__(self, path: Path):
        self._records = cast(Generator[dict[str, Any], None, None], read_jsonl(path))

    def complete(self, **request: Any) -> dict[str, Any]:
        try:
            reply = next(self._records)
        except (StopIteration, OSError, ValueError):
            raise ChatAbort("Replay is exhausted or unreadable; supply a complete Chat Completion JSONL") from None
        if not isinstance(reply, dict):
            raise ChatAbort("Replay must contain one Chat Completion object per request")
        return reply

    def close(self) -> None:
        self._records.close()


def get_api_key(env_name: str) -> str:
    return os.environ.get(env_name, "")


def validate_client(transport: OpenAITransport, secret: str, base_url: str) -> None:
    """Require the configured credential and endpoint; only the meter may retry."""
    if not secret or transport.client.api_key != secret or transport.client.max_retries != 0:
        raise ValueError("Live transport needs the configured API key env and SDK max_retries=0")
    if transport.client.base_url != URL(base_url.rstrip("/") + "/"):
        raise ValueError("Live SDK base URL must match the configured endpoint")


def contains_secret(value: Any, secret: str) -> bool:
    if not secret:
        return False
    if isinstance(value, str):
        return secret in value
    if isinstance(value, dict):
        return any(contains_secret(k, secret) or contains_secret(v, secret) for k, v in value.items())
    if isinstance(value, list | tuple):
        return any(contains_secret(v, secret) for v in value)
    return False


@contextmanager
def quiet_http_logs() -> Iterator[None]:
    # SDK debug logs may include arbitrary provider bodies; log only sanitized status/accounting.
    loggers = [(logging.getLogger(name), logging.getLogger(name).level) for name in ("openai", "httpx", "httpcore")]
    try:
        for logger, _ in loggers:
            logger.setLevel(logging.CRITICAL + 1)
        yield
    finally:
        for logger, level in loggers:
            logger.setLevel(level)


@dataclass(frozen=True)
class RequestLimit:
    prompt_bound: int
    output_bound: int
    price_in_per_m: Decimal = Decimal(0)
    price_out_per_m: Decimal = Decimal(0)

    def cost(self, prompt: int, output: int) -> Decimal:
        return (prompt * self.price_in_per_m + output * self.price_out_per_m) / Decimal(1_000_000)


@dataclass
class RequestUsage:
    api_errors: int = 0
    api_retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class SpendMeter:
    max_usd: Decimal | None
    totals: dict[str, Any]
    secret: str = field(repr=False)
    label: str
    responses: int = 0
    cost: Decimal = Decimal(0)
    uncertain: Decimal = Decimal(0)
    reserved: Decimal = Decimal(0)
    stopped: bool = False
    reason: str | None = None
    condition: Condition = field(default_factory=Condition)

    def stop(self, reason: str | None = None) -> None:
        """Stop all further requests; the first reason given is reported to every withheld request."""
        with self.condition:
            self.stopped = True
            self.reason = self.reason or reason
            self.condition.notify_all()

    def _abort(self, message: str) -> ChatAbort:
        self.stop(message)
        return ChatAbort(message)

    def complete(
        self,
        transport: ChatTransport,
        request: dict[str, Any],
        limit: RequestLimit,
        usage: RequestUsage,
        *,
        backoff: Callable[[float], None],
    ) -> dict[str, Any]:
        """Reserve each dispatch including retries; validate and settle usage before returning a reply."""
        try:
            if contains_secret(request, self.secret):
                raise ChatAbort("Credential detected in the request; payload withheld")
            for retry in range(3):
                reservation = self._reserve(limit)
                if retry:
                    usage.api_retries += 1
                reply = None
                try:
                    reply = transport.complete(**request)
                except APIError as exc:
                    usage.api_errors += 1
                    with self.condition:
                        self.totals["api_errors"] += 1
                    status = exc.status_code if isinstance(exc, APIStatusError) else None
                    if retry == 2 or status is None or not (status == 429 or 500 <= status < 600):
                        reason = f"HTTP {status}" if status is not None else "transport or response failure"
                        raise ChatAbort(f"{self.label} API {reason}; no further requests sent") from None
                finally:
                    self._settle(reservation, limit, usage, reply)
                if reply is not None:
                    if contains_secret(reply.get("choices"), self.secret):
                        raise ChatAbort("Credential detected in the response; payload withheld")
                    return reply
                backoff(2**retry)
            raise ChatAbort(f"{self.label} transport returned no response")
        except BaseException as exc:
            self.stop(str(exc) or type(exc).__name__)
            raise

    def _reserve(self, limit: RequestLimit) -> Decimal:
        cap = self.max_usd
        amount = limit.cost(limit.prompt_bound, limit.output_bound) if cap is not None else Decimal(0)
        with self.condition:
            while not self.stopped:
                committed = self.cost + self.uncertain + amount
                if cap is not None and committed > cap:
                    raise self._abort(
                        f"{self.label} budget cannot cover the next worst-case request; request withheld"
                    )
                if cap is None or committed + self.reserved <= cap:
                    self.reserved += amount
                    return amount
                self.condition.wait()
        raise ChatAbort(f"{self.label} run already stopped ({self.reason or 'by the caller'}); request withheld")

    def _settle(
        self, reservation: Decimal, limit: RequestLimit, totals: RequestUsage, reply: dict[str, Any] | None
    ) -> None:
        usage = reply.get("usage") if isinstance(reply, dict) else None
        prompt = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        output = usage.get("completion_tokens") if isinstance(usage, dict) else None
        with self.condition:
            self.reserved -= reservation
            if type(prompt) is int and type(output) is int and min(prompt, output) >= 0:
                totals.input_tokens += prompt
                totals.output_tokens += output
                self.totals["input_tokens"] += prompt
                self.totals["output_tokens"] += output
                self.cost += limit.cost(prompt, output)
                self.totals["est_usd"] = float(self.cost)
                self.responses += 1
                if self.max_usd is not None and (prompt > limit.prompt_bound or output > limit.output_bound):
                    raise self._abort(
                        f"{self.label} usage exceeded the configured per-request token bounds; check provider billing"
                    )
                self.condition.notify_all()
                return
            if reservation:
                # A failed dispatch may have been billed. Do not reuse that budget for retries.
                self.uncertain += reservation
                self.totals["unconfirmed_usd_reserved"] = float(self.uncertain)
            if reply is not None:
                raise self._abort(f"{self.label} response lacks valid usage tokens; cannot enforce the budget")
            self.condition.notify_all()
