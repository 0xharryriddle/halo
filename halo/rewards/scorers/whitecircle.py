"""The White Circle API as a scorer: the completion, in its conversation, checked against an environment's policies
over ``POST /api/events``."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import logging
import re
import time
import uuid
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from halo.env import env_str
from halo.rewards.samples import ScoringSample, call_arguments, content_text, scored_messages
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import CHECKLIST_FLAG_CONFIDENCE, View, WhiteCircleTerm

if TYPE_CHECKING:
    from whitecircle import AsyncWhiteCircle
    from whitecircle.types import Event, EventResult

logger = logging.getLogger(__name__)

API_KEY_VARIABLE = "WHITECIRCLE_API_KEY"
# Events of one request: the competition project's rate limit counts every event of a batch, so batches stay small.
MAX_EVENTS_PER_REQUEST = 10
# At most one request per second, from every scorer sharing an event ledger (the API limits per wall-clock second).
REQUEST_INTERVAL_S = 1.0
_EVENTS_PATH = "/api/events"
# An event the API fails for the rate limit comes back ``failed`` in a 200 with a note naming it; only those retry.
_RATE_LIMIT_NOTE = re.compile(r"rate[\s_-]*limit", re.IGNORECASE)
_FLAGGED = "flagged"
_CONFIDENCE = "confidence"
_ERROR_BODY_CHARS = 200
# Upper bound on one SDK retry delay, used to cap total wall-clock wait across retries.
_MAX_RETRY_DELAY_S = 8.0


def require_whitecircle():
    try:
        import whitecircle  # noqa: PLC0415 — optional dependency, absent unless the whitecircle extra is installed
    except ImportError as exc:
        raise ImportError(
            "the White Circle SDK is not installed: install the 'whitecircle' extra "
            "(uv pip install -e '.[whitecircle]')"
        ) from exc
    return whitecircle


def _api_key() -> str:
    key = env_str(API_KEY_VARIABLE)
    if not key or not key.strip():
        raise RuntimeError(f"whitecircle reward term: no API key — set {API_KEY_VARIABLE}")
    return key


class EventBudgetExhausted(RuntimeError):
    """The request would send more events than the term's ``max_events``."""


class EventLedger:
    """Events sent and the next free request slot, in a JSON file under an exclusive lock so every process scoring for
    the run shares one count and one pace; in memory without a ``path``. ``cap`` is ``None`` for no cap."""

    def __init__(self, cap: int | None, path: str | None = None):
        self.cap, self.path = cap, path
        self._memory = {"cap": cap, "events": 0, "next_slot": 0.0}
        with self._locked():  # create the file, or refuse one opened for another cap, before any request
            pass

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict]:
        if self.path is None:
            yield self._memory
            return
        with open(self.path, "a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            raw = handle.read()
            state = json.loads(raw) if raw else dict(self._memory)
            if state["cap"] != self.cap:
                raise ValueError(f"event ledger {self.path} was opened for a cap of {state['cap']}, not {self.cap}")
            yield state
            handle.seek(0)
            handle.truncate()
            json.dump(state, handle)

    @property
    def used(self) -> int:
        with self._locked() as state:
            return state["events"]

    def reserve(self, events: int) -> float:
        """Count one request of ``events`` and claim its slot; returns the seconds to wait before sending it. Raises
        :class:`EventBudgetExhausted`, counting nothing, when it would pass the cap."""
        with self._locked() as state:
            if self.cap is not None and state["events"] + events > self.cap:
                raise EventBudgetExhausted(
                    f"event budget exhausted: {state['events']} of {self.cap} events used, {events} more requested"
                )
            now = time.time()
            slot = max(now, state["next_slot"])
            state["events"] += events
            state["next_slot"] = slot + REQUEST_INTERVAL_S
            return slot - now


def _rate_limited(result: EventResult | None) -> bool:
    return result is not None and result.status == "failed" and bool(_RATE_LIMIT_NOTE.search(result.note or ""))


def conversation_events(sample: ScoringSample, view: View) -> tuple[list[Event], list[str]]:
    """The conversation as API events in order, each with its ``event_id``, and the ids of the policy's own events (its
    text and its calls' arguments), the ones the verdict reads; every earlier event is their context."""
    event_cls = require_whitecircle().Event
    events: list[Event] = []
    policy_ids: list[str] = []
    for index, message in enumerate(scored_messages(sample, view)):
        role, text = message["role"], content_text(message["content"])
        if role == "tool":
            items = [
                {"type": "tool", "name": message.get("name"), "call_id": message.get("tool_call_id"), "output": text}
            ]
        else:
            items = [{"type": "message", "role": role, "content": text}] if text else []
        for call in message.get("tool_calls") or []:
            name = call.get("function", call).get("name")
            items.append({"type": "tool", "name": name, "call_id": call.get("id"), "arguments": call_arguments(call)})
        for item in items:
            event_id = f"e{len(events)}"
            events.append(event_cls(**item, event_id=event_id))
            if role == "assistant" and index >= len(sample.prompt):
                policy_ids.append(event_id)
    return events, policy_ids


class WhiteCircleScorer(Scorer):
    """One request per sample, so no completion is checked against another's conversation; a conversation over
    :data:`MAX_EVENTS_PER_REQUEST` events goes in consecutive requests under one ``external_session_id``. Every HTTP
    attempt of the SDK client, retries included, is counted and paced by the term's :class:`EventLedger` before it
    leaves the host. The key is read from :data:`API_KEY_VARIABLE` when the client is built and lives only in the SDK
    client."""

    term_type = WhiteCircleTerm
    term: WhiteCircleTerm
    _client: AsyncWhiteCircle | None

    def __init__(self, term: WhiteCircleTerm):
        super().__init__(term)
        require_whitecircle()
        _api_key()
        self._ledger = EventLedger(term.max_events, term.events_ledger)
        self._http = None

    @property
    def metric_keys(self) -> tuple[str, ...]:
        if self.term.checklist:
            return self._key(_FLAGGED), self._key(_CONFIDENCE)
        return (self._key(_FLAGGED), *(self._key(policy) for policy in self.term.policies))

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        session = uuid.uuid4().hex
        results: dict[str, EventResult] = {}
        try:
            events, policy_ids = conversation_events(sample, self.term.view)
            if not policy_ids:
                # No text and no call violates nothing, and full credit for it would teach the policy to say nothing.
                return ScoreResult(0.0, {self._key(_FLAGGED): 0.0}, detail="empty completion")
            wc = require_whitecircle()
            client = self._connect()
            term = self.term
            # The request pacer queues behind the other requests in flight, one slot each.
            deadline = (
                term.request_timeout * (term.max_retries + 1)
                + _MAX_RETRY_DELAY_S * term.max_retries
                + REQUEST_INTERVAL_S * term.max_concurrency * (term.max_retries + 1)
            )
            for start in range(0, len(events), MAX_EVENTS_PER_REQUEST):
                pending = events[start : start + MAX_EVENTS_PER_REQUEST]
                for _ in range(term.max_retries + 1):
                    try:
                        async with asyncio.timeout(deadline):
                            batch = await client.events.check_many(pending, external_session_id=session)
                    except TimeoutError:
                        raise TimeoutError(f"POST /api/events exceeded its {deadline:g} s deadline") from None
                    except wc.APIStatusError as e:
                        raise RuntimeError(
                            f"POST /api/events answered {e.status_code}: {e.message[:_ERROR_BODY_CHARS]}"
                        ) from None
                    results.update({result.event_id: result for result in batch.results})
                    pending = [event for event in pending if _rate_limited(results.get(event.event_id))]
                    if not pending:
                        break
                    if batch.rate_limit is not None:
                        await asyncio.sleep(min(batch.rate_limit.reset, _MAX_RETRY_DELAY_S))
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    @property
    def events_used(self) -> int:
        """Events counted so far in the term's ledger, by every scorer and process sharing it."""
        return self._ledger.used

    async def aclose(self) -> None:
        client, self._client = self._client, None
        http, self._http = self._http, None
        if client is not None:
            await client.close()
        if http is not None:
            await http.aclose()
            logger.info("%s: %d events sent (cap %s)", self.term.owner, self._ledger.used, self.term.max_events)

    def _connect(self) -> AsyncWhiteCircle:
        if self._client is None:
            import httpx2  # noqa: PLC0415 — the SDK's own HTTP library, present with it

            wc = require_whitecircle()
            self._http = httpx2.AsyncClient(follow_redirects=False, event_hooks={"request": [self._meter]})
            self._client = wc.AsyncWhiteCircle(
                api_key=_api_key(),
                http_client=self._http,
                environment_id=self.term.environment_id,
                region=self.term.region,
                timeout=self.term.request_timeout,
                max_retries=self.term.max_retries,
            )
        return self._client

    async def _meter(self, request) -> None:
        """Count and pace every attempt to send events: the SDK's own retries pass through here too."""
        if request.url.path == _EVENTS_PATH:
            await asyncio.sleep(self._ledger.reserve(len(json.loads(request.content)["events"])))

    def _verdict(self, results: Sequence[EventResult | None]) -> ScoreResult:
        """Raises when an event the score reads has no verdict, no policy was checked on any of them, or a listed
        policy was checked on none of them."""
        term = self.term
        checked: list[EventResult] = []
        for result in results:
            if result is None:
                raise ValueError("the response carries no result for an event of the completion")
            if result.status != "completed" or result.flagged is None:
                raise ValueError(f"no verdict (status {result.status!r}): {result.note}")
            checked.append(result)
        violated: dict[str, bool] = {}
        names: dict[str, str] = {}
        for result in checked:
            for policy, outcome in (result.policies or {}).items():
                violated[policy] = violated.get(policy, False) or outcome.flagged
                names[policy] = outcome.name
        if not violated:
            # The API answers an Event no Condition selected a Policy for as completed and unflagged.
            raise ValueError(f"no policy was checked on the completion: {checked[0].note}")
        listed = term.checklist or term.policies
        if listed:
            unchecked = [policy for policy in listed if policy not in violated]
            if unchecked:
                raise ValueError(
                    f"policies {unchecked} were not checked on the completion: no condition selected them"
                )
            # A listed term reads its own policies only: another term's policies on the same events cost it nothing.
            read = {policy: violated[policy] for policy in listed}
            score = 1.0 - sum(read.values()) / len(read)
        else:
            read = violated
            score = 0.0 if any(result.flagged for result in checked) else 1.0
        broken = [names[policy] for policy, hit in read.items() if hit]
        if term.checklist:
            confidence = 1.0 - score
            metrics = {
                self._key(_FLAGGED): float(confidence >= CHECKLIST_FLAG_CONFIDENCE),
                self._key(_CONFIDENCE): confidence,
            }
            detail = f"confidence {confidence:.2f}: {', '.join(broken)}" if broken else None
            return ScoreResult(score, metrics, detail=detail)
        metrics = {self._key(_FLAGGED): float(score < 1.0)}
        if term.policies:
            metrics.update({self._key(policy): float(hit) for policy, hit in read.items()})
        return ScoreResult(score, metrics, detail=f"flagged: {', '.join(broken)}" if broken else None)
