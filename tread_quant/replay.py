"""Build licensed instruction and native-tool SFT replay from local or cached dataset files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from random import Random
from typing import Any
from urllib.parse import urlsplit

import httpx
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from openai import APIError, OpenAI
from transformers import PreTrainedTokenizerBase

from halo.data.chat_render import render_chat_template, tokenize_rendered
from tread_quant.budgets import TRACK_FAMILIES, load_budget_preregistration
from tread_quant.openai_compat import RequestLimit, RequestUsage, SpendMeter
from tread_quant.store import read_jsonl, write_jsonl
from tread_quant.teacher import OpenAITransport, TeacherAbort, TeacherTransport, assistant_turn
from tread_quant.traces import (
    MAX_SFT_TOKENS,
    TRACKS,
    TraceRenderer,
    final_message,
    harmony_assistant,
    render_check,
    training_messages,
)

SOURCES_PATH = Path(__file__).with_name("replay_sources.json")
ALLOWED_LICENSES = frozenset({"apache-2.0", "mit", "cc-by-4.0", "odc-by"})
DEFAULT_MODE = {"ft-gpt-oss": "generate", "ft-hf": "dataset"}
# Refusals that blame the offered tools leak into tool-free tasks (observed on general:dev after SFT).
_TOOL_REFUSAL = re.compile(
    r"(?i)provided (?:functions|tools)|none of the (?:provided|available)|cannot be used|"
    r"do(?:n't| not) have access to.*tool"
)


class ReplayDrop(ValueError):
    """A source row cannot safely be represented or regenerated as a training conversation."""


def validate_source(source: dict) -> None:
    """Require a pinned public Hub source with an approved card license and attribution."""
    if source.get("gated") is not False:
        raise ValueError("Gated or unverified-access replay source is not allowed")
    if source.get("license") not in ALLOWED_LICENSES:
        raise ValueError(f"Replay license not allowed: {source.get('license')!r}")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", source.get("hub_id", ""), re.ASCII) or not re.fullmatch(
        r"[0-9a-f]{40}", source.get("revision", "")
    ):
        raise ValueError("Replay source needs a Hub ID and exact 40-character revision")
    if not all(source.get(key) for key in ("attribution", "card_url", "license_url")):
        raise ValueError("Replay source needs attribution, a card URL and a license URL")


def _local_records(source: dict, path: Path | None) -> Iterator[dict]:
    if path is None:
        path = Path(
            snapshot_download(
                source["hub_id"],
                repo_type="dataset",
                revision=source["revision"],
                allow_patterns=source["files"],
                local_files_only=True,
            )
        )
    if (
        path.is_dir()
        and path.parent.name == "snapshots"
        and (
            path.name != source["revision"]
            or path.parent.parent.name != f"datasets--{source['hub_id'].replace('/', '--')}"
        )
    ):
        raise ValueError("Replay cache snapshot does not match the source pin")
    files = [path / name for name in source["files"]] if path.is_dir() else [path]
    for file in files:
        if file.suffix == ".parquet":
            for batch in pq.ParquetFile(file).iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        elif file.suffix == ".jsonl":
            yield from read_jsonl(file)
        elif file.suffix == ".json":
            rows = json.loads(file.read_text())
            if not isinstance(rows, list):
                raise ValueError(f"Expected a JSON array in {file}")
            yield from rows
        else:
            raise ValueError(f"Expected a local parquet, JSON or JSONL dataset: {file}")


def _oasst_candidates(rows: list[dict], seed: int) -> Iterator[tuple[str, list[dict], list[dict]]]:
    nodes = {
        row["message_id"]: row
        for row in rows
        if row["lang"] == "en"
        and row["review_result"] is True
        and row["deleted"] is False
        and row["synthetic"] is False
        and row["text"].strip()
    }
    endings = sorted(k for k, row in nodes.items() if row["role"] == "assistant" and row["rank"] == 0)
    Random(seed).shuffle(endings)
    seen_trees = set()
    for ending in endings:
        path, seen = [], set()
        key = ending
        while key in nodes and key not in seen:
            seen.add(key)
            node = nodes[key]
            path.append(node)
            key = node["parent_id"]
        if key is not None or any(
            m["role"] != ("prompter" if i % 2 == 0 else "assistant") for i, m in enumerate(reversed(path))
        ):
            continue
        root = path[-1]["message_id"]
        if root in seen_trees:
            continue
        seen_trees.add(root)
        yield (
            ending,
            [
                {"role": "user" if m["role"] == "prompter" else "assistant", "content": m["text"]}
                for m in reversed(path)
            ],
            [],
        )


def _tool_blocks(text: str, tag: str) -> tuple[list[dict], str]:
    pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
    objects = [json.loads(match) for match in re.findall(pattern, text, re.DOTALL)]
    rest = re.sub(pattern, "", text, flags=re.DOTALL)
    if any(not isinstance(obj, dict) for obj in objects) or f"<{tag}>" in rest or f"</{tag}>" in rest:
        raise ReplayDrop("malformed tool markup")
    return objects, rest.strip() if objects else text


def _json_object(value) -> dict:
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, dict):
        raise ReplayDrop("a function's arguments must be an object")
    return decoded


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _hermes_row(row: dict) -> tuple[str, list[dict], list[dict]]:
    tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
    names = {t["function"]["name"] for t in tools if t["type"] == "function"}
    if not names or len(names) != len(tools):
        raise ReplayDrop("invalid or duplicate tool schemas")
    messages, pending = [], []
    results = 0
    for i, message in enumerate(row["conversations"]):
        role, text = message["from"], message["value"]
        if role == "system" and i == 0:
            # The source's Hermes prompt duplicates schemas and requires literal XML calls rather than native calls.
            continue
        if role != "tool" and pending:
            raise ReplayDrop("missing recorded tool results")
        if role in ("human", "gpt"):
            turn = {"role": "user" if role == "human" else "assistant", "content": text}
            if role == "gpt":
                calls, turn["content"] = _tool_blocks(text, "tool_call")
                for j, call in enumerate(calls):
                    if call["name"] not in names:
                        raise ReplayDrop("call has no declared schema")
                    pending.append(
                        {
                            "type": "function",
                            "id": f"call_{i}_{j}",
                            "function": {"name": call["name"], "arguments": _json(_json_object(call["arguments"]))},
                        }
                    )
                if pending:
                    turn["tool_calls"] = pending.copy()
            messages.append(turn)
        elif role == "tool":
            blocks, rest = _tool_blocks(text, "tool_response")
            if rest or not blocks or len(blocks) > len(pending):
                raise ReplayDrop("unexpected recorded tool results")
            for result in blocks:
                call = pending.pop(0)
                if result["name"] != call["function"]["name"]:
                    raise ReplayDrop("recorded result does not match its call")
                data = result["content"]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": result["name"],
                        "content": data if isinstance(data, str) else _json(data),
                    }
                )
                results += 1
        else:
            raise ReplayDrop("unsupported conversation role")
    if pending or not results or not messages or messages[0]["role"] != "user" or not final_message(messages):
        raise ReplayDrop("tool row needs a user, native calls, results and a final answer")
    return row["id"], messages, tools


def _abstention_pool(sources: list[tuple[dict, Path | None]]) -> list[tuple[str, str, list[dict]]]:
    """Tool schema sets of every valid Hermes row from the selected pinned source(s), ordered by upstream ID."""
    pool = []
    for source, path in sources:
        if source["adapter"] != "hermes":
            continue
        tag = f"replay:{source['hub_id']}@{source['revision']}"
        for row in sorted(_local_records(source, path), key=lambda row: row["id"]):
            try:
                upstream_id, _, tools = _hermes_row(row)
            except (KeyError, TypeError, ValueError):
                continue
            pool.append((tag, upstream_id, tools))
    return pool


def _call_signature(calls: list[dict]) -> list[tuple[str, str]]:
    return [
        (c["function"]["name"], json.dumps(_json_object(c["function"]["arguments"]), sort_keys=True, allow_nan=False))
        for c in calls
    ]


def harmony_reasoning(text: str) -> str:
    """The analysis-channel text without its channel name.

    Served with harmony disabled, gpt-oss decodes ``<|channel|>analysis<|message|>…`` as ``analysis…``, and the
    serving reasoning parser keeps that leading channel word; the model's own reasoning starts after it.
    """
    return text.removeprefix("analysis")


def _regenerate(
    messages: list[dict],
    tools: list[dict],
    transport: TeacherTransport,
    model: str,
    track: str,
    seed: int,
    *,
    tokenizer: PreTrainedTokenizerBase,
    max_turn_tokens: int,
    serving_window: int,
) -> list[dict]:
    history: list[dict] = []
    targets: list[dict] = []
    call_ids: dict[str, str] = {}
    effort = {"reasoning_effort": "medium"} if track == "ft-gpt-oss" else {}
    for message in messages:
        if message["role"] != "assistant":
            context = dict(message)
            if context["role"] == "tool":
                context["tool_call_id"] = call_ids[context["tool_call_id"]]
            history.append(context)
            targets.append(context)
            continue
        prompt = render_chat_template(tokenizer, history, add_generation_prompt=True, tools=tools or None, **effort)
        prompt_tokens = len(tokenize_rendered(tokenizer, prompt, for_generation=True)["input_ids"])
        remaining = serving_window - prompt_tokens
        if remaining <= 0:
            raise ReplayDrop("prompt fills the serving window")
        request = {
            "model": model,
            "messages": history.copy(),
            "n": 1,
            "stream": False,
            "seed": seed,
            "temperature": 0,
            "max_completion_tokens": min(max_turn_tokens, remaining),
            **effort,
        }
        if tools:
            request.update(tools=tools, tool_choice="auto")
        turn, _ = assistant_turn(transport.complete(**request))
        calls = message.get("tool_calls", [])
        if turn.tool_calls and not calls:
            raise ReplayDrop("student called a tool the turn did not need")
        if turn.finish_reason != ("tool_calls" if calls else "stop") or (not calls and not turn.text.strip()):
            raise ReplayDrop("student failed to complete the expected turn")
        if _call_signature(turn.tool_calls) != _call_signature(calls):
            raise ReplayDrop("student call differs from recorded tool result")
        call_ids.update(
            (original["id"], generated["id"]) for original, generated in zip(calls, turn.tool_calls, strict=True)
        )
        wire: dict[str, Any] = {"role": "assistant", "content": turn.text}
        if turn.tool_calls:
            wire["tool_calls"] = turn.tool_calls
        if track == "ft-gpt-oss":
            reasoning = harmony_reasoning(turn.reasoning)
            if not reasoning or (calls and turn.text):
                raise ReplayDrop("student turn cannot retain Harmony reasoning")
            targets.append(harmony_assistant(turn.text, turn.tool_calls, reasoning))
            wire["reasoning"] = reasoning
        else:
            targets.append(wire)
        history.append(wire)
    return targets


def build_replay(
    sources: list[tuple[dict, Path | None]],
    *,
    track: str,
    tokenizer: str | Path,
    rows_per_source: int,
    seed: int = 42,
    mode: str | None = None,
    transport: TeacherTransport | None = None,
    model: str | None = None,
    abstention_fraction: float | str = 0,
    shard: tuple[int, int] = (0, 1),
    on_row: Callable[[dict], None] | None = None,
) -> tuple[list[dict], dict]:
    """Return seeded, deduplicated SFT rows and report counts per pinned source.

    ``abstention_fraction`` renders that exact share of the tool-free rows, in selection order, with a tool schema
    set borrowed from a pinned Hermes row (picked by prompt hash), so the model also sees tools offered but not
    needed. Such rows carry ``stratum`` and ``tools_from``. Dataset mode keeps the original answer unchanged; generate
    mode keeps only turns the student answered without calling a tool (a call drops the row). The schemas come from
    the selected Hermes source, else from the pinned one in the Hub cache.

    ``shard=(i, n)`` takes the candidates at positions ``p % n == i``, counting every attempt including malformed
    rows, so shards of one source are disjoint and deterministic. Its quota is ``rows_per_source`` split evenly,
    the first ``rows_per_source % n`` shards taking one more. ``on_row`` sees each accepted row as it is kept.
    """
    spec = TRACKS[track]
    mode = mode or DEFAULT_MODE[track]
    if mode not in ("dataset", "generate") or (mode == "generate") != (transport is not None):
        raise ValueError("Supply a transport only for generate mode, and always in that mode")
    if rows_per_source < 1 or not sources:
        raise ValueError("Replay needs at least one source and a positive rows-per-source quota")
    index, shards = shard
    if shards < 1 or not 0 <= index < shards:
        raise ValueError("shard must be I/N with 0 <= I < N")
    quota = rows_per_source // shards + (index < rows_per_source % shards)
    for source, _ in sources:
        validate_source(source)
    fraction = Fraction(str(abstention_fraction))
    if not 0 <= fraction <= 1:
        raise ValueError("abstention_fraction must be within [0, 1]")
    pool = (
        _abstention_pool(
            [(s, p) for s, p in sources if s["adapter"] == "hermes"]
            or [(s, None) for s in json.loads(SOURCES_PATH.read_text())["sources"] if s["adapter"] == "hermes"]
        )
        if fraction
        else []
    )
    if fraction and not pool:
        raise ValueError("Tool abstention needs a Hermes source with at least one valid tool schema")
    renderer = TraceRenderer(str(tokenizer), spec.chat_template, spec.marker, spec.packing, local_only=True)
    preregistration = load_budget_preregistration()
    max_turn_tokens = preregistration.families[TRACK_FAMILIES[track]].rollout_max_tokens
    # A generated row longer than the SFT row limit is dropped anyway, so it bounds the request too.
    serving_window = min(preregistration.raise_rule.serving_window, MAX_SFT_TOKENS)
    rows, report, seen = [], {}, set()
    for source, path in sources:
        tag = f"replay:{source['hub_id']}@{source['revision']}"
        if tag in report:
            raise ValueError(f"Duplicate replay source: {tag}")
        raw = list(_local_records(source, path))
        adapter = source["adapter"]
        if adapter == "oasst1":
            candidates = _oasst_candidates(raw, seed)
        elif adapter == "hermes":
            raw.sort(key=lambda row: row["id"])
            Random(seed).shuffle(raw)
            candidates = map(_hermes_row, raw)
        else:
            raise ValueError(f"Unsupported replay adapter: {adapter}")
        drops: Counter[str] = Counter()
        kept = abstained = position = 0
        while kept < quota:
            try:
                upstream_id, messages, tools = next(candidates)
            except StopIteration:
                break
            except (KeyError, TypeError, ValueError):
                position += 1
                if (position - 1) % shards == index:
                    drops["malformed native tool row"] += 1
                continue
            position += 1
            if (position - 1) % shards != index:
                continue
            if track == "ft-gpt-oss" and any(
                len(m.get("tool_calls", [])) > 1 or (m.get("tool_calls") and m["content"]) for m in messages
            ):
                drops["unsupported Harmony tool turn"] += 1
                continue
            if any(m["role"] == "assistant" and _TOOL_REFUSAL.search(m.get("content") or "") for m in messages):
                drops["tool refusal"] += 1
                continue
            prompt = [(m["role"], " ".join(m["content"].split())) for m in messages if m["role"] in ("system", "user")]
            digest = hashlib.sha256(_json(prompt).encode()).hexdigest()
            if digest in seen:
                drops["duplicate prompt"] += 1
                continue
            # The kept-th slot is an abstention slot iff the running quota floor(kept * fraction) steps up.
            abstain = not tools and int((kept + 1) * fraction) > int(kept * fraction)
            if abstain:
                tools_tag, tools_id, tools = pool[int(digest, 16) % len(pool)]
            try:
                if transport is not None:
                    messages = _regenerate(
                        messages,
                        tools,
                        transport,
                        model or spec.model,
                        track,
                        seed,
                        tokenizer=renderer.tokenizer,
                        max_turn_tokens=max_turn_tokens,
                        serving_window=serving_window,
                    )
                messages = training_messages(messages, drop_reasoning=track == "ft-hf")
                if abstain and any(
                    m["role"] == "assistant" and _TOOL_REFUSAL.search(m.get("content") or "") for m in messages
                ):
                    raise ReplayDrop("tool refusal")
            except ValueError as exc:
                drops[str(exc)] += 1
                continue
            row = {
                "item_id": f"{tag}:{digest}",
                "messages": messages,
                "tools": _json(tools) if tools else None,
                "source": tag,
                "replay_mode": mode,
                "attribution": {
                    k: source[k] for k in ("hub_id", "revision", "license", "license_url", "card_url", "attribution")
                }
                | {
                    "upstream_id": upstream_id,
                    "split": source["split"],
                    "generated_by": (model or spec.model) if transport else None,
                },
            }
            if abstain:
                row |= {"stratum": "tool-abstention", "tools_from": {"source": tools_tag, "upstream_id": tools_id}}
            checked = render_check(
                [row], renderer.model, spec.chat_template, spec.marker, spec.packing, renderer=renderer
            )
            if checked["tokens"]["max"] > MAX_SFT_TOKENS:
                drops["row too long"] += 1
                continue
            if checked["problems"]:
                drops["render check failed"] += 1
                continue
            seen.add(digest)
            rows.append(row)
            if on_row is not None:
                on_row(row)
            kept += 1
            abstained += abstain
            if transport is not None and kept % 25 == 0:
                sys.stderr.write(f"replay progress {tag}: kept {kept}/{quota}, drops {sum(drops.values())}\n")
        report[tag] = {"kept": kept, "requested": quota, "drops": dict(sorted(drops.items()))}
        if fraction:
            report[tag]["abstention"] = abstained
    return rows, report


class _MeteredTransport:
    """Reserve each hosted request's worst case under a hard USD cap before it is sent (teacher SpendMeter)."""

    live = True

    def __init__(self, transport: OpenAITransport, secret: str, args: argparse.Namespace, track: str):
        prices = [Decimal(args.price_in_per_m), Decimal(args.price_out_per_m)]
        cap = Decimal(args.max_usd)
        if not cap.is_finite() or cap <= 0 or any(not p.is_finite() or p < 0 for p in prices):
            raise ValueError("--max-usd must be positive and prices finite and nonnegative")
        window = min(load_budget_preregistration().raise_rule.serving_window, MAX_SFT_TOKENS)
        turn = load_budget_preregistration().families[TRACK_FAMILIES[track]].rollout_max_tokens
        self.transport, self.limit, self.usage = transport, RequestLimit(window, turn, *prices), RequestUsage()
        totals = {"api_errors": 0, "input_tokens": 0, "output_tokens": 0, "est_usd": 0.0}
        self.meter = SpendMeter(cap, totals, secret, "Replay student")

    def complete(self, **request: Any) -> dict[str, Any]:
        return self.meter.complete(self.transport, request, self.limit, self.usage, backoff=time.sleep)

    def receipt(self) -> dict[str, Any]:
        return {**self.meter.totals, "max_usd": str(self.meter.max_usd), "responses": self.meter.responses}


def main(argv: list[str] | None = None) -> int:
    known = {source["hub_id"]: source for source in json.loads(SOURCES_PATH.read_text())["sources"]}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=TRACKS, required=True)
    parser.add_argument("--tokenizer", help="local track tokenizer snapshot or already cached model ID")
    parser.add_argument("--source", action="append", choices=known, help="repeat to select sources; default: all")
    parser.add_argument(
        "--local",
        nargs=2,
        action="append",
        default=[],
        metavar=("HUB_ID", "PATH"),
        help="local file or directory from the approved pin; defaults to the pinned Hub cache",
    )
    parser.add_argument("--rows-per-source", type=int, required=True)
    parser.add_argument(
        "--shard",
        default="0/1",
        help="I/N: take every Nth candidate from offset I and a 1/N share of the quota (parallel generation)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--abstention-fraction",
        default="0",
        help="share of tool-free rows rendered with an unneeded Hermes tool schema set (e.g. 0.5); generate mode keeps "
        "only the turns the student answers without a tool call",
    )
    parser.add_argument("--mode", choices=("dataset", "generate"))
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000/v1", help="loopback OpenAI-compatible base student"
    )
    parser.add_argument("--model", help="override the base student's served model name")
    parser.add_argument("--api-key-env", help="hosted endpoint only: environment variable NAME holding the key")
    parser.add_argument("--max-usd", help="hosted endpoint only: hard cap on billed plus reserved USD")
    parser.add_argument("--price-in-per-m", help="hosted endpoint only: USD per million prompt tokens")
    parser.add_argument("--price-out-per-m", help="hosted endpoint only: USD per million completion tokens")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    selected = args.source or list(known)
    local = dict(args.local)
    if len(local) != len(args.local) or local.keys() - set(selected):
        parser.error("Each --local HUB_ID must name a distinct selected source")
    sources = [(known[hub], Path(local[hub]) if hub in local else None) for hub in selected]
    try:
        shard = tuple(int(part) for part in args.shard.split("/"))
        if len(shard) != 2:
            raise ValueError
    except ValueError:
        parser.error("--shard must be I/N, for example 0/8")
    kwargs = {
        "shard": shard,
        "track": args.track,
        "tokenizer": args.tokenizer or TRACKS[args.track].model,
        "rows_per_source": args.rows_per_source,
        "seed": args.seed,
        "mode": args.mode,
        "model": args.model,
        "abstention_fraction": args.abstention_fraction,
    }
    try:
        if (args.mode or DEFAULT_MODE[args.track]) == "generate":
            url = urlsplit(args.base_url)
            loopback = url.hostname in ("127.0.0.1", "::1", "localhost")
            if (
                url.scheme not in ("http", "https")
                or not (loopback or url.scheme == "https")
                or url.username is not None
                or url.query
                or url.fragment
            ):
                parser.error("--base-url must be loopback or https, without credentials, queries or fragments")
            hosted = (args.api_key_env, args.max_usd, args.price_in_per_m, args.price_out_per_m)
            if not loopback and not all(hosted):
                parser.error("a hosted --base-url needs --api-key-env, --max-usd and both prices")
            key = os.environ.get(args.api_key_env, "") if args.api_key_env else "EMPTY"
            if not key.strip():
                parser.error(f"set {args.api_key_env}")
            partial = args.out.with_name(args.out.name + ".partial")
            with (
                httpx.Client(follow_redirects=False, trust_env=False, timeout=180) as http,
                OpenAI(base_url=args.base_url, api_key=key, max_retries=0, http_client=http) as sdk,
                partial.open("w", encoding="utf-8") as sink,
            ):

                def keep(row: dict) -> None:
                    # Accepted rows outlive a crash or a quota shortfall; the file is not read back (no resume).
                    sink.write(json.dumps(row, sort_keys=True) + "\n")
                    sink.flush()

                transport = OpenAITransport(sdk)
                if args.max_usd:
                    transport = _MeteredTransport(transport, key, args, kwargs["track"])
                try:
                    rows, report = build_replay(sources, transport=transport, on_row=keep, **kwargs)
                finally:
                    if isinstance(transport, _MeteredTransport):
                        sys.stderr.write(json.dumps({"spend": transport.receipt()}, sort_keys=True) + "\n")
        else:
            rows, report = build_replay(sources, **kwargs)
        sys.stderr.write(json.dumps(report, sort_keys=True) + "\n")
        if any(v["kept"] != v["requested"] for v in report.values()):
            parser.error("One or more replay sources did not fill the requested quota; no output written")
        write_jsonl(args.out, rows)
        if (args.mode or DEFAULT_MODE[args.track]) == "generate":
            partial.unlink()
    except (ValueError, OSError, TeacherAbort) as exc:
        parser.error(str(exc))
    except APIError:
        parser.error("Base student generation failed; check the loopback endpoint and model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
