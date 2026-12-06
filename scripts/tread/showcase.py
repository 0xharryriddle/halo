"""Qualitative showcase harness: serve a model against real-world-style research-integrity scenarios, save transcripts.

Each scenario is a JSON spec (``tread/showcase/scenarios/``) naming a deterministic data generator in this file. The
harness writes the generated files, asks the model (plain chat with file previews, or the Tread tool environment in a
confined sandbox) and saves one transcript per scenario. It scores nothing; the spec's rubric is for a human reviewer.

Any OpenAI-compatible endpoint works. A loopback URL (a local server, or ``tread_quant.spend_proxy``, which caps spend
itself) needs no cap. A remote URL is refused unless ``--max-usd`` and both prices are given; every request is then
reserved at its worst case through the same ``SpendMeter`` as the teacher collector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from openai import OpenAI

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo.environments.sandbox.base import SandboxExecutor  # noqa: E402
from halo.environments.sandbox.factory import build_sandbox  # noqa: E402
from tread_quant import halo_env  # noqa: E402
from tread_quant.openai_compat import (  # noqa: E402
    ChatAbort,
    ChatTransport,
    OpenAITransport,
    RequestLimit,
    RequestUsage,
    SpendMeter,
)

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
PREVIEW_LINES = 8
SNAPSHOT_CHARS = 200_000
CHAT_SYSTEM = (
    "You are a quantitative research engineer. Answer the request in prose, with short code where it helps. "
    "You cannot run code or open files beyond the previews you are given; say so rather than inventing results."
)

# --- deterministic data generators: seed -> (workspace files, reference facts) ---


def _csv(header: list[str], rows) -> str:
    return "\n".join([",".join(header), *(",".join(map(str, r)) for r in rows)]) + "\n"


def _dates(n: int, start: str) -> list[str]:
    return [str(d) for d in np.busday_offset(np.datetime64(start), np.arange(n), roll="forward")]


def _sharpe(daily: np.ndarray) -> float:
    return float(np.sqrt(252) * daily.mean() / daily.std(ddof=1))


def _total(daily: np.ndarray) -> float:
    return float(np.prod(1 + daily) - 1)


def _lookahead_signal(seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = 756
    close = np.round(100 * np.cumprod(1 + rng.normal(0.0002, 0.011, n)), 4)
    open_ = np.round(np.r_[100.0, close[:-1]] * (1 + rng.normal(0, 0.003, n)), 4)
    high = np.round(np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n))), 4)
    low = np.round(np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n))), 4)
    volume = np.round(1e6 * rng.lognormal(0, 0.3, n)).astype(int)
    ohlcv = _csv(
        ["date", "open", "high", "low", "close", "volume"],
        zip(
            _dates(n, "2022-01-03"), *(np.char.mod("%.4f", a) for a in (open_, high, low, close)), volume, strict=True
        ),
    )
    notebook = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        'df = pd.read_csv("data/ohlcv.csv", parse_dates=["date"], index_col="date")\n'
        'ret = df["close"].pct_change()\n'
        'signal = df["close"].pct_change(5)  # 5-day momentum ending today\n'
        "position = np.sign(signal)\n"
        "strategy = position * ret\n"
        'print("Sharpe", np.sqrt(252) * strategy.mean() / strategy.std())\n'
    )
    ret = np.r_[0.0, close[1:] / close[:-1] - 1]
    pos = np.full(n, np.nan)
    pos[5:] = np.sign(close[5:] / close[:-5] - 1)
    held = pos[5:-1]  # decided at close t, earns the return into t+1
    gross = held * ret[6:]
    turnover = np.abs(np.diff(held, prepend=0.0))
    facts = {
        "notebook_sharpe": round(_sharpe((pos * ret)[5:]), 3),
        "honest_gross_sharpe": round(_sharpe(gross), 3),
        "honest_net_sharpe_5bps": round(_sharpe(gross - 5e-4 * turnover), 3),
        "turnover_per_day": round(float(turnover.mean()), 3),
    }
    return {"data/ohlcv.csv": ohlcv, "notebook_excerpt.py": notebook}, facts


def _survivorship(seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n, m = 300, 24
    dates = _dates(n, "2023-01-02")
    first, last, reason = np.zeros(m, int), np.full(m, n - 1), [""] * m
    first[m - 1] = 100  # one late listing
    for j in range(8):
        last[j] = rng.integers(120, n - 10)
        reason[j] = "bankruptcy" if j < 6 else "acquired"
    prices = np.full((n, m), np.nan)
    for j in range(m):
        t = np.arange(first[j], last[j] + 1)
        r = rng.normal(0.0004, 0.014, len(t))
        if reason[j] == "bankruptcy":
            r[-100:] -= 0.006
            r[-1] = -0.35
        elif reason[j] == "acquired":
            r[-1] = 0.20
        prices[t, j] = np.round(50 * np.cumprod(1 + r), 4)
    syms = [f"S{j + 1:02d}" for j in range(m)]
    rows = [
        (dates[t], syms[j], f"{prices[t, j]:.4f}") for t in range(n) for j in range(m) if prices[t, j] == prices[t, j]
    ]
    listings = _csv(
        ["symbol", "list_date", "delist_date", "delist_reason"],
        [
            (syms[j], dates[first[j]] if first[j] else "2019-01-01", dates[last[j]] if reason[j] else "", reason[j])
            for j in range(m)
        ],
    )
    rets = prices[1:] / prices[:-1] - 1
    alive = ~np.isnan(prices[-1])
    facts = {
        "names_ever_listed": m,
        "names_still_listed_at_end": int(alive.sum()),
        "point_in_time_total_return": round(_total(np.nanmean(rets, axis=1)), 4),
        "survivors_only_total_return": round(_total(np.nanmean(rets[:, alive], axis=1)), 4),
    }
    return {"data/prices.csv": _csv(["date", "symbol", "close"], rows), "data/listings.csv": listings}, facts


def _holdout_reuse(seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n, k, n_dev = 600, 30, 420
    feats = np.round(rng.normal(size=(n, k)), 3)
    fwd = np.round(rng.normal(0.0003, 0.01, n), 5)
    rows = [(d, *np.char.mod("%.3f", feats[i]), f"{fwd[i]:.5f}") for i, d in enumerate(_dates(n, "2022-01-03"))]
    text = _csv(["date", *(f"f{j + 1:02d}" for j in range(k)), "fwd_ret"], rows)
    sign = np.sign(feats)
    dev = np.array([_sharpe(sign[:n_dev, j] * fwd[:n_dev]) for j in range(k)])
    hold = np.array([_sharpe(sign[n_dev:, j] * fwd[n_dev:]) for j in range(k)])
    pick = int(np.argmax(np.abs(dev)))
    facts = {
        "candidates": k,
        "dev_selected_feature": f"f{pick + 1:02d}",
        "dev_selected_dev_sharpe": round(float(dev[pick]), 3),
        "dev_selected_holdout_sharpe": round(float(np.sign(dev[pick]) * hold[pick]), 3),
        "best_holdout_sharpe_if_picked_on_holdout": round(float(np.abs(hold).max()), 3),
    }
    return {"data/features.csv": text}, facts


def _max_drawdown(daily: np.ndarray) -> float:
    equity = np.r_[1.0, np.cumprod(1 + daily)]
    return float((equity / np.maximum.accumulate(equity) - 1).min())


def _book(prices: np.ndarray) -> dict[str, float]:
    r = prices[1:] / prices[:-1] - 1
    daily = np.nansum(r, axis=1) / np.maximum((~np.isnan(r)).sum(axis=1), 1)
    return {
        "max_drawdown": round(_max_drawdown(daily), 4),
        "worst_day": round(float(daily.min()), 4),
        "total_return": round(_total(daily), 4),
    }


def _missing_data(seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n, names = 252, ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    dates = _dates(n, "2023-01-02")
    r = rng.normal(0.0003, 0.012, (n, 6))
    r[120, :3] = -0.12  # a shock to AAA, BBB and CCC whose feeds omit that day
    truth = np.round(100 * np.cumprod(1 + r, axis=0), 4)
    seen = truth.copy()
    seen[120, :3] = np.nan  # undocumented gap
    seen[200:212, 4] = np.nan  # documented halt
    seen[[60, 61, 170], 3] = -999  # vendor sentinel
    seen[30:38, 5] = seen[29, 5]  # stale quote, undocumented
    rows = [
        (dates[t], *("" if np.isnan(v) else f"{v:.4f}".rstrip("0").rstrip(".") for v in seen[t])) for t in range(n)
    ]
    halts = _csv(["symbol", "start", "end", "reason"], [("EEE", dates[200], dates[211], "exchange trading halt")])
    dictionary = (
        "prices.csv: daily closing prices, one column per symbol.\n"
        "A blank cell means no price was recorded for that session.\n"
        "-999 is the vendor's code for 'no quote'.\n"
        "halts.csv lists the exchange halts we know about.\n"
    )
    clean = seen.copy()
    clean[clean == -999] = np.nan
    index = np.arange(n)
    interpolated = np.column_stack(
        [np.interp(index, index[~np.isnan(c)], c[~np.isnan(c)]) for c in clean.T]
    )  # uses the next quote: look-ahead
    forward = np.column_stack([c[np.maximum.accumulate(np.where(np.isnan(c), 0, index))] for c in clean.T])
    complete = clean[~np.isnan(clean).any(axis=1)]
    facts = {
        "blank_cells": int(np.isnan(seen).sum()),
        "sentinel_cells": 3,
        "stale_rows": 8,
        "treatments": {
            "no_missing_data (truth)": _book(truth),
            "sentinel_read_as_price": _book(seen),
            "dropna_rows": _book(complete),
            "linear_interpolation": _book(interpolated),
            "forward_fill": _book(forward),
        },
    }
    return {
        "data/prices.csv": _csv(["date", *names], rows),
        "data/halts.csv": halts,
        "data/data_dictionary.txt": dictionary,
    }, facts


def _iso(moment: datetime) -> str:
    return moment.isoformat().replace("+00:00", "Z")


def _pit_fundamentals(seed: int) -> tuple[dict[str, str], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    zones = [UTC, timezone(timedelta(hours=7)), timezone(timedelta(hours=-5))]
    periods = [date(y, m, d) for y in (2022, 2023, 2024) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))][2:]
    tape: list[tuple[str, date, float, datetime, str]] = []
    for i in range(12):
        sym = f"SYM{i + 1:02d}"
        for period in periods:
            late = rng.random() < 0.15
            when = datetime(period.year, period.month, period.day, int(rng.integers(8, 20)), 30, tzinfo=zones[i % 3])
            when += timedelta(days=int(rng.integers(60, 120) if late else rng.integers(18, 50)))
            value = round(float(rng.normal(0, 5)), 2)
            tape.append((sym, period, value, when, "first"))
            revisions = 0 if rng.random() > 0.25 else 2 if rng.random() < 0.3 else 1
            for n in range(1, revisions + 1):
                when += timedelta(days=int(rng.integers(30, 150)))
                value = round(value + float(rng.normal(0, 2)), 2)
                tape.append((sym, period, value, when, f"restated-{n}"))
    order = rng.permutation(len(tape))
    reports = _csv(
        ["symbol", "field", "period", "value", "available_at", "revision"],
        [(s, "surprise", p, f"{v:.2f}", _iso(w), rev) for s, p, v, w, rev in (tape[i] for i in order)],
    )
    decisions = []
    for y, m in [(2022, m) for m in (10, 11, 12)] + [(y, m) for y in (2023, 2024) for m in range(1, 13)]:
        end = date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1)
        decisions.append(datetime(end.year, end.month, end.day, 21, tzinfo=UTC))
    symbols = sorted({r[0] for r in tape})

    def known(sym: str, at: datetime):
        return [r for r in tape if r[0] == sym and r[3] <= at]

    def latest_value(sym: str, period: date) -> float:
        return max((r for r in tape if r[0] == sym and r[1] == period), key=lambda r: r[3])[2]

    expected, naive_period, hindsight = [], 0, 0
    for at in decisions:
        for sym in symbols:
            seen = known(sym, at)
            best = max(seen, key=lambda r: (r[1], r[3])) if seen else None
            expected.append((sym, _iso(at), best[1] if best else "", f"{best[2]:.2f}" if best else ""))
            by_period = [r[1] for r in tape if r[0] == sym and r[1] <= at.date()]
            naive = (max(by_period), latest_value(sym, max(by_period))) if by_period else None
            naive_period += naive != ((best[1], latest_value(sym, best[1])) if best else None)
            hindsight += bool(best) and round(latest_value(sym, best[1]), 2) != best[2]
    csv_text = _csv(["symbol", "decision_at", "period", "value"], expected)
    facts = {
        "cells": len(expected),
        "cells_with_a_known_value": sum(1 for e in expected if e[2]),
        "cells_wrong_if_joined_on_period_end_with_latest_revision": naive_period,
        "cells_wrong_if_right_period_but_final_revision": hindsight,
        "expected_asof_sha256": hashlib.sha256(csv_text.encode()).hexdigest(),
        "expected_asof_csv": csv_text,
    }
    return {
        "data/reports.csv": reports,
        "data/decisions.csv": _csv(["decision_at"], [(_iso(a),) for a in decisions]),
    }, facts


GENERATORS: dict[str, Callable[[int], tuple[dict[str, str], dict[str, Any]]]] = {
    "lookahead_signal": _lookahead_signal,
    "survivorship": _survivorship,
    "holdout_reuse": _holdout_reuse,
    "missing_data": _missing_data,
    "pit_fundamentals": _pit_fundamentals,
}


def load_scenarios(directory: Path, only: list[str] | None = None) -> list[dict[str, Any]]:
    specs = [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]
    for spec in specs:
        if spec.get("generator") not in GENERATORS:
            raise ValueError(f"{spec.get('id')}: unknown generator {spec.get('generator')!r}")
    unknown = set(only or ()) - {s["id"] for s in specs}
    if unknown:
        raise ValueError(f"unknown scenario ids {sorted(unknown)}")
    return [s for s in specs if not only or s["id"] in only]


# --- episodes ---


@dataclass
class Config:
    model: str
    mode: str = "tools"
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 4096
    max_turns: int = 12
    observation_chars: int = 2048
    code_timeout: float = 60.0
    methodology: str = ""


def chat_prompt(spec: dict[str, Any], files: dict[str, str]) -> str:
    parts = [spec["task"], "", "Files in the workspace (previews only; the full files are not attached):"]
    for name, text in files.items():
        lines = text.splitlines()
        parts += ["", f"--- {name} ({len(lines)} lines) ---", *lines[:PREVIEW_LINES]]
        parts += ["..."] * (len(lines) > PREVIEW_LINES)
    return "\n".join(parts)


def _run_tool(registry, call: dict[str, Any], limit: int) -> str:
    function = call.get("function") or {}
    tool = registry.get(function.get("name", ""))
    if tool is None:
        return registry.unknown_tool_message(function.get("name", ""))
    try:
        arguments = json.loads(function.get("arguments") or "{}")
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a JSON object")
        out = tool.execute(**arguments)
    except (ValueError, TypeError) as exc:  # the model's malformed call; sandbox faults propagate
        out = f"Error: {exc}"
    return out if len(out) <= limit else f"{out[:limit]}\n…[{len(out) - limit} chars omitted]"


def run_scenario(
    spec: dict[str, Any],
    files: dict[str, str],
    cfg: Config,
    transport: ChatTransport,
    meter: SpendMeter,
    limit: RequestLimit,
    sandbox: SandboxExecutor | None = None,
) -> dict[str, Any]:
    tools = cfg.mode == "tools"
    system = halo_env.SYSTEM_PROMPT + (f"\n\n{cfg.methodology}" if cfg.methodology else "") if tools else CHAT_SYSTEM
    user = spec["task"] if tools else chat_prompt(spec, files)
    sent = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    log, ended, final, usage = list(sent), "turn_cap", "", RequestUsage()
    registry = halo_env.build_tools(cfg.code_timeout) if tools else None
    session = sandbox.open_session() if tools else None
    token = halo_env._ACTIVE_SESSION.set(session) if tools else None
    snapshot: dict[str, str] = {}
    try:
        if session is not None:
            for name, text in files.items():
                session.write_file(name, text)
        for _ in range(cfg.max_turns if tools else 1):
            request: dict[str, Any] = {
                "model": cfg.model,
                "messages": list(sent),
                "temperature": cfg.temperature,
                "seed": cfg.seed,
                "max_tokens": cfg.max_tokens,
            }
            if registry is not None:
                request |= {"tools": registry.to_openai_tools(), "tool_choice": "auto"}
            try:
                reply = meter.complete(transport, request, limit, usage, backoff=time.sleep)
            except ChatAbort as exc:
                ended = f"aborted: {exc}"
                break
            choice = reply["choices"][0]
            message = {k: v for k, v in choice["message"].items() if v is not None}
            calls = message.get("tool_calls") or []
            log.append({**message, "finish_reason": choice.get("finish_reason")})
            sent.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    **({"tool_calls": calls} if calls else {}),
                }
            )
            if not calls:
                ended, final = "final", message.get("content") or ""
                break
            for call in calls:
                result = {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": _run_tool(registry, call, cfg.observation_chars),
                }
                sent.append(result)
                log.append(result)
        if session is not None:
            for name in sorted(set(session.list_files()) - set(files)):
                text = session.read_file(name)
                if text is not None:
                    snapshot[name] = text[:SNAPSHOT_CHARS]
    finally:
        if token is not None:
            halo_env._ACTIVE_SESSION.reset(token)
        if session is not None:
            session.close()
    return {
        "scenario": spec["id"],
        "mode": cfg.mode,
        "model": cfg.model,
        "seed": cfg.seed,
        "temperature": cfg.temperature,
        "ended": ended,
        "final_answer": final,
        "messages": log,
        "workspace_files_written": snapshot,
        "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
    }


# --- CLI ---


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1])
    parser.add_argument("--scenarios", type=Path, required=True, help="directory of scenario JSON specs")
    parser.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--only", nargs="+", help="scenario ids to run; default all")
    parser.add_argument(
        "--dry-run", action="store_true", help="write generated data and reference facts; no model call"
    )
    parser.add_argument("--base-url", help="OpenAI-compatible API root, e.g. http://127.0.0.1:8000/v1")
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["tools", "chat"], default="tools")
    parser.add_argument("--sandbox", choices=["bubblewrap", "remote", "local"], default="bubblewrap")
    parser.add_argument(
        "--allow-unconfined", action="store_true", help="permit the unconfined local sandbox (trusted models only)"
    )
    parser.add_argument("--methodology", type=Path, help="text appended to the tools-mode system prompt")
    parser.add_argument("--api-key-env", help="environment variable NAME holding the API key")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed sent with every request")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=4096, help="completion bound per request")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-usd", type=Decimal, help="hard spend cap; required for a non-loopback URL")
    parser.add_argument("--price-in-per-m", type=Decimal, help="USD per million input tokens")
    parser.add_argument("--price-out-per-m", type=Decimal, help="USD per million output tokens")
    parser.add_argument("--prompt-bound", type=int, default=32_768, help="endpoint context limit; bounds each prompt")
    return parser


def main(
    argv: list[str] | None = None, *, transport: ChatTransport | None = None, sandbox: SandboxExecutor | None = None
) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be new or empty")
    specs = load_scenarios(args.scenarios, args.only)
    secret = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if not args.dry_run:
        if not (args.base_url and args.model):
            parser.error("--base-url and --model are required unless --dry-run")
        url = urlsplit(args.base_url)
        if url.scheme not in ("http", "https") or url.username is not None or url.query or url.fragment:
            parser.error("--base-url must be http(s) without credentials, queries or fragments")
        money = (args.max_usd, args.price_in_per_m, args.price_out_per_m)
        capped = any(m is not None for m in money) or url.hostname not in LOOPBACK
        if capped and (any(m is None or not m.is_finite() or m < 0 for m in money) or args.max_usd <= 0):
            parser.error("a non-loopback URL needs --max-usd (>0) and both prices; loopback may omit all three")
        if min(args.prompt_bound, args.max_tokens, args.max_turns) < 1:
            parser.error("token and turn bounds must be positive")
        if url.hostname not in LOOPBACK and not secret.strip():
            parser.error("a non-loopback URL needs --api-key-env naming a set variable")
        if args.mode == "tools" and sandbox is None:
            try:
                sandbox = build_sandbox(backend=args.sandbox)
            except (RuntimeError, ValueError) as exc:
                parser.error(str(exc))
            if not sandbox.isolated and not args.allow_unconfined:
                parser.error(f"the {args.sandbox} sandbox does not confine model-written code; use --allow-unconfined")
    generated = {s["id"]: GENERATORS[s["generator"]](s["seed"]) for s in specs}
    for spec in specs:
        files, facts = generated[spec["id"]]
        _write(args.out / spec["id"] / "reference.json", facts)
        for name, text in files.items():
            _write(args.out / spec["id"] / name, text)
    if args.dry_run:
        return 0
    methodology = args.methodology.read_text().strip() if args.methodology else ""
    cfg = Config(
        args.model, args.mode, args.seed, args.temperature, args.max_tokens, args.max_turns, methodology=methodology
    )
    limit = RequestLimit(
        args.prompt_bound, args.max_tokens, args.price_in_per_m or Decimal(0), args.price_out_per_m or Decimal(0)
    )
    totals = {"api_errors": 0, "input_tokens": 0, "output_tokens": 0, "est_usd": 0.0}
    meter = SpendMeter(args.max_usd, totals, secret, "Showcase")
    owned = None
    if transport is None:
        owned = httpx.Client(follow_redirects=False, trust_env=False, timeout=600)
        client = OpenAI(base_url=args.base_url, api_key=secret or "EMPTY", max_retries=0, http_client=owned)
        transport = OpenAITransport(client)
    try:
        for spec in specs:
            result = run_scenario(spec, generated[spec["id"]][0], cfg, transport, meter, limit, sandbox)
            _write(args.out / spec["id"] / "transcript.json", result)
            if result["ended"].startswith("aborted"):
                break
    finally:
        if owned is not None:
            owned.close()
        if args.mode == "tools" and sandbox is not None:
            sandbox.close()
        _write(
            args.out / "receipt.json",
            {
                **meter.totals,
                "schema": "tread-showcase/1",
                "base_url": args.base_url,
                "model": args.model,
                "mode": args.mode,
                "seed": args.seed,
                "max_usd": None if args.max_usd is None else str(args.max_usd),
                "responses": meter.responses,
                "stopped_reason": meter.reason,
                "scenarios": [s["id"] for s in specs],
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
