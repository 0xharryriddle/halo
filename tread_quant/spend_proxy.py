"""Loopback OpenAI-compatible proxy that hard-caps hosted spend for an unmodified Halo ``eval_env.py`` (D-052).

Every forwarded request first reserves its worst case (prompt bound x input price + requested completion tokens x
output price) through the teacher ``SpendMeter``; a request the remaining budget cannot cover is withheld and the
proxy refuses all later requests. The upstream key is read from a named environment variable and never leaves the
process except in the upstream Authorization header.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletion

from tread_quant.openai_compat import ChatAbort, RequestLimit, RequestUsage, SpendMeter


class _Upstream:
    live = True

    def __init__(self, client: OpenAI):
        self.client = client

    def complete(self, **request: Any) -> dict[str, Any]:
        # Low-level post keeps vLLM-style sampling fields (top_k, min_p, ...) verbatim instead of dropping them.
        return self.client.post("/chat/completions", body=request, cast_to=ChatCompletion).model_dump(mode="json")


class CappedProxy:
    def __init__(self, client: OpenAI, secret: str, *, model: str, max_usd: Decimal, limit: RequestLimit):
        self.upstream, self.model, self.limit = _Upstream(client), model, limit
        totals = {"api_errors": 0, "input_tokens": 0, "output_tokens": 0, "est_usd": 0.0}
        self.meter = SpendMeter(max_usd, totals, secret, "Proxy upstream")

    def complete(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("model") != self.model or request.get("stream") or request.get("n", 1) != 1:
            raise ChatAbort("only non-streaming single completions of the configured model are forwarded")
        output = request.get("max_completion_tokens") or request.get("max_tokens")
        if type(output) is not int or not 0 < output <= self.limit.output_bound:
            raise ChatAbort("each request must bound its completion tokens within the proxy limit")
        limit = RequestLimit(self.limit.prompt_bound, output, self.limit.price_in_per_m, self.limit.price_out_per_m)
        return self.meter.complete(self.upstream, request, limit, RequestUsage(), backoff=time.sleep)

    def receipt(self) -> dict[str, Any]:
        with self.meter.condition:
            outstanding = {"reserved_usd": str(self.meter.reserved), "uncertain_usd": str(self.meter.uncertain)}
        return {
            **outstanding,
            **self.meter.totals,
            "schema": "tread-spend-proxy/1",
            "model": self.model,
            "max_usd": str(self.meter.max_usd),
            "responses": self.meter.responses,
            "stopped_reason": self.meter.reason,
        }


def _handler(proxy: CappedProxy) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep request lines (and any echoed payload) off the console
            pass

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": proxy.model, "object": "model"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": {"message": "not found"}})
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._send(200, proxy.complete(request))
            except ChatAbort as exc:
                # 400 is not retried by OpenAI clients; the run fails visibly instead of burning retries.
                self._send(400, {"error": {"message": str(exc), "type": "spend_cap"}})
            except (ValueError, TypeError):
                self._send(400, {"error": {"message": "malformed request"}})

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", required=True, help="https OpenAI-compatible API root")
    parser.add_argument("--api-key-env", required=True, help="environment variable NAME holding the upstream key")
    parser.add_argument("--model", required=True, help="the only model ID forwarded")
    parser.add_argument("--max-usd", required=True, type=Decimal)
    parser.add_argument("--price-in-per-m", required=True, type=Decimal)
    parser.add_argument("--price-out-per-m", required=True, type=Decimal)
    parser.add_argument(
        "--prompt-bound", type=int, default=131_072, help="endpoint hard context limit; bounds any request's prompt"
    )
    parser.add_argument("--output-bound", type=int, default=4_096, help="largest completion bound accepted")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args(argv)
    url = urlsplit(args.upstream)
    if url.scheme != "https" or url.username is not None or url.query or url.fragment:
        parser.error("--upstream must be https without credentials, queries or fragments")
    prices = (args.max_usd, args.price_in_per_m, args.price_out_per_m)
    if any(not p.is_finite() or p < 0 for p in prices) or args.max_usd <= 0:
        parser.error("--max-usd must be positive and prices finite and nonnegative")
    if min(args.prompt_bound, args.output_bound) < 1:
        parser.error("token bounds must be positive")
    secret = os.environ.get(args.api_key_env, "")
    if not secret.strip():
        parser.error(f"set {args.api_key_env}")
    limit = RequestLimit(args.prompt_bound, args.output_bound, args.price_in_per_m, args.price_out_per_m)
    with (
        httpx.Client(follow_redirects=False, trust_env=False, timeout=300) as http,
        OpenAI(base_url=args.upstream, api_key=secret, max_retries=0, http_client=http) as client,
    ):
        proxy = CappedProxy(client, secret, model=args.model, max_usd=args.max_usd, limit=limit)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), _handler(proxy))
        # Non-daemon request threads: server_close() joins in-flight upstream calls before the receipt is written.
        server.daemon_threads, server.block_on_close = False, True
        sys.stderr.write(f"capped proxy on http://127.0.0.1:{args.port}/v1 (max ${args.max_usd})\n")
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            proxy.meter.stop("proxy shutting down")
            server.server_close()
            args.receipt.write_text(json.dumps(proxy.receipt(), indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
