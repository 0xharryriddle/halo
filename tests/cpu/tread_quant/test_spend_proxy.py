import json
import threading
import time
from decimal import Decimal
from http.server import ThreadingHTTPServer

import httpx
import pytest

from tread_quant.openai_compat import ChatAbort, RequestLimit
from tread_quant.spend_proxy import CappedProxy, _handler

REPLY = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "teacher",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


def _proxy(max_usd: str, sent: list) -> CappedProxy:
    proxy = CappedProxy(
        None,
        "k" * 16,
        model="teacher",
        max_usd=Decimal(max_usd),
        limit=RequestLimit(20_000, 4_096, Decimal("0.2"), Decimal("0.8")),
    )
    proxy.upstream.complete = lambda **request: sent.append(request) or REPLY
    return proxy


def test_withholds_requests_the_budget_cannot_cover_and_rejects_unbounded_ones():
    sent = []
    request = {"model": "teacher", "messages": [], "max_tokens": 2_000, "top_k": -1}
    proxy = _proxy("1", sent)
    assert proxy.complete(dict(request)) == REPLY
    assert sent == [request]  # vLLM-style sampling fields pass through untouched
    # Worst case per request: 20,000 x $0.20/M + 2,000 x $0.80/M = $0.0056 > $0.005.
    tight = _proxy("0.005", sent)
    with pytest.raises(ChatAbort, match="worst-case"):
        tight.complete(dict(request))
    with pytest.raises(ChatAbort):
        tight.complete(dict(request))  # the run stays stopped
    with pytest.raises(ChatAbort):
        _proxy("1", sent).complete({"model": "teacher", "messages": []})
    with pytest.raises(ChatAbort):
        _proxy("1", sent).complete({**request, "model": "other"})
    assert len(sent) == 1
    assert proxy.receipt()["responses"] == 1 and proxy.receipt()["input_tokens"] == 10
    assert "worst-case" in tight.receipt()["stopped_reason"]


def test_http_surface_returns_completions_and_refuses_over_cap_without_retry():
    for cap, status in (("1", 200), ("0.005", 400)):
        proxy = _proxy(cap, [])
        server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(proxy))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/v1"
            assert httpx.get(f"{url}/models").json()["data"][0]["id"] == "teacher"
            reply = httpx.post(
                f"{url}/chat/completions", json={"model": "teacher", "messages": [], "max_tokens": 2_000}
            )
            assert reply.status_code == status
            assert reply.json() == REPLY if status == 200 else json.loads(reply.text)["error"]["type"] == "spend_cap"
        finally:
            server.shutdown()


def test_shutdown_drains_in_flight_calls_before_the_receipt():
    proxy = _proxy("1", [])
    entered = threading.Event()

    def slow(**request):
        entered.set()
        time.sleep(0.5)
        return REPLY

    proxy.upstream.complete = slow
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(proxy))
    server.daemon_threads, server.block_on_close = False, True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    body = {"model": "teacher", "messages": [], "max_tokens": 2_000}
    client = threading.Thread(target=httpx.post, args=(url,), kwargs={"json": body, "timeout": 5})
    client.start()
    assert entered.wait(5)
    server.shutdown()
    proxy.meter.stop("proxy shutting down")
    server.server_close()
    receipt = proxy.receipt()
    assert receipt["responses"] == 1 and Decimal(receipt["reserved_usd"]) == 0
    client.join(5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
