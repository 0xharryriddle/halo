"""Loopback HTTP routes and single-file export for the dashboard."""

import base64
import hashlib
import json
import re
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from tread_quant.dashboard.collect import collect_overview, collect_run

_STATIC_DIR = Path(__file__).with_name("static")
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
_RUN_ROUTE = re.compile(r"/api/runs/(0|[1-9][0-9]{0,9})")
_SCRIPT_DATA_ESCAPES = str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "/": r"\u002f"})


def _encode_json(data):
    return json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _policy(script, style, connect):
    return (
        f"default-src 'none'; script-src {script}; style-src {style}; connect-src {connect}; "
        "img-src data:; base-uri 'none'; form-action 'none'"
    )


def _hash_source(text):
    digest = base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")
    return f"'sha256-{digest}'"


def _labelled(run, page, index):
    """Attach the config's title and note for this run, when it has any."""
    labels = page["labels"] if page else []
    return {**run, **labels[index]} if index < len(labels) else run


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, runs, refresh, host, page, **kwargs):
        self.runs = runs
        self.page = page
        self.refresh = refresh
        self.allowed_hosts = {host.lower()}
        if host in ("127.0.0.1", "localhost", "0.0.0.0"):
            self.allowed_hosts.update(("127.0.0.1", "localhost"))
        super().__init__(*args, **kwargs)

    def do_GET(self):
        authority = self.headers.get("Host", "").lower()
        address, port = self.connection.getsockname()
        hosts = self.allowed_hosts | {address}
        accepted = hosts | {f"{host}:{port}" for host in hosts}
        if authority not in accepted:
            self._json(403, {"error": "Unregistered host"})
            return
        if self.path in _ASSETS:
            filename, content_type = _ASSETS[self.path]
            self._send(200, content_type, (_STATIC_DIR / filename).read_bytes())
        elif self.path == "/api/runs":
            self._json(
                200,
                {
                    "runs": [self._listed(i) for i in range(len(self.runs))],
                    "refresh": self.refresh,
                    **({"page": self.page} if self.page else {}),
                },
            )
        elif (match := _RUN_ROUTE.fullmatch(self.path)) and (index := int(match[1])) < len(self.runs):
            self._json(200, self._run(index))
        else:
            self._json(404, {"error": "Not found"})

    def _listed(self, index):
        run = self.runs[index]
        overview = {key: value for key, value in collect_overview(run).items() if value}
        return _labelled({"id": index, "name": run.name or "Run", **overview}, self.page, index)

    def _run(self, index):
        return _labelled(collect_run(self.runs[index]), self.page, index)

    def _json(self, status, data):
        self._send(status, "application/json", _encode_json(data).encode("ascii"))

    def _send(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", _policy("'self'", "'self'", "'self'") + "; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)


def build_server(directories, host="127.0.0.1", port=8765, refresh=15, page=None):
    """Bind an HTTP server with a fixed registry of run roots."""
    runs = tuple(Path(directory).resolve() for directory in directories)
    handler = partial(DashboardHandler, runs=runs, refresh=refresh, host=host, page=page)
    return ThreadingHTTPServer((host, port), handler)


def export_dashboard(directories, output, page=None):
    """Create a standalone snapshot without overwriting a file."""
    html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    style = (_STATIC_DIR / "style.css").read_text(encoding="utf-8")
    script = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")
    policy = _policy(_hash_source(script), _hash_source(style), "'none'")
    data = _encode_json(
        {"runs": [_labelled(collect_run(directory), page, i) for i, directory in enumerate(directories)], "page": page}
    ).translate(_SCRIPT_DATA_ESCAPES)
    html = html.replace(
        '<link rel="stylesheet" href="/style.css">',
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n<style>{style}</style>',
    )
    html = html.replace('<script src="/app.js" defer></script>', "")
    html = html.replace(
        "</body>", f'<script id="snapshot" type="application/json">{data}</script>\n<script>{script}</script>\n</body>'
    )
    with Path(output).open("x", encoding="utf-8") as stream:
        stream.write(html)
