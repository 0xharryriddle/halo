"""Start the dashboard or export a local HTML snapshot."""

import argparse
import json
import os
import sys
from pathlib import Path

from tread_quant.dashboard.collect import read_changelog
from tread_quant.dashboard.server import build_server, export_dashboard


def load_config(path):
    """Run directories and page content from a JSON config.

    `runs` entries are a directory or `{"path", "title", "note", "precision_note"}`; `~`, `$VARS` and paths relative to the config are
    expanded. A directory that does not exist yet (a run still to come) is skipped with a notice on stderr. Optional
    page keys: `track`, `title`, `method` (`{"paragraphs": [...], "reference": "..."}`) and `changelog`
    (`{"file", "first", "last"}`, a decision-log table and its D-number range).
    """
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))

    def resolve(raw):
        return path.parent / Path(os.path.expandvars(raw)).expanduser()

    runs, labels = [], []
    for entry in config["runs"]:
        entry = {"path": entry} if isinstance(entry, str) else entry
        run = resolve(entry["path"])
        if run.is_dir():
            runs.append(run)
            labels.append({key: entry.get(key) for key in ("title", "note", "precision_note")})
        else:
            print(f"dashboard: skipping missing run directory {entry['path']}", file=sys.stderr)  # noqa: T201
    page = {key: config.get(key) for key in ("track", "title", "method")}
    page["labels"] = labels
    if log := config.get("changelog"):
        page["changelog"] = read_changelog(resolve(log["file"]), log["first"], log["last"])
    return runs, page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        default=[],
        metavar="DIR",
        help="Final matrix or Halo training directories, in display order",
    )
    where.add_argument(
        "--config", type=Path, metavar="FILE.json", help="JSON config (runs and page content) instead of --runs"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765; 0 picks an available port)")
    parser.add_argument(
        "--refresh", type=int, default=15, metavar="SECONDS", help="Polling interval (default: 15; 0 disables polling)"
    )
    parser.add_argument(
        "--export", type=Path, metavar="OUT.html", help="Create an offline snapshot instead of serving"
    )
    args = parser.parse_args()
    page = None
    if args.config is not None:
        args.runs, page = load_config(args.config)
        if not args.runs:
            parser.error(f"no run directory in {args.config} exists yet")
    for run in args.runs:
        if not run.is_dir():
            parser.error(f"not a run directory: {run}")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in 0..65535")
    if not 0 <= args.refresh <= 2147483:
        parser.error("--refresh must be in 0..2147483 seconds")
    try:
        if args.export is not None:
            export_dashboard(args.runs, args.export, page)
            return
        with build_server(args.runs, host=args.host, port=args.port, refresh=args.refresh, page=page) as server:
            print(f"Halo training dashboard: http://{args.host}:{server.server_port}", flush=True)  # noqa: T201
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                return
    except OSError as exc:
        parser.exit(1, f"dashboard: {exc}\n")


if __name__ == "__main__":
    main()
