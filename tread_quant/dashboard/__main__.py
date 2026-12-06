"""Start the dashboard or export a local HTML snapshot."""

import argparse
import json
import os
import sys
from pathlib import Path

from tread_quant.dashboard.server import build_server, export_dashboard


def config_runs(path):
    """Run directories listed in a JSON config; `~`, `$VARS` and paths relative to the config are expanded.

    A directory that does not exist yet (a run still to come) is skipped with a notice on stderr.
    """
    path = Path(path)
    runs = []
    for raw in json.loads(path.read_text(encoding="utf-8"))["runs"]:
        run = path.parent / Path(os.path.expandvars(raw)).expanduser()
        if run.is_dir():
            runs.append(run)
        else:
            print(f"dashboard: skipping missing run directory {raw}", file=sys.stderr)  # noqa: T201
    return runs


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
    where.add_argument("--config", type=Path, metavar="FILE.json", help='JSON {"runs": [DIR, ...]} instead of --runs')
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765; 0 picks an available port)")
    parser.add_argument(
        "--refresh", type=int, default=15, metavar="SECONDS", help="Polling interval (default: 15; 0 disables polling)"
    )
    parser.add_argument(
        "--export", type=Path, metavar="OUT.html", help="Create an offline snapshot instead of serving"
    )
    args = parser.parse_args()
    if args.config is not None:
        args.runs = config_runs(args.config)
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
            export_dashboard(args.runs, args.export)
            return
        with build_server(args.runs, host=args.host, port=args.port, refresh=args.refresh) as server:
            print(f"Halo training dashboard: http://{args.host}:{server.server_port}", flush=True)  # noqa: T201
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                return
    except OSError as exc:
        parser.exit(1, f"dashboard: {exc}\n")


if __name__ == "__main__":
    main()
