"""Start the dashboard or export a local HTML snapshot."""

import argparse
from pathlib import Path

from tread_quant.dashboard.server import build_server, export_dashboard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        required=True,
        metavar="DIR",
        help="Final matrix or Halo training directories, in display order",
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
