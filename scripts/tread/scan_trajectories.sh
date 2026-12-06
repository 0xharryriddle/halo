#!/usr/bin/env bash
# Usage: bash scripts/tread/scan_trajectories.sh TRAJECTORIES_DIR
# Refuses to pass unless trufflehog ran: exit 0 = scanner ran and found no verified secret, 183 = verified
# secret found (redact it, rescan), 2 = bad usage or scanner missing. Verified-only: review unverified
# findings yourself with `trufflehog filesystem --results=unverified,unknown DIR` before publishing.
# Install: https://github.com/trufflesecurity/trufflehog#floppy_disk-installation
#   (e.g. `curl -sSfL https://raw.githubusercontent.com/trufflesecurity/trufflehog/main/scripts/install.sh | sh -s -- -b ~/.local/bin`)
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: scan_trajectories.sh TRAJECTORIES_DIR" >&2; exit 2; }
dir=$1
[ -d "$dir" ] || { echo "scan_trajectories: not a directory: $dir" >&2; exit 2; }
command -v trufflehog >/dev/null || { echo "scan_trajectories: trufflehog not installed; refusing to pass (see header for install)" >&2; exit 2; }
exec trufflehog filesystem "$dir" --results=verified --fail --no-update
