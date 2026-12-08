#!/usr/bin/env bash
# Stage the artifacts the dashboard configs read into one directory per run (no symlinks: the collector refuses them).
# Usage: stage.sh [DRIVE] [MODAL]   DRIVE = evidence drive (default ~/.cache/tq-ops/drive), MODAL = modal CLI.
# Reads only: copies finished summaries and downloads trainer_state.json (training log) files from the tread-runs volume.
set -euo pipefail
D=${1:-$HOME/.cache/tq-ops/drive}
MODAL=${2:-modal}
S=$D/dash-src

stage() { # run dir, volume run, checkpoint
  mkdir -p "$S/$1/checkpoint-$3"
  "$MODAL" volume get --force tread-runs "/$2/training/checkpoint-$3/trainer_state.json" "$S/$1/checkpoint-$3/trainer_state.json"
}
summary() { mkdir -p "$S/$1"; cp "$2" "$S/$1/eval_summary.json"; }

mkdir -p "$S/oss-final"
cp "$D/oss-final/matrix/"{primary_analysis,eval_summary}.json "$S/oss-final/"
for arm in raw-base prompted-base trained; do mkdir -p "$S/oss-final/$arm"; cp "$D/oss-final/matrix/$arm/arm.json" "$S/oss-final/$arm/"; done
summary oss-v4 "$D/oss-v4/gates/eval_summary.json"
summary oss-lfo-v5 "$D/v5/lfo/pair-v5-oss.json"
summary oss-lfo-v5grpo "$D/v5/lfo/pair-v5grpo-oss.json"
summary qwen-lfo-v5 "$D/v5/lfo/pair-v5-qwen.json"

stage oss-final oss-sft-v3b 758
stage oss-v4 oss-sft-v4 908
stage oss-lfo-v5 oss-lfo-v5-sft 376
stage oss-lfo-v5grpo oss-v5grpo-lfo-offline 13
stage qwen-v4 qwen-sft-v4 570
stage qwen-lfo-v5 qwen-lfo-v5-sft 472
