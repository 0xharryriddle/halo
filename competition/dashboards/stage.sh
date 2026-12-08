#!/usr/bin/env bash
# Stage the artifacts the dashboard configs read into one directory per run (no symlinks: the collector refuses them).
# Usage: stage.sh [DRIVE] [MODAL]   DRIVE = evidence drive (default ~/.cache/tq-ops/drive), MODAL = modal CLI.
# Reads only: copies finished summaries, funnels, launch records, training configs and Halo logs, and downloads
# trainer_state.json (training log) files from the tread-runs volume.
set -euo pipefail
D=${1:-$HOME/.cache/tq-ops/drive}
MODAL=${2:-modal}
S=$D/dash-src

stage() { # run dir, volume run, checkpoint
  mkdir -p "$S/$1/checkpoint-$3"
  "$MODAL" volume get --force tread-runs "/$2/training/checkpoint-$3/trainer_state.json" "$S/$1/checkpoint-$3/trainer_state.json"
}
summary() { mkdir -p "$S/$1"; cp "$2" "$S/$1/eval_summary.json"; }
config() { mkdir -p "$S/$1"; cp "$2" "$S/$1/config.yaml"; }       # the pinned training config the run started from
runlog() { mkdir -p "$S/$1/log"; cp "$2" "$S/$1/log/run.log"; }   # Halo's log: method line and train_runtime

mkdir -p "$S/oss-final"
cp "$D/oss-final/matrix/"{primary_analysis,eval_summary}.json "$S/oss-final/"
for arm in raw-base prompted-base trained; do
  mkdir -p "$S/oss-final/$arm"
  cp "$D/oss-final/matrix/$arm/"{arm,launch}.json "$S/oss-final/$arm/"
  # The vLLM engine line names the weight quantization the arm was served with.
  grep -a -m1 -o 'quantization=[A-Za-z0-9_]*' "$D/oss-final/logs/$arm.log" | cut -d= -f2 >"$S/oss-final/$arm/quantization.txt"
done
cp "$D/oss-final/diag/funnel.json" "$S/oss-final/funnel-diag.json"
cp "$D/oss-final/general-locked/general_summary.json" "$S/oss-final/"
cp "$D/oss-final/"{contaminated-worlds,secondary_excluding_detected_overlap}.json "$S/oss-final/"
config oss-final "$D/oss-final/lock-src/oss-sft-v3b-pinned.yaml"
summary oss-v4 "$D/oss-v4/gates/eval_summary.json"
summary oss-lfo-v5 "$D/v5/lfo/pair-v5-oss.json"
summary oss-lfo-v5grpo "$D/v5/lfo/pair-v5grpo-oss.json"
summary qwen-lfo-v5 "$D/v5/lfo/pair-v5-qwen.json"

cp "$D/v5/lfo-decision-oss.json" "$S/oss-lfo-v5/lfo-decision.json"
cp "$D/v5/lfo-decision-oss-grpo.json" "$S/oss-lfo-v5grpo/lfo-decision.json"
cp "$D/v5/lfo-decision-qwen.json" "$S/qwen-lfo-v5/lfo-decision.json"
config oss-v4 "$D/v5/lfo/ref/oss-sft-v4-pinned.yaml"
config oss-lfo-v5 "$D/v5/lfo/oss-lfo-v5-sft-pinned.yaml"
config oss-lfo-v5grpo "$D/v5/grpo/s/oss-v5grpo-lfo-offline.yaml"
config qwen-v4 "$D/v5/lfo/ref/qwen-sft-v4-pinned.yaml"
config qwen-lfo-v5 "$D/v5/lfo/qwen-lfo-v5-sft-pinned.yaml"
runlog oss-v4 "$D/oss-v4/logs/sft.log"
runlog oss-lfo-v5 "$D/v5/logs/lfo-oss-v5-sft.log"
runlog oss-lfo-v5grpo "$D/v5/grpo/logs/offline.log"
runlog qwen-lfo-v5 "$D/v5/logs/lfo-qwen-v5-sft.log"

stage oss-final oss-sft-v3b 758
stage oss-v4 oss-sft-v4 908
stage oss-lfo-v5 oss-lfo-v5-sft 376
stage oss-lfo-v5grpo oss-v5grpo-lfo-offline 13
stage qwen-v4 qwen-sft-v4 570
stage qwen-lfo-v5 qwen-lfo-v5-sft 472
