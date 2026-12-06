---
title: Tread-Quant — gpt-oss-20b
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

<!-- Skeleton. index.html is the recipe banner: build it with the command in competition/PACKAGING-TODO.md.
     Every PENDING below is filled from the named file; delete this comment when done. -->

# Tread-Quant — gpt-oss-20b: writeup

Team lead: @0xharryriddle

## What we did and why
PENDING (from the final decision log entry and `competition/SUBMISSION.md`).

## Method
Executable-oracle post-training: SFT on verified trajectories with licensed replay, then offline GRPO on oracle pass/fail. Details: `tread_quant/RUNBOOK.md`.

## Results
PENDING: filled from `primary_analysis.json` of the final matrix (`$HALO_SCRATCH/oss-final-matrix/`). Pre-training receipts are on the banner above.

## How to reproduce
Commands in `competition/SUBMISSION.md`. PENDING: public repository link.

## Third-party materials
Base model, replay datasets (oasst1, hermes-function-calling-v1; Apache-2.0), Nebius-hosted gpt-oss-120b teacher traces (see the dataset card).

## Platforms used
PENDING: what ran where, how much and why, from the spend ledgers. Only platforms listed in `partner_tracks` count.

## Limitations
PENDING (mirror `limitations` in `submission.yaml`).
