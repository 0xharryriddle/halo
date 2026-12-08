---
title: Tread-Quant (Qwen3-4B)
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

<!-- Not published. index.html is the result sheet from tread/banners/render_banner.py. -->

# Tread-Quant (Qwen3-4B): writeup

Team lead: @0xharryriddle

## What we did and why
Executable-oracle post-training on synthetic market-data research tasks with leakage traps and matched clean twins: supervised fine-tuning on oracle-verified trajectories with licensed replay. Honest summary: no final evaluation (D-100).

## Results
- **Final evaluation:** not run (D-100); no held-out claim.
- **Dev warm-start panel (development data):** trained {{fact:qwen.dev.trained}}, raw {{fact:qwen.dev.raw}}, prompted {{fact:qwen.dev.prompted}}.
- **Dev retention:** blocked; macro {{fact:qwen.general.macro}}, tools {{fact:qwen.general.tools}}, math {{fact:qwen.general.math}}.

## Method
Verified traces (first-party references, hosted teacher rows, licensed replay) → LoRA SFT, stopped at v4 (D-100). Details: `tread_quant/RUNBOOK.md`.

## How to reproduce
Commands in `competition/SUBMISSION.md`. {{PENDING:public repository link}}

## Third-party materials
Base model; `oasst1` and `hermes-function-calling-v1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms).

## Platforms used
{{PENDING:what ran where, how much and why, from the spend ledgers}}

## Limitations
No final evaluation; retention blocked; dev gains are not generalisation evidence.
