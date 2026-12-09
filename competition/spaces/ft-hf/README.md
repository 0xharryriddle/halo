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
- **Dev warm-start panel (development data):** trained 96/96, raw 0/96, prompted 0/96.
- **Dev retention:** blocked; macro −13.54 pp [−21.88, −5.21], tools −16.67 pp [−33.33, −4.17], math −41.67 pp [−66.67, −16.67].

## Method
Verified traces (first-party references, hosted teacher rows, licensed replay) → LoRA SFT, stopped at v4 (D-100). Details: `tread_quant/RUNBOOK.md`.

## How to reproduce
Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/ft-hf>.

## Third-party materials
Base model; `oasst1` and `hermes-function-calling-v1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms).

## Platforms used
Only platforms declared in `partner_tracks` (`modal`, `nebius`) are counted. White Circle is not used (D-091). OpenRouter was not used for this track.

- **Modal** (what ran: SFT, export, development scoring and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). The workspace's per-app billing report covers both tracks and is not split by track (apps from the first receipt through the 2026-12-07T13:00:00 UTC hour): $123.14 across 98 apps: evaluation $57.12, grading sandboxes $37.79, replay $13.42, SFT $5.43, everything else $9.38.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, 178 in the Qwen bundle, are in the SFT data (D-093); why: an open teacher for verified trajectories). Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.

## Limitations
No final evaluation; retention blocked; dev gains are not generalisation evidence.
