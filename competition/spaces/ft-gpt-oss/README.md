---
title: Tread-Quant (gpt-oss-20b)
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

<!-- Not published. index.html is the result sheet from tread/banners/render_banner.py. -->

# Tread-Quant (gpt-oss-20b): writeup

Team lead: @0xharryriddle

## What we did and why
Executable-oracle post-training on synthetic market-data research tasks with leakage traps and matched clean twins: supervised fine-tuning on oracle-verified trajectories with licensed replay. Honest summary: 9/270 vs 28/270 (raw base) and 25/270 (prompted base) on the eval-out traps; decision `not_shown`.

## Results (adverse held-out result first)
- **Eval-out traps (preregistered primary):** trained 9/270 (3.3%), raw 28/270 (10.4%), prompted 25/270 (9.3%). Trained − raw −7.04 pp [−11.11, −2.96]; trained − prompted −5.93 pp [−9.63, −2.59]. Decision: not_shown.
- **In-distribution (seven trained families):** all 306 items, trained 352/378 vs 85/378 (raw) and 71/378 (prompted). Excluding detected overlap (296 items): 325/348 vs 84/348 and 69/348. These families were in the training data.
- **Retention (`general:locked`):** block; tools −18.75 pp [−31.25, −8.33], macro −3.65 pp [−7.29, 0.00].
- **Overlap:** disclosed in D-102; "excluding detected overlap" is not "uncontaminated".

### External reference ladder

| Model | Eval-out traps (primary cohort) | Eval-in, excluding detected overlap | Pooled, excluding detected overlap |
|---|---|---|---|
| trained (our final arm, seed 0) | 9/90 (10.0%, Wilson 5.4–17.9) | 108/116 (93.1%, Wilson 87.0–96.5) | 126/296 (42.6%, Wilson 37.1–48.3) |
| raw-base (our final arm, seed 0) | 9/90 (10.0%, Wilson 5.4–17.9) | 19/116 (16.4%, Wilson 10.7–24.2) | 38/296 (12.8%, Wilson 9.5–17.1) |
| prompted-base (our final arm, seed 0) | 7/90 (7.8%, Wilson 3.8–15.2) | 28/116 (24.1%, Wilson 17.3–32.7) | 44/296 (14.9%, Wilson 11.3–19.4) |
| openai/gpt-oss-120b (hosted, seed 0) | 23/90 (25.6%, Wilson 17.7–35.4) | 63/116 (54.3%, Wilson 45.3–63.1) | 108/296 (36.5%, Wilson 31.2–42.1) |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 (hosted, seed 0, incomplete: 71/306 items scored) | 2/8 (25.0%, Wilson 7.1–59.1) | 3/51 (5.9%, Wilson 2.0–15.9) | 8/67 (11.9%, Wilson 6.2–21.8) |
| anthropic/claude-sonnet-5.5 (hosted, seed 0) | 79/90 (87.8%, Wilson 79.4–93.0) | — | 79/90 (87.8%, Wilson 79.4–93.0) |
| openai/gpt-6.2-sol (hosted, seed 0) | 90/90 (100.0%, Wilson 95.9–100.0) | — | 90/90 (100.0%, Wilson 95.9–100.0) |

Secondary external reference, descriptive only, not used for selection, one sampling seed; hosted endpoints use their own chat templates and tool-call parsing, so rows are not a controlled comparison. Source: `~/.cache/tq-ops/drive/ladder/summary.json` (`{{PENDING:rows not yet in summary.json stay as placeholders}}`).

## Method
Verified traces (first-party references, hosted `gpt-oss-120b` teacher rows, licensed replay) → LoRA SFT. Candidate rule fixed before the final (D-100, D-101); no checkpoint was reselected after seeing the final (D-103). Details: `tread_quant/RUNBOOK.md`.

## How to reproduce
Commands in `competition/SUBMISSION.md`. {{PENDING:public repository link}}

## Third-party materials
Base model; `oasst1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card).

## Platforms used
{{PENDING:what ran where, how much and why, from the spend ledgers; only platforms in partner_tracks count}}

## Limitations
Held-out result adverse; retention blocked; partial overlap check; synthetic data only.
