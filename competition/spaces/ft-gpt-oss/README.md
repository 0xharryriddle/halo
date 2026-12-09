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
- **Seed disclosure (D-112):** each eval request used the run's constant sampling seed for every item and turn (`eval_matrix.py` `eval_extra_body`); within a seed, many items of a family open with an identical first assistant turn (303–473 of 918 episodes per arm on the final, comparing text and tool calls with arguments), so items are not independent samples and the paired interval understates seed uncertainty. Per seed, eval-out trap passes were trained 9/0/0 vs raw 9/5/14 and prompted 7/6/12 (of 90). See D-112. A same-precision BF16 base, run afterwards as a secondary control on the eval-out traps only (D-113), scored 26/270 (per seed 7 / 6 / 13), close to the MXFP4 raw base, so the precision change does not explain the result.

### External reference ladder

| Model | Eval-out traps (primary cohort) | Eval-in, excluding detected overlap | Pooled, excluding detected overlap |
|---|---|---|---|
| trained (our final arm, 3 seeds pooled; primary basis) | 9/270 (3.3%, Wilson 1.8–6.2) | 325/348 (93.4%, Wilson 90.3–95.6) | 358/888 (40.3%, Wilson 37.1–43.6) |
| trained (our final arm, seed 0) | 9/90 (10.0%, Wilson 5.4–17.9) | 108/116 (93.1%, Wilson 87.0–96.5) | 126/296 (42.6%, Wilson 37.1–48.3) |
| raw-base (our final arm, 3 seeds pooled; primary basis) | 28/270 (10.4%, Wilson 7.3–14.6) | 84/348 (24.1%, Wilson 19.9–28.9) | 154/888 (17.3%, Wilson 15.0–20.0) |
| raw-base (our final arm, seed 0) | 9/90 (10.0%, Wilson 5.4–17.9) | 19/116 (16.4%, Wilson 10.7–24.2) | 38/296 (12.8%, Wilson 9.5–17.1) |
| prompted-base (our final arm, 3 seeds pooled; primary basis) | 25/270 (9.3%, Wilson 6.4–13.3) | 69/348 (19.8%, Wilson 16.0–24.3) | 125/888 (14.1%, Wilson 11.9–16.5) |
| prompted-base (our final arm, seed 0) | 7/90 (7.8%, Wilson 3.8–15.2) | 28/116 (24.1%, Wilson 17.3–32.7) | 44/296 (14.9%, Wilson 11.3–19.4) |
| openai/gpt-oss-120b (hosted, seed 0) | 23/90 (25.6%, Wilson 17.7–35.4) | 63/116 (54.3%, Wilson 45.3–63.1) | 108/296 (36.5%, Wilson 31.2–42.1) |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 (hosted, seed 0) | 16/90 (17.8%, Wilson 11.2–26.9) | 22/116 (19.0%, Wilson 12.9–27.0) | 48/296 (16.2%, Wilson 12.5–20.8) |
| anthropic/claude-sonnet-5.5 (hosted, seed 0) | 79/90 (87.8%, Wilson 79.4–93.0) | — | 79/90 (87.8%, Wilson 79.4–93.0) |
| openai/gpt-6.2-sol (hosted, seed 0) | 90/90 (100.0%, Wilson 95.9–100.0) | — | 90/90 (100.0%, Wilson 95.9–100.0) |

Secondary external reference, descriptive only, not used for selection. Hosted rows are seed 0 only; for our arms the 3-seed pooled row is the primary basis and the seed 0 row is shown next to it so that seed 0 never stands alone. Hosted endpoints use their own chat templates and tool-call parsing, so rows are not a controlled comparison. Source: the ladder summary (`summary.json`, sha256 `216fcea7…`).

## Method
Verified traces (first-party references, hosted `gpt-oss-120b` teacher rows, licensed replay) → LoRA SFT. Candidate rule fixed before the final (D-100, D-101); no checkpoint was reselected after seeing the final (D-103). Details: `tread_quant/RUNBOOK.md`.

## How to reproduce
Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/work>.

## Third-party materials
Base model; `oasst1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card). Reference-ladder models (Nebius, OpenRouter) were scored only; their outputs are not training data.

## Platforms used
Only platforms declared in `partner_tracks` (`modal`, `nebius`, `openrouter`; D-104) are counted. White Circle is not used (D-091).

- **Modal** (what ran: SFT, export, scoring of every arm, general-capability scoring, replay, and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). Per-app billing report of the workspace (both tracks; apps from the first receipt through the 2026-12-07T13:00:00 UTC hour): $123.14 across 98 apps: evaluation $57.12, grading sandboxes $37.79, replay $13.42, SFT $5.43, everything else $9.38. The final matrix and `general:locked` came afterwards: $15.61 by app; workspace metered total at that point $161.07. Grading sandboxes of the ladder rows added $2.86 of metered spend.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, 173 in this bundle, are in the SFT data (D-093); two reference-ladder rows, `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`, seed 0; why: an open teacher and an open-model reference). Ladder spend is the proxy estimate (tokens × list price): $1.82 and $3.92. Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.
- **OpenRouter** (what ran: two frontier reference-ladder rows, `openai/gpt-6.2-sol` and `anthropic/claude-sonnet-5.5`, 90 eval-out traps, seed 0; why: a frontier ceiling for the same oracle). Actual key usage for these rows: $4.74 (key total $5.456 minus $0.713 before the final rows); the per-row proxy estimates, $3.31 and $3.22, overestimate it.

## Limitations
Held-out result adverse; retention blocked; partial overlap check; synthetic data only.
