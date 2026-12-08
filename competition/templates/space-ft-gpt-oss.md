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
Executable-oracle post-training on synthetic market-data research tasks with leakage traps and matched clean twins: supervised fine-tuning on oracle-verified trajectories with licensed replay. Honest summary: {{fact:oss.primary.trained}} vs {{fact:oss.primary.raw}} (raw base) and {{fact:oss.primary.prompted}} (prompted base) on the eval-out traps; decision `{{fact:oss.decision}}`.

## Results (adverse held-out result first)
- **Eval-out traps (preregistered primary):** trained {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}), raw {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}), prompted {{fact:oss.primary.prompted}} ({{fact:oss.primary.prompted.pct}}). Trained − raw {{fact:oss.primary.vs_raw}}; trained − prompted {{fact:oss.primary.vs_prompted}}. Decision: {{fact:oss.decision}}.
- **In-distribution (seven trained families):** all 306 items, trained {{fact:oss.all.eval_in.trained}} vs {{fact:oss.all.eval_in.raw}} (raw) and {{fact:oss.all.eval_in.prompted}} (prompted). Excluding detected overlap ({{fact:oss.x.items}} items): {{fact:oss.x.eval_in.trained}} vs {{fact:oss.x.eval_in.raw}} and {{fact:oss.x.eval_in.prompted}}. These families were in the training data.
- **Retention (`general:locked`):** {{fact:oss.general.verdict}}; tools {{fact:oss.general.tools}}, macro {{fact:oss.general.macro}}.
- **Overlap:** disclosed in D-102; "excluding detected overlap" is not "uncontaminated".

### External reference ladder

| Model | Eval-out traps (primary cohort) | Eval-in, excluding detected overlap | Pooled, excluding detected overlap |
|---|---|---|---|
{{LADDER:arm:trained}}
{{LADDER:arm:raw-base}}
{{LADDER:arm:prompted-base}}
{{LADDER:openai/gpt-oss-120b}}
{{LADDER:deepseek-ai/DeepSeek-V4.1-Flash-1017}}
{{LADDER:anthropic/claude-sonnet-5.5}}
{{LADDER:openai/gpt-6.2-sol}}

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
