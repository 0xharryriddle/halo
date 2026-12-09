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
- **Seed disclosure (D-112):** each eval request used the run's constant sampling seed for every item and turn (`eval_matrix.py` `eval_extra_body`); within a seed, many items of a family open with an identical first assistant turn (303–473 of 918 episodes per arm on the final, comparing text and tool calls with arguments), so items are not independent samples and the paired interval understates seed uncertainty. Per seed, eval-out trap passes were trained {{fact:oss.seed.trained}} vs raw {{fact:oss.seed.raw}} and prompted {{fact:oss.seed.prompted}} (of {{fact:oss.primary.items}}). See D-112. A same-precision BF16 base, run afterwards as a secondary control on the eval-out traps only (D-113), scored 26/270 (per seed 7 / 6 / 13), close to the MXFP4 raw base, so the precision change does not explain the result.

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

Secondary external reference, descriptive only, not used for selection. Hosted rows are seed 0 only; for our arms the {{fact:oss.seeds}}-seed pooled row is the primary basis and the seed 0 row is shown next to it so that seed 0 never stands alone. Hosted endpoints use their own chat templates and tool-call parsing, so rows are not a controlled comparison. Source: the ladder summary (`summary.json`, sha256 `{{fact:ladder.sha}}…`).

## Method
Verified traces (first-party references, hosted `gpt-oss-120b` teacher rows, licensed replay) → LoRA SFT. Candidate rule fixed before the final (D-100, D-101); no checkpoint was reselected after seeing the final (D-103). Details: `tread_quant/RUNBOOK.md`.

## How to reproduce
Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/work>.

## Third-party materials
Base model; `oasst1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card). Reference-ladder models (Nebius, OpenRouter) were scored only; their outputs are not training data.

## Platforms used
Only platforms declared in `partner_tracks` (`modal`, `nebius`, `openrouter`; D-104) are counted. White Circle is not used (D-091).

- **Modal** (what ran: SFT, export, scoring of every arm, general-capability scoring, replay, and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). Per-app billing report of the workspace (both tracks; apps from the first receipt through the {{fact:modal.bill.through}} UTC hour): {{fact:modal.bill.total}} across {{fact:modal.bill.apps}} apps: evaluation {{fact:modal.bill.eval}}, grading sandboxes {{fact:modal.bill.sandbox}}, replay {{fact:modal.bill.replay}}, SFT {{fact:modal.bill.sft}}, everything else {{fact:modal.bill.rest}}. The final matrix and `general:locked` came afterwards: {{fact:modal.final.total}} by app; workspace metered total at that point {{fact:modal.final.metered}}. Grading sandboxes of the ladder rows added {{fact:modal.ladder.delta}} of metered spend.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, {{fact:oss.bundle.teacher}} in this bundle, are in the SFT data (D-093); two reference-ladder rows, `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`, seed 0; why: an open teacher and an open-model reference). Ladder spend is the proxy estimate (tokens × list price): {{fact:nebius.ladder.gpt_oss_120b}} and {{fact:nebius.ladder.deepseek}}. Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.
- **OpenRouter** (what ran: two frontier reference-ladder rows, `openai/gpt-6.2-sol` and `anthropic/claude-sonnet-5.5`, 90 eval-out traps, seed 0; why: a frontier ceiling for the same oracle). Actual key usage for these rows: {{fact:or.key.delta}} (key total {{fact:or.key.total}} minus {{fact:or.key.before}} before the final rows); the per-row proxy estimates, {{fact:or.proxy.sol}} and {{fact:or.proxy.sonnet}}, overestimate it.

## Limitations
Held-out result adverse; retention blocked; partial overlap check; synthetic data only.
