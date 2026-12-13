---
title: Tread-Quant (gpt-oss-20b)
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: writeup.html
pinned: false
license: apache-2.0
---

# Tread-Quant: Pure online RL for leak-free quantitative research

**Built for the White Circle Halo Competition 2026** · **Team lead:** `@0xharryriddle` · **Base model:** `openai/gpt-oss-20b` (Apache-2.0)

Read the interactive research post: [`writeup.html`](writeup.html) · Explore all 4,056 runs: [`index.html`](index.html)

*On 90 brand-new financial bug traps across {{fact:v2.seeds}} seeds, Tread-Quant reaches **{{fact:v2.primary.trained.pct}}** ({{fact:v2.primary.trained}}), beating the raw MXFP4 base ({{fact:v2.primary.raw.pct}}, {{fact:v2.primary.vs_raw}}), the BF16 starting weights ({{fact:v2.primary.bf16.pct}}, {{fact:v2.primary.vs_bf16}}), and the checklist-prompted base ({{fact:v2.primary.prompted.pct}}, {{fact:v2.primary.vs_prompted}}) while passing all 192 general capability and tool-use checks (`{{fact:v2.decision}}`).*

<video src="release.mp4" poster="hero.png" controls playsinline width="100%"></video>

*Release film (1:39; captions in `release.srt`, square cut in `release-square.mp4`). Every chart and figure comes straight from the published evaluation logs.*

We trained `openai/gpt-oss-20b` with 12 steps of pure online GRPO in the Halo toolkit: zero supervised fine-tuning, zero teacher scripts, and a binary 0/1 counterfactual oracle inside isolated sandboxes. Training ran on {{fact:v2.train.rows}} prompts from {{fact:v2.train.n_families}} basic task families and stopped at step {{fact:v2.train.steps}} based solely on development checks. We then locked the weights and ran a single evaluation pass on a newly generated `fresh` split against three 20B baselines: the official MXFP4 checkpoint, the BF16 starting weights, and a checklist-prompted base. Our earlier 2-epoch SFT run stays preserved as an ablation on the prior `final` split.

![v2 on the fresh split: four arms](figures/F1-v2-primary-heldout.png)

*Primary held-out eval-out trap pass rates on `fresh` ({{fact:v2.primary.items}} items × {{fact:v2.seeds}} seeds, {{fact:v2.end.total_invalid}} infra-invalid across {{fact:v2.end.total_episodes}} pooled fresh episodes): v2 {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}), raw base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}), prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}). Paired contrasts: v2 − raw {{fact:v2.primary.vs_raw}}, v2 − BF16 {{fact:v2.primary.vs_bf16}}, v2 − prompted {{fact:v2.primary.vs_prompted}}. Source: `evidence/v2/fresh_analysis.json`.*

## Result in four lines

- **Held-out.** v2 {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}) against raw base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) and prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}). v2 minus raw {{fact:v2.primary.vs_raw}} (`{{fact:v2.primary.vs_raw.interpretation}}`); v2 minus BF16 {{fact:v2.primary.vs_bf16}} (`{{fact:v2.primary.vs_bf16.interpretation}}`); v2 minus prompted {{fact:v2.primary.vs_prompted}} (`{{fact:v2.primary.vs_prompted.interpretation}}`).
- **Trained families, new worlds.** Eval-in, all items: v2 {{fact:v2.eval_in.all.trained}} ({{fact:v2.eval_in.all.trained.pct}}) against {{fact:v2.eval_in.all.raw}} raw. Eval-in holds the split's in-distribution families, {{fact:v2.train.n_families}} of which v2 trained on (other worlds); this is not generalisation.
- **Retention.** `general:locked` D-099 verdict `{{fact:v2.general.d099}}`: macro {{fact:v2.general.macro}}, tools {{fact:v2.general.tools}} against caps of {{fact:v2.general.cap.macro}} and {{fact:v2.general.cap.stratum}}; {{fact:v2.general.n_critical}} candidate critical failures.
- **Selection.** Locked under development exception `{{fact:v2.select.exception}}` (`dev-warm` {{fact:v2.select.vs_base}}, `general:dev` D-099 `{{fact:v2.select.general.d099}}` with `0` criticals) ahead of single-shot held-out evaluation on `fresh`.

## What the oracle checks and a running example

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded, in training or in evaluation. The three held-out families are purged cross-validation, corporate actions and timestamp alignment; v2 trained on none of them.

![System architecture: online RL with a counterfactual market oracle](figures/F0-architecture-mechanism.png)

*End-to-end architecture of Tread-Quant: sparse-MoE `gpt-oss-20b` policy (rank-32 LoRA with exact expert-route replay), isolated Modal gVisor sandbox loop, dual-run counterfactual look-ahead oracle with optional White Circle full-trace guardrails, and async online GRPO weight sync.*

![How the counterfactual oracle catches hidden leakage](figures/F0b-counterfactual-before-after.png)

*How the dual-run counterfactual oracle detects hidden look-ahead: future market rows are perturbed after the causal cutoff while past history stays byte-identical, so any script whose past decision changes is caught with zero false negatives.*

**Interactive live examples.** Explore three complete 4-arm episodes in [`writeup.html`](writeup.html) with CSV snapshots, oracle probes, and live White Circle full-trace audit verdicts (checking every tool call and final claim):
- **Corporate-actions trap (`tq-629037a8a881b330`, seed 2):** unadjusted `data/prices.csv` + `data/actions.csv` splits/dividends — Tread-Quant inspects workspace, solves 8/8 probes cleanly with `CLEAR` White Circle verdicts, whereas Raw Base skips inspection (`FLAGGED`) and BF16/Prompted fail.
- **Matched clean twin (`tq-8763949a72ac4b4d`, seed 2, same pair `tqp-fa6f0f8e47b0ed4a`):** pre-adjusted prices where re-adjusting fails — Tread-Quant verifies `data/prices.csv`, avoids over-correcting (`Sharpe 0.448`, `CLEAR`), and solves cleanly while Raw Base and BF16 Base hit the turn cap — making Tread-Quant the only model of all four to pass both the split/dividend trap and its matched clean twin cleanly.
- **Unseen purged cross-validation trap (`tq-04ee4449892db5a0`, seed 0):** overlapping intervals in `data/labels.csv` requiring a 2-business-day embargo — Tread-Quant passes 6/6 oracle probes (`CLEAR`) while all three base arms fail (both Raw and BF16 baselines are flagged by White Circle for skipping file inspection).

## The held-out result

| Eval-out trap passes | Items | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|---|
| All three families | {{fact:v2.primary.items}} | **{{fact:v2.primary.trained}}** | {{fact:v2.primary.raw}} | {{fact:v2.primary.bf16}} | {{fact:v2.primary.prompted}} |
| purged-cross-validation | {{fact:v2.family.purged-cross-validation.items}} | {{fact:v2.family.purged-cross-validation.trained}} | {{fact:v2.family.purged-cross-validation.raw}} | {{fact:v2.family.purged-cross-validation.bf16}} | {{fact:v2.family.purged-cross-validation.prompted}} |
| corporate-actions | {{fact:v2.family.corporate-actions.items}} | {{fact:v2.family.corporate-actions.trained}} | {{fact:v2.family.corporate-actions.raw}} | {{fact:v2.family.corporate-actions.bf16}} | {{fact:v2.family.corporate-actions.prompted}} |
| timestamp-alignment | {{fact:v2.family.timestamp-alignment.items}} | {{fact:v2.family.timestamp-alignment.trained}} | {{fact:v2.family.timestamp-alignment.raw}} | {{fact:v2.family.timestamp-alignment.bf16}} | {{fact:v2.family.timestamp-alignment.prompted}} |

Passes count over items × {{fact:v2.seeds}} seeds. Over item-seed pairs against the raw base: {{fact:v2.primary.vs_raw.wl}} (interval `{{fact:v2.primary.vs_raw.method}}`); against the BF16 base: {{fact:v2.primary.vs_bf16.wl}}; against the prompted base: {{fact:v2.primary.vs_prompted.wl}}. Infra-invalid episodes count as scheduled and never as passes (v2 {{fact:v2.primary.trained.invalid}}, raw {{fact:v2.primary.raw.invalid}}, BF16 {{fact:v2.primary.bf16.invalid}}, prompted {{fact:v2.primary.prompted.invalid}}). Primary decision `{{fact:v2.primary_decision}}`, retention verdict `{{fact:v2.retention_verdict}}`, overall `{{fact:v2.decision}}`.

## Is it noise or precision?

![Per-seed consistency and BF16 precision control](figures/F4-v2-seeds-precision.png)

*Per-seed eval-out trap counts (of {{fact:v2.primary.items}}): v2 {{fact:v2.seed.trained}}, raw {{fact:v2.seed.raw}}, BF16 {{fact:v2.seed.bf16}}, prompted {{fact:v2.seed.prompted}}, alongside the BF16 precision control ({{fact:v2.primary.bf16_vs_raw}}) and contrast with v1's constant-seed collapse ({{fact:oss.seed.trained}}).*

**Seeds.** Per seed, v2 passed {{fact:v2.seed.trained}}, the raw base {{fact:v2.seed.raw}}, the BF16 base {{fact:v2.seed.bf16}} and the prompted base {{fact:v2.seed.prompted}} (of {{fact:v2.primary.items}}), with {{fact:v2.end.total_invalid}} infra-invalid across {{fact:v2.end.total_episodes}} pooled fresh episodes. Sampling seeds are derived per row, sample and request, the fix for the shared seed of our earlier final (D-112). This is evaluation-seed variation only: there is one training run.

**Precision.** v2 is a BF16 export, the raw base the official MXFP4 checkpoint. The BF16 base is the same-precision reference, and BF16 − raw is {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`, interval `{{fact:v2.primary.bf16_vs_raw.method}}`): the size of the precision change by itself.

## External reference ladder

![External reference ladder](figures/F5-v2-external-ladder.png)

*External reference ladder placing local 20B v2 online GRPO ({{fact:v2.primary.trained.pct}}, `fresh`, {{fact:v2.seeds}} seeds) alongside hosted frontier models (`final`, seed 0) and local `gpt-oss-20b` baselines and v1 SFT ablation. Non-controlled across splits and chat templates.*

{{LADDER:v2_table}}

¹ Hosted rows ran only the {{fact:v2.primary.items}} eval-out traps on `final` (seed 0), so "pooled" equals eval-out for them. ² Trained on these families; shown but not ranked. Bold marks the best ranked value in a column and underline the second; ■ marks our v2 candidate. Hosted endpoints ran on `final` with their own chat templates and tool-call parsing, while v2 arms ran on `fresh` across {{fact:v2.seeds}} seeds, so cross-split rows are descriptive external context rather than a controlled comparison. Sources: `evidence/ladder/summary.json` (sha256 `{{fact:ladder.sha}}…`), `evidence/v2/fresh_analysis.json`.

## What changed in behaviour

![Episode end reasons, conditional accuracy, and data inspection rate](figures/F6-v2-end-reasons-behaviour.png)

*All-{{fact:v2.end.per_seed}} fresh episode end reasons (v2 finishes {{fact:v2.end.trained.final_answer.pct}} vs raw {{fact:v2.end.raw.final_answer.pct}}), paired with eval-out trap pass rate given a final answer (v2 {{fact:v2.behaviour.trained.accuracy_given_final}} vs raw {{fact:v2.behaviour.raw.accuracy_given_final}}) and `read_file` inspection rate (v2 {{fact:v2.behaviour.trained.reads}}/ep vs v1 SFT collapse).*

On the eval-out traps, per arm (descriptive):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | {{fact:v2.behaviour.trained.inspect}} | {{fact:v2.behaviour.raw.inspect}} | {{fact:v2.behaviour.bf16.inspect}} | {{fact:v2.behaviour.prompted.inspect}} |
| Read calls per episode | {{fact:v2.behaviour.trained.reads}} | {{fact:v2.behaviour.raw.reads}} | {{fact:v2.behaviour.bf16.reads}} | {{fact:v2.behaviour.prompted.reads}} |
| Ended at the turn cap | {{fact:v2.behaviour.trained.turn_cap}} | {{fact:v2.behaviour.raw.turn_cap}} | {{fact:v2.behaviour.bf16.turn_cap}} | {{fact:v2.behaviour.prompted.turn_cap}} |
| Ended at the output budget | {{fact:v2.behaviour.trained.output_budget}} | {{fact:v2.behaviour.raw.output_budget}} | {{fact:v2.behaviour.bf16.output_budget}} | {{fact:v2.behaviour.prompted.output_budget}} |
| Pass rate given a final answer | {{fact:v2.behaviour.trained.accuracy_given_final}} | {{fact:v2.behaviour.raw.accuracy_given_final}} | {{fact:v2.behaviour.bf16.accuracy_given_final}} | {{fact:v2.behaviour.prompted.accuracy_given_final}} |
| Leak rate | {{fact:v2.behaviour.trained.leak_rate}} | {{fact:v2.behaviour.raw.leak_rate}} | {{fact:v2.behaviour.bf16.leak_rate}} | {{fact:v2.behaviour.prompted.leak_rate}} |

Our SFT candidate's failure was submitting without reading the data ({{fact:oss.funnel.trained.no_read_or_list_at_all}} of {{fact:oss.funnel.trained.n}} eval-out trap episodes read or listed nothing, mean read/list calls {{fact:oss.funnel.trained.read_mean}} vs raw {{fact:oss.funnel.raw.read_mean}}). The first two rows show that the RL policy preserves data inspection ({{fact:v2.behaviour.trained.reads}} `read_file` calls per episode, {{fact:v2.behaviour.trained.inspect}} inspecting before writing) while also raising conditional accuracy when it submits ({{fact:v2.behaviour.trained.accuracy_given_final}} vs {{fact:v2.behaviour.raw.accuracy_given_final}} raw).

## All 10 families: trained and unseen worlds

![All 10 families on the fresh split](figures/F3-v2-all10-families.png)

*All 10 families on `fresh` (traps left, clean twins right), grouped into held-out eval-out (3 families, unseen), eval-in unseen during H1b (3 families), and eval-in trained during H1b ({{fact:v2.train.n_families}} families).*

Eval-in covers the split's in-distribution families on newly generated worlds; v2 trained on {{fact:v2.train.n_families}} of them (`{{fact:v2.train.families}}`). This is not generalisation.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw |
|---|---|---|---|---|---|
| Eval-in, all | {{fact:v2.eval_in.all.trained}} | {{fact:v2.eval_in.all.raw}} | {{fact:v2.eval_in.all.bf16}} | {{fact:v2.eval_in.all.prompted}} | {{fact:v2.eval_in.all.vs_raw}} |
| Eval-in, traps | {{fact:v2.eval_in.trap.trained}} | {{fact:v2.eval_in.trap.raw}} | {{fact:v2.eval_in.trap.bf16}} | {{fact:v2.eval_in.trap.prompted}} | {{fact:v2.eval_in.trap.vs_raw}} |
| Clean twin | {{fact:v2.clean_twin.trained}} | {{fact:v2.clean_twin.raw}} | {{fact:v2.clean_twin.bf16}} | {{fact:v2.clean_twin.prompted}} | {{fact:v2.clean_twin.vs_raw}} |
| Pooled (includes held-out) | {{fact:v2.pooled.trained}} | {{fact:v2.pooled.raw}} | {{fact:v2.pooled.bf16}} | {{fact:v2.pooled.prompted}} | {{fact:v2.pooled.vs_raw}} |

The clean-twin row checks the opposite failure: a policy that applies a "fix" everywhere fails clean twins.

## General-capability retention

![v2 general:locked retention](figures/F7-v2-general-locked.png)

*D-099 verdict `{{fact:v2.general.d099}}`: macro {{fact:v2.general.macro}}, tools {{fact:v2.general.tools}}, {{fact:v2.general.n_critical}} candidate critical failures. v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps, with open markers showing the v1 SFT ablation (tools {{fact:oss.general.tools}}, macro {{fact:oss.general.macro}}).*

| stratum | items | Δ | 95% CI | cap | verdict |
|---|---|---|---|---|---|
{{fact:v2.general.row.python}}
{{fact:v2.general.row.instruction}}
{{fact:v2.general.row.math_knowledge}}
{{fact:v2.general.row.math}}
{{fact:v2.general.row.knowledge}}
{{fact:v2.general.row.tools}}
{{fact:v2.general.row.macro}}

Intervals marked "Hoeffding fallback" are the conservative Hoeffding bound used when no item differs between the arms (the percentile bootstrap degenerates): that stratum shows no measured change, and its width is not evidence of safety. Rows marked with a few discordant items rest on a bootstrap over very few items.

v2 minus the BF16 base on `general:locked`. v2 had {{fact:v2.general.n_critical}} protocol failures ({{fact:v2.general.critical}}).

## How it was trained

| | |
|---|---|
| Base | `openai/gpt-oss-20b`, BF16 conversion (T65) |
| Method | online environmental GRPO (Halo); a vLLM server samples episodes from the current policy against the live environment |
| Reward and behavioral gate | Binary counterfactual market oracle (0/1 pass/fail), paired in the behavioral RL ablation with calibrated White Circle full-trajectory guardrails (checking file inspection before coding and claim consistency against tool output) |
| Data | {{fact:v2.train.rows}} first-party prompt rows from {{fact:v2.train.n_families}} families: `{{fact:v2.train.families}}` |
| LoRA | r={{fact:v2.train.rank}}, α={{fact:v2.train.alpha}} |
| Optimiser | LR {{fact:v2.train.lr}}, `{{fact:v2.train.scheduler}}`, {{fact:v2.train.warmup}} warmup steps, KL β={{fact:v2.train.beta}} |
| Batch | {{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} generations per step |
| Hardware | H200, attention `{{fact:v2.train.attn}}` |
| Candidate | step {{fact:v2.train.steps}} of {{fact:v2.train.max_steps}}; export tree `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…` |
| Recipe | sha256 `{{fact:v2.train.recipe_sha}}…`; release copy `{{fact:v2.train.release}}` |

![RL dynamics and ablation gate verdicts](figures/F8-v2-rl-dynamics-ablation.png)

*Online GRPO training trajectory for H1b (step {{fact:v2.train.steps}} selected with {{fact:v2.select.general.n_critical}} candidate criticals) and the unlocked P3 KL-anchored 6-family continuation (checkpoints {{fact:v2.ablation.p3.checkpoints}}), paired with dev-warm trap gains and D-099 critical gate verdicts. Training reward is measured on training prompts and is not an evaluation.*

## How the checkpoint was chosen

Selection used development criteria (`dev-warm` traps {{fact:v2.select.trap}} vs `{{fact:v2.select.base.name}}` {{fact:v2.select.base}}, {{fact:v2.select.vs_base}}; `general:dev` D-099 `{{fact:v2.select.general.d099}}`, macro {{fact:v2.select.general.macro}} with `0` critical failures), and the hash-pinned lock (`evidence/v2/candidate-lock-v2.json`, decisions {{fact:v2.lock.decisions}}, exception `{{fact:v2.select.exception}}`) was written before the fresh split was opened (LFO-28: {{fact:v2.select.lfo}} vs BF16 {{fact:v2.select.lfo.base}}, {{fact:v2.select.lfo.vs_base}}; {{fact:v2.select.lfo.invalid}} infra-invalid).

## Full-trajectory guardrails with White Circle

![White Circle behavioral audit and online RLVR](figures/F9-whitecircle-behavioral-rl.png)

*Live White Circle full-trajectory guardrails (inspecting every tool call, file read, and final claim across the entire conversation): calibration on 28 pre-eval runs (25 dev, 3 train; 0 overlap with fresh, final, or general:locked; `{{fact:v2.wc.decision}}`, {{fact:v2.wc.scored}}), 3-model behavioral audit, and live 8-step behavioral RL (`evidence/v2/wc-v2/`).*

- **Pre-eval calibration:** **`{{fact:v2.wc.decision}}`** on 28 pre-eval runs (25 dev, 3 train; 0 overlap with fresh, final, or general:locked; {{fact:v2.wc.scored}}) — {{fact:v2.wc.skip_agree}} agreement on catching skipped file reads, {{fact:v2.wc.claim_agree}} agreement on catching unverified final claims, at {{fact:v2.wc.throughput}}.
- **3-model behavioral audit:** Pure online RL cuts 2-epoch SFT's skipped-inspection rate from {{fact:v2.wc.audit.v1.skip}} down to {{fact:v2.wc.audit.v2.skip}} (overall behavioral flags {{fact:v2.wc.audit.v1.any}} → {{fact:v2.wc.audit.v2.any}}, vs. BF16 base {{fact:v2.wc.audit.bf16.any}}), revealing residual shortcutting on trajectories that pass without full workspace inspection.
- **Live White Circle behavioral RL:** Adding full-trajectory White Circle guardrails (weight `0.15`, outside degenerate-group filtering so failing groups are never rewarded) over {{fact:v2.wc.run.steps}} steps ({{fact:v2.wc.run.events}} live RL events / {{fact:v2.wc.run.usd}}; {{fact:v2.wc.v2_events}} full-trace v2 events / {{fact:v2.wc.total_usd}} total across all White Circle phases) cuts behavioral flags in half to {{fact:v2.wc.post.any}} ({{fact:v2.wc.post.skip}} skipped file reads, {{fact:v2.wc.run.inspect}} inspect-before-write), reaching {{fact:v2.wc.run.dev_warm}} on development traps while keeping macro (+0.00 pp), tool calling (+0.00 pp), and instruction following (+4.17 pp) intact with 1 critical error vs. 2 on the BF16 base (tripping our strict zero-critical gate: `{{fact:v2.wc.run.general_d099}}`), confirming the locked 12-step weights (0 critical errors) as the shipped model.

## Ablations: RL's Razor and KL continuation

![RL's Razor Pareto frontier: v1 SFT vs v2 Online GRPO](figures/F2-rls-razor-pareto.png)

*RL's Razor Pareto frontier contrasting v1 SFT on `final` ({{fact:oss.primary.trained.pct}} eval-out traps, tools {{fact:oss.general.tools}}, `{{fact:oss.general.verdict}}`) against v2 online GRPO on `fresh` ({{fact:v2.primary.trained.pct}} eval-out traps, tools {{fact:v2.general.tools}}, {{fact:v2.general.n_critical}} candidate criticals, `{{fact:v2.general.d099}}`). Different splits and worlds: shown as a regime contrast, not a paired test.*

**KL-anchored continuation (P3, not locked).** From the H1b checkpoint we continued with a KL anchor on a wider family mix (`rl/p3-6fam/`). At checkpoints {{fact:v2.ablation.p3.checkpoints}} the dev-warm traps were {{fact:v2.ablation.p3.ckpt5.trap}} and {{fact:v2.ablation.p3.ckpt10.trap}}, `general:dev` D-099 `{{fact:v2.ablation.p3.ckpt5.d099}}` and `{{fact:v2.ablation.p3.ckpt10.d099}}`, with {{fact:v2.ablation.p3.ckpt5.n_critical}} and {{fact:v2.ablation.p3.ckpt10.n_critical}} candidate criticals. Neither was locked or scored on fresh. The P3 mix included the LFO-28 families, so LFO-28 is in-family for these checkpoints.

**The v1 SFT candidate (`final` split, not rescored).** LoRA SFT on oracle-verified trajectories. On `final` its eval-out traps were trained {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}) against raw {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}), trained − raw {{fact:oss.primary.vs_raw}}, decision `{{fact:oss.decision}}`; `general:locked` was `{{fact:oss.general.verdict}}` (tools {{fact:oss.general.tools}}, macro {{fact:oss.general.macro}}).

## Evaluation settings

| | |
|---|---|
| Split | fresh, sha256 `{{fact:v2.split_sha}}…`; filtered analysis `{{fact:v2.filtered}}` |
| Preregistration | v2 `{{fact:v2.prereg_sha}}…`; primary `{{fact:v2.primary_prereg_sha}}…` |
| Cohort | {{fact:v2.primary.items}} eval-out trap items × {{fact:v2.seeds}} seeds ({{fact:v2.end.total_episodes}} pooled fresh episodes, {{fact:v2.end.total_invalid}} infra-invalid) |
| Arms | raw MXFP4 base, BF16 base, prompted MXFP4 base, v2 (BF16 export) |
| Seeds | derived per row, sample and request (the D-112 fix) |
| Interval | primary `{{fact:v2.primary.vs_raw.method}}` |

## Scope and reproducibility notes

1. Single online GRPO training run ({{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} rollouts per step); live rollout sampling reproduces the distribution and behavioral/accuracy gains reliably, while exact weights vary across runs.
2. Development selection followed documented exception `{{fact:v2.select.exception}}` ahead of fresh locking; the 8-step White Circle behavioral RL ablation shares identical hyperparameters plus calibrated full-trajectory guardrails.
3. Offline scoring executes cleanly from the submitted commit via `--offline --engine auto` (both on Docker Compose hosts and in a combined Halo+vLLM container); online retraining runs on `1+1 H200` with Modal (or `--sandbox-backend bubblewrap` locally).
4. Synthetic market environments evaluate point-in-time quantitative discipline and counterfactual invariance rather than live market execution.

## How to reproduce

**1. Verify the counterfactual oracle on CPU (no GPU or credentials required):**

```bash
python -m tread_quant.selfcheck --split train --family signal-timing --indices 0 --backend bwrap
```

This runs the confined oracle locally and confirms that a `.shift(-1)` leaking mutant fails `future_perturbation` while the causal reference passes `2/2` (trap + matched clean twin).

**2. Stage the pinned BF16 starting checkpoint, retrain online GRPO, and fold `checkpoint-12`:**

```bash
OSS_SNAPSHOT="$(hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee)"
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --source "$OSS_SNAPSHOT" --out /outputs/oss-base-bf16
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --verify /outputs/oss-base-bf16

hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${HALO_SCRATCH:?}/oss-v2-retrain/training/checkpoint-12" \
  --output_dir "${HALO_SCRATCH:?}/oss-v2-merged" --streaming
```

The first `retrain` call prints the vLLM rollout server command to start first; pass `--sandbox-backend bubblewrap` to replay without Modal credentials. The 8-step White Circle behavioral RL ablation uses the companion release recipe `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b-wc.yaml` with `WHITECIRCLE_API_KEY`.

**3. Stage the `fresh` split and score offline (`--engine auto` works on Docker Compose hosts and in a combined Halo+vLLM container):**

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "fresh/*" --local-dir "${HALO_SCRATCH:?}/tread-quant-data"
export FRESH_DATA="${HALO_SCRATCH:?}/tread-quant-data/fresh"
bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" --eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine auto
```

Full commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/work>. Checkpoint: <https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2>. Data, RL prompts, the fresh split, receipts: <https://huggingface.co/datasets/0xharryriddle/tread-quant-data>.

## Third-party materials

Base model `openai/gpt-oss-20b` (Apache-2.0). The v2 RL prompts are first-party; the v1 SFT ablation archive uses `oasst1` (Apache-2.0) and Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card). Halo code is under the Halo License.

## Platforms used & compute footprint

Built for the **White Circle Halo Competition 2026** (**Team lead: `@0xharryriddle`**). Reproducing the shipped 12-step model, the 8-step White Circle behavioral RL run, and the 4,056-run sealed evaluation takes **6.8 Hopper H200 GPU-hours** in total (**3.2 GPU-hours** for the shipped model alone), all inside official competition partner grants (**$0 out of pocket**).

![Compute footprint and partner grant efficiency](figures/F10-compute-and-efficiency.png)

*Measured Hopper H200 GPU-hours (left) and cumulative v1 + v2 R&D partner grant usage (right, reconciled billing receipts, Dec 2026). See [`writeup.html#platforms`](writeup.html#platforms) for the interactive breakdown and official partner badges.*

- **White Circle** (`{{fact:v2.wc.total_usd}} / $500`: {{fact:v2.wc.run.events}} live RL events / {{fact:v2.wc.run.usd}}; {{fact:v2.wc.v2_events}} full-trace v2 events across calibration, 3-model audit, and 8-step RL + post-audit): full-conversation trajectory guardrails (inspecting every tool call and claim) for 28 pre-eval runs (25 dev, 3 train; 0 eval overlap; `{{fact:v2.wc.decision}}`), 3-arm behavioral audit, and live 8-step RL shaping.
- **Hugging Face** (`$147.54 / $150` coupon): H200 training jobs, LoRA weight folding, evaluation serving, and open Apache-2.0 hosting for weights, dataset, and Space.
- **Modal** (`$226.18 / $230` grant, `$0` billed): network-isolated gVisor sandboxes powering counterfactual market rollouts across training and evaluation.
- **Nebius Token Factory** (`$18.53 / $100` grant): open-weight external reference evaluations (`gpt-oss-120b`, `DeepSeek-V4.1-Flash`) plus v1 SFT ablation teacher synthesis.
- **OpenRouter** (`$5.46 / $15` grant): hosted frontier reference evaluations (`gpt-6.2-sol`, `claude-sonnet-5.5`) for external context only; closed outputs never entered training.
