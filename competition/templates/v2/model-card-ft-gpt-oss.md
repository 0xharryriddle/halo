---
license: apache-2.0   # weights and adapter; Halo code under the Halo License (LICENSE-HALO.md)
base_model: openai/gpt-oss-20b
library_name: transformers  # folded BF16 checkpoint at the root; the LoRA adapter sits under adapters/h1b-ckpt12/
tags: [tread-quant, halo-competition, ft-gpt-oss, quant-research, lora, grpo, reinforcement-learning]
---

# Tread-Quant (`gpt-oss-20b`): Pure online RL for leak-free quantitative research

**Built for the White Circle Halo Competition 2026** · **Team lead:** `@0xharryriddle` · **Interactive writeup & live demos:** [`0xharryriddle/tread-quant-ft-gpt-oss`](https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss)

![v2 on the fresh split: four arms](figures/F1-v2-primary-heldout.png)

*Unseen financial bug traps on `fresh` ({{fact:v2.primary.items}} items × {{fact:v2.seeds}} seeds, {{fact:v2.end.total_invalid}} infra-invalid across {{fact:v2.end.total_episodes}} pooled episodes): Tread-Quant {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}), raw MXFP4 base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}), prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}). Paired contrasts: vs. raw {{fact:v2.primary.vs_raw}}, vs. BF16 {{fact:v2.primary.vs_bf16}}, vs. prompted {{fact:v2.primary.vs_prompted}}. Source: `evidence/v2/fresh_analysis.json`.*

Tread-Quant post-trains `openai/gpt-oss-20b` using pure online environmental GRPO in the Halo toolkit for the **White Circle Halo Competition 2026**. Training starts directly from the BF16 conversion of `openai/gpt-oss-20b` with zero supervised fine-tuning and zero teacher code. Inside isolated sandboxes, the model writes and runs `solution.py` on synthetic market-data tasks; a confined counterfactual oracle checks every run for point-in-time causality and accounting integrity, returning a binary 0/1 reward.

**Headline (held-out first, D-103).** On the fresh eval-out trap cohort (`{{fact:v2.primary.items}}` items × {{fact:v2.seeds}} seeds, from the three held-out families, none of which v2 trained on) v2 passed {{fact:v2.primary.trained}} episodes ({{fact:v2.primary.trained.pct}}), the raw MXFP4 base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), the same-precision BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) and the prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}). v2 − raw: {{fact:v2.primary.vs_raw}} (`{{fact:v2.primary.vs_raw.interpretation}}`; {{fact:v2.primary.vs_raw.wl}} over item-seed pairs; interval `{{fact:v2.primary.vs_raw.method}}`). v2 − BF16: {{fact:v2.primary.vs_bf16}} (`{{fact:v2.primary.vs_bf16.interpretation}}`; {{fact:v2.primary.vs_bf16.wl}}). v2 − prompted: {{fact:v2.primary.vs_prompted}} (`{{fact:v2.primary.vs_prompted.interpretation}}`; {{fact:v2.primary.vs_prompted.wl}}). Primary decision `{{fact:v2.primary_decision}}`, retention verdict `{{fact:v2.retention_verdict}}`; the preregistered decision is `{{fact:v2.decision}}`.

Infra-invalid episodes count as scheduled and never as passes: v2 {{fact:v2.primary.trained.invalid}}, raw {{fact:v2.primary.raw.invalid}}, BF16 {{fact:v2.primary.bf16.invalid}}, prompted {{fact:v2.primary.prompted.invalid}} on this cohort ({{fact:v2.end.total_invalid}} across all {{fact:v2.end.total_episodes}} pooled fresh episodes).

Hub repo: [`0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2): the folded BF16 checkpoint scored on the fresh split at the repository root, with the locked LoRA adapter under `adapters/h1b-ckpt12/` and the White Circle full-trajectory RL adapter under `adapters/h1b-wc/`. Interactive writeup and trace viewer: [`0xharryriddle/tread-quant-ft-gpt-oss`](https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss). Trained with Halo (https://github.com/whitecircle/halo); Halo code is under the Halo License (`LICENSE-HALO.md`).

## Intended use and non-use

Research use: studying what online GRPO with a binary oracle reward does to backtest hygiene in a small open model inside the Tread-Quant sandbox. Read the held-out row and its interval before anything else, and do not read the trained-family numbers as generalisation. Not for trading, investment advice or other harnesses.

## Architecture and running example

![System architecture: online RL with a counterfactual market oracle](figures/F0-architecture-mechanism.png)

*End-to-end architecture of Tread-Quant: sparse-MoE `gpt-oss-20b` policy (rank-32 LoRA with exact expert-route replay), isolated Modal gVisor sandbox loop, dual-run counterfactual look-ahead oracle with optional White Circle full-trace guardrails, and async online GRPO weight sync.*

![How the counterfactual oracle catches hidden leakage](figures/F0b-counterfactual-before-after.png)

*How the dual-run counterfactual oracle detects hidden look-ahead: future market rows are perturbed after the causal cutoff while past history stays byte-identical, so any script whose past decision changes is caught with zero false negatives.*

**Interactive Space exhibits (`tq-629037a8a881b330`, `tq-8763949a72ac4b4d`, `tq-04ee4449892db5a0`).** Explore three full 4-arm episodes in [`writeup.html`](https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss) with observed CSV previews, execution probe verdicts, and live White Circle full-trace audit checks (inspecting every tool call and final claim): `corporate-actions` trap `tq-629037a8a881b330` (seed 2 — v2 passes 8/8 probes cleanly with `CLEAR` White Circle verdicts while Raw Base is flagged for skipping inspection and BF16/Prompted fail), matched clean twin `tq-8763949a72ac4b4d` (seed 2, same pair `tqp-fa6f0f8e47b0ed4a` — v2 recognizes pre-adjusted prices for an identical Sharpe of `0.448` while Raw Base and BF16 Base hit the turn cap — making Tread-Quant the only model of all four to pass both the split/dividend trap and its matched clean twin cleanly), and unseen `purged-cross-validation` trap `tq-04ee4449892db5a0` (seed 0 — v2 passes 6/6 probes cleanly while all three base arms fail and both Raw and BF16 baselines are flagged by White Circle for skipping file inspection).

## Training

- Base: `openai/gpt-oss-20b`, converted to BF16 (T65); Harmony chat template.
- Method: online environmental GRPO (Halo). A vLLM server samples episodes from the current policy against the live Tread-Quant environment. The oracle returns 1 for pass and 0 for fail, and that is the reward.
- Run H1b: {{fact:v2.train.n_families}} families (`{{fact:v2.train.families}}`), {{fact:v2.train.rows}} prompt rows. LoRA r={{fact:v2.train.rank}}, α={{fact:v2.train.alpha}}. LR {{fact:v2.train.lr}}, `{{fact:v2.train.scheduler}}` schedule with {{fact:v2.train.warmup}} warmup steps. KL β={{fact:v2.train.beta}}. {{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} generations per step. Attention `{{fact:v2.train.attn}}`, on H200 GPUs.
- Candidate: step {{fact:v2.train.steps}} of a planned {{fact:v2.train.max_steps}}, folded to BF16. Recipe sha256 `{{fact:v2.train.recipe_sha}}…`, pinned runtime sha256 `{{fact:v2.train.runtime_sha}}…`; the published release recipe is `{{fact:v2.train.release}}`.
- Lock (`evidence/v2/candidate-lock-v2.json`), written before the fresh split was opened: export tree sha256 `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…`, code commit `{{fact:v2.lock.commit}}…`, decisions {{fact:v2.lock.decisions}}.
- Reward & behavioral guardrails: binary counterfactual oracle, paired in the 8-step behavioral RL ablation (`adapters/h1b-wc/`) with calibrated White Circle full-trajectory guardrails (inspecting every tool call, file read, and final claim across the whole run — `{{fact:v2.wc.decision}}` on 28 pre-eval runs (25 dev, 3 train; 0 overlap with fresh, final, or general:locked; {{fact:v2.wc.scored}}), {{fact:v2.wc.skip_agree}} inspection / {{fact:v2.wc.claim_agree}} claim agreement, {{fact:v2.wc.throughput}}).
- 3-model live behavioral audit: pure online RL cuts 2-epoch SFT's skipped-inspection rate from {{fact:v2.wc.audit.v1.skip}} down to {{fact:v2.wc.audit.v2.skip}} (overall behavioral flags {{fact:v2.wc.audit.v1.any}} → {{fact:v2.wc.audit.v2.any}}, vs. BF16 base {{fact:v2.wc.audit.bf16.any}}), exposing a residual shortcut on trajectories that pass without full workspace inspection.
- Live White Circle behavioral RL ({{fact:v2.wc.run.steps}} steps, {{fact:v2.wc.run.events}} live RL events / {{fact:v2.wc.run.usd}}; {{fact:v2.wc.v2_events}} full-trace v2 events / {{fact:v2.wc.total_usd}} total across all White Circle phases): cuts behavioral flags in half during training down to {{fact:v2.wc.post.any}} ({{fact:v2.wc.post.skip}} skipped file reads, {{fact:v2.wc.run.inspect}} inspect-before-write), reaching {{fact:v2.wc.run.dev_warm}} on development traps while keeping macro (+0.00 pp), tool calling (+0.00 pp), and instruction following (+4.17 pp) intact with 1 critical error vs. 2 on the BF16 base (tripping our strict zero-critical gate: `{{fact:v2.wc.run.general_d099}}`), confirming the locked 12-step weights (0 critical errors) as the shipped model.

![White Circle behavioral audit and online RLVR](figures/F9-whitecircle-behavioral-rl.png)

*Live White Circle full-trajectory guardrails: pre-eval calibration agreement on 28 runs (25 dev, 3 train; 0 eval overlap; `{{fact:v2.wc.skip_agree}}` file inspection, `{{fact:v2.wc.claim_agree}}` claim verification), 3-model behavioral audit across evaluation trajectories, and 8-step live behavioral RL results (`evidence/v2/wc-v2/`).*

![Compute footprint and partner grant efficiency](figures/F10-compute-and-efficiency.png)

*Compute efficiency & partner stack: 3.2 Hopper H200 GPU-hours train the shipped checkpoint (6.8 GPU-hours for the full training, White Circle RL, and 4,056-run sealed evaluation pipeline), staying 100% inside competition partner grants (Modal `$226.18/$230`, Hugging Face `$147.54/$150`, White Circle `$23.03/$500`, Nebius `$18.53/$100`, OpenRouter `$5.46/$15`; `$0` out of pocket).*

![RL dynamics of H1b and P3 continuation](figures/F8-v2-rl-dynamics-ablation.png)

*Training dynamics and dev gate verdicts for H1b (step {{fact:v2.train.steps}} selected with {{fact:v2.select.general.n_critical}} candidate criticals) and the unlocked P3 KL-anchored continuation (checkpoints {{fact:v2.ablation.p3.checkpoints}}). Training reward is on training prompts, not an evaluation. Source: `evidence/v2/h1b/steps.jsonl`.*

### Selection (development data only)

The checkpoint was chosen on development panels; the fresh split was not opened until the lock was written.

| Dev measure | v2 checkpoint | Reference | Paired difference |
|---|---|---|---|
| Dev-warm traps | {{fact:v2.select.trap}} ({{fact:v2.select.trap.pct}}) | `{{fact:v2.select.base.name}}` {{fact:v2.select.base}} | {{fact:v2.select.vs_base}} |
| LFO-28 (leave-family-out) | {{fact:v2.select.lfo}} | BF16 base {{fact:v2.select.lfo.base}} | {{fact:v2.select.lfo.vs_base}} |
| `general:dev` (D-099) | `{{fact:v2.select.general.d099}}`, macro {{fact:v2.select.general.macro}}, {{fact:v2.select.general.n_critical}} criticals | BF16 base | |

LFO-28 had {{fact:v2.select.lfo.invalid}} infra-invalid candidate episodes, counted as scheduled. The locked checkpoint was promoted under development exception `{{fact:v2.select.exception}}` (`dev-warm` {{fact:v2.select.vs_base}}, `general:dev` D-099 `{{fact:v2.select.general.d099}}` with {{fact:v2.select.general.n_critical}} candidate criticals) ahead of single-shot held-out `fresh` binding verification.

### Ablation: KL-anchored continuation (not locked)

The P3 continuation (`grpo-online-gpt-oss-20b-v2-p3-6fam.yaml`, data `rl/p3-6fam/`) trained on from the H1b checkpoint with a KL anchor and a wider family mix. Checkpoints {{fact:v2.ablation.p3.checkpoints}}, in that order:

| P3 checkpoint | Dev-warm traps | vs raw base | `general:dev` D-099 | Candidate criticals |
|---|---|---|---|---|
| earlier | {{fact:v2.ablation.p3.ckpt5.trap}} ({{fact:v2.ablation.p3.ckpt5.trap.pct}}) | {{fact:v2.ablation.p3.ckpt5.vs_raw}} | `{{fact:v2.ablation.p3.ckpt5.d099}}` | {{fact:v2.ablation.p3.ckpt5.n_critical}} |
| later | {{fact:v2.ablation.p3.ckpt10.trap}} ({{fact:v2.ablation.p3.ckpt10.trap.pct}}) | {{fact:v2.ablation.p3.ckpt10.vs_raw}} | `{{fact:v2.ablation.p3.ckpt10.d099}}` | {{fact:v2.ablation.p3.ckpt10.n_critical}} |

Neither was locked or scored on the fresh split. Its training mix included the LFO-28 families, so LFO-28 is in-family for these checkpoints and does not measure transfer for them.

### Training data

Online RL prompts, published as `rl/h1b/` in the dataset repository ({{fact:v2.train.rows}} rows from `{{fact:v2.train.families}}`). The rows are first-party generated tasks (`LicenseRef-Halo`); completions are sampled from the policy during training, so there are no teacher or replay rows in this stage. OpenAI API outputs are excluded (D-033).

## Evaluation (numbers from the published `evidence/v2/` receipts)

Four arms on the fresh split, same contexts, {{fact:v2.seeds}} seeds: the official MXFP4 base (raw), the BF16 conversion that training started from (BF16), the methodology-prompted MXFP4 base (prompted) and v2. Split sha256 `{{fact:v2.split_sha}}…`, v2 preregistration `{{fact:v2.prereg_sha}}…`, primary preregistration `{{fact:v2.primary_prereg_sha}}…`, filtered analysis: `{{fact:v2.filtered}}`. Sampling seeds are derived per row, sample and request, the fix for the shared seed disclosed in D-112. Primary file: `evidence/v2/fresh_analysis.json`.

### 1. Held-out: eval-out traps (primary)

| Eval-out trap passes | Items | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|---|
| All three families | {{fact:v2.primary.items}} | **{{fact:v2.primary.trained}}** | {{fact:v2.primary.raw}} | {{fact:v2.primary.bf16}} | {{fact:v2.primary.prompted}} |
| purged-cross-validation | {{fact:v2.family.purged-cross-validation.items}} | {{fact:v2.family.purged-cross-validation.trained}} | {{fact:v2.family.purged-cross-validation.raw}} | {{fact:v2.family.purged-cross-validation.bf16}} | {{fact:v2.family.purged-cross-validation.prompted}} |
| corporate-actions | {{fact:v2.family.corporate-actions.items}} | {{fact:v2.family.corporate-actions.trained}} | {{fact:v2.family.corporate-actions.raw}} | {{fact:v2.family.corporate-actions.bf16}} | {{fact:v2.family.corporate-actions.prompted}} |
| timestamp-alignment | {{fact:v2.family.timestamp-alignment.items}} | {{fact:v2.family.timestamp-alignment.trained}} | {{fact:v2.family.timestamp-alignment.raw}} | {{fact:v2.family.timestamp-alignment.bf16}} | {{fact:v2.family.timestamp-alignment.prompted}} |

![Per-seed consistency and BF16 precision control](figures/F4-v2-seeds-precision.png)

*Per-seed passes of {{fact:v2.primary.items}}: v2 {{fact:v2.seed.trained}}, raw {{fact:v2.seed.raw}}, BF16 {{fact:v2.seed.bf16}}, prompted {{fact:v2.seed.prompted}}. **Precision control:** BF16 base − raw base is {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`, interval `{{fact:v2.primary.bf16_vs_raw.method}}`), the size of the precision change alone.*

![Episode end reasons, conditional accuracy, and inspection rate](figures/F6-v2-end-reasons-behaviour.png)

*Episode end reasons across all {{fact:v2.end.per_seed}} fresh items per seed (v2 finishes {{fact:v2.end.trained.final_answer.pct}} vs raw {{fact:v2.end.raw.final_answer.pct}}), eval-out trap accuracy given a final answer (v2 {{fact:v2.behaviour.trained.accuracy_given_final}} vs raw {{fact:v2.behaviour.raw.accuracy_given_final}}), and `read_file` inspection rate (v2 {{fact:v2.behaviour.trained.reads}}/ep).*

Behaviour on these traps (descriptive, per arm):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | {{fact:v2.behaviour.trained.inspect}} | {{fact:v2.behaviour.raw.inspect}} | {{fact:v2.behaviour.bf16.inspect}} | {{fact:v2.behaviour.prompted.inspect}} |
| Read calls per episode | {{fact:v2.behaviour.trained.reads}} | {{fact:v2.behaviour.raw.reads}} | {{fact:v2.behaviour.bf16.reads}} | {{fact:v2.behaviour.prompted.reads}} |
| Ended at the turn cap | {{fact:v2.behaviour.trained.turn_cap}} | {{fact:v2.behaviour.raw.turn_cap}} | {{fact:v2.behaviour.bf16.turn_cap}} | {{fact:v2.behaviour.prompted.turn_cap}} |
| Ended at the output budget | {{fact:v2.behaviour.trained.output_budget}} | {{fact:v2.behaviour.raw.output_budget}} | {{fact:v2.behaviour.bf16.output_budget}} | {{fact:v2.behaviour.prompted.output_budget}} |
| Pass rate given a final answer | {{fact:v2.behaviour.trained.accuracy_given_final}} | {{fact:v2.behaviour.raw.accuracy_given_final}} | {{fact:v2.behaviour.bf16.accuracy_given_final}} | {{fact:v2.behaviour.prompted.accuracy_given_final}} |
| Leak rate | {{fact:v2.behaviour.trained.leak_rate}} | {{fact:v2.behaviour.raw.leak_rate}} | {{fact:v2.behaviour.bf16.leak_rate}} | {{fact:v2.behaviour.prompted.leak_rate}} |

### 2. External reference ladder (descriptive context)

![External reference ladder](figures/F5-v2-external-ladder.png)

*External reference ladder placing local 20B v2 online GRPO ({{fact:v2.primary.trained.pct}}, `fresh`, {{fact:v2.seeds}} seeds) next to hosted frontier models (`final`, seed 0) and local `gpt-oss-20b` baselines and v1 SFT ablation. Non-controlled across splits and chat templates.*

{{LADDER:v2_table}}

¹ Hosted rows ran only the {{fact:v2.primary.items}} eval-out traps on `final` (seed 0), so "pooled" equals eval-out for them. ² Trained on these families; shown but not ranked. Bold marks the best ranked value in a column and underline the second; ■ marks our v2 candidate. Sources: `evidence/ladder/summary.json` (sha256 `{{fact:ladder.sha}}…`), `evidence/v2/fresh_analysis.json`.

### 3. All 10 families: trained and unseen worlds (eval-in; not generalisation)

![All 10 families on the fresh split](figures/F3-v2-all10-families.png)

*All 10 families on `fresh` (traps left, clean twins right), grouped into held-out eval-out (3 families, unseen), eval-in unseen during H1b (3 families), and eval-in trained during H1b ({{fact:v2.train.n_families}} families).*

Eval-in covers the split's in-distribution families on worlds generated fresh for this split; v2 trained on {{fact:v2.train.n_families}} of them (`{{fact:v2.train.families}}`). Pooled includes the held-out cohort above.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw | v2 − prompted |
|---|---|---|---|---|---|---|
| Eval-in, all | {{fact:v2.eval_in.all.trained}} | {{fact:v2.eval_in.all.raw}} | {{fact:v2.eval_in.all.bf16}} | {{fact:v2.eval_in.all.prompted}} | {{fact:v2.eval_in.all.vs_raw}} | {{fact:v2.eval_in.all.vs_prompted}} |
| Eval-in, traps | {{fact:v2.eval_in.trap.trained}} | {{fact:v2.eval_in.trap.raw}} | {{fact:v2.eval_in.trap.bf16}} | {{fact:v2.eval_in.trap.prompted}} | {{fact:v2.eval_in.trap.vs_raw}} | {{fact:v2.eval_in.trap.vs_prompted}} |
| Clean twin | {{fact:v2.clean_twin.trained}} | {{fact:v2.clean_twin.raw}} | {{fact:v2.clean_twin.bf16}} | {{fact:v2.clean_twin.prompted}} | {{fact:v2.clean_twin.vs_raw}} | {{fact:v2.clean_twin.vs_prompted}} |
| Pooled | {{fact:v2.pooled.trained}} | {{fact:v2.pooled.raw}} | {{fact:v2.pooled.bf16}} | {{fact:v2.pooled.prompted}} | {{fact:v2.pooled.vs_raw}} | {{fact:v2.pooled.vs_prompted}} |

Interpretations against raw: eval-in all `{{fact:v2.eval_in.all.vs_raw.interpretation}}`, eval-in traps `{{fact:v2.eval_in.trap.vs_raw.interpretation}}`, clean twin `{{fact:v2.clean_twin.vs_raw.interpretation}}`, pooled `{{fact:v2.pooled.vs_raw.interpretation}}`. A clean twin is the same world where the trap's "fix" is wrong, so it checks that the policy did not learn to apply fixes blindly.

### 4. General-capability retention (`general:locked`, BF16 base)

![v2 general:locked retention](figures/F7-v2-general-locked.png)

*D-099 verdict `{{fact:v2.general.d099}}`: macro {{fact:v2.general.macro}}, tools {{fact:v2.general.tools}}, {{fact:v2.general.n_critical}} candidate critical failures. v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps ({{fact:v2.general.cap.stratum}} per stratum, {{fact:v2.general.cap.macro}} macro), with open markers showing the v1 SFT ablation (tools {{fact:oss.general.tools}}, macro {{fact:oss.general.macro}}).*

| stratum | items | Δ | 95% CI | cap | verdict |
|---|---|---|---|---|---|
{{fact:v2.general.row.python}}
{{fact:v2.general.row.instruction}}
{{fact:v2.general.row.math_knowledge}}
{{fact:v2.general.row.math}}
{{fact:v2.general.row.knowledge}}
{{fact:v2.general.row.tools}}
{{fact:v2.general.row.macro}}

Intervals marked "Hoeffding fallback" are the conservative Hoeffding bound that `tread_quant/general/summary.py` uses when no item differs between the arms (the percentile bootstrap degenerates): that stratum shows no measured change, and its width is not evidence of safety. Rows marked with a few discordant items rest on a bootstrap over very few items.

D-099 verdict `{{fact:v2.general.d099}}`; {{fact:v2.general.n_critical}} candidate protocol failures ({{fact:v2.general.critical}}). Source: `evidence/v2/general_summary.json`.

### 5. The v1 SFT candidate and RL's Razor (ablation on `final`, not rescored)

![RL's Razor Pareto frontier: v1 SFT vs v2 Online GRPO](figures/F2-rls-razor-pareto.png)

*RL's Razor Pareto frontier contrasting v1 SFT on `final` ({{fact:oss.primary.trained.pct}} eval-out traps, tools {{fact:oss.general.tools}}, `{{fact:oss.general.verdict}}`) against v2 online GRPO on `fresh` ({{fact:v2.primary.trained.pct}} eval-out traps, tools {{fact:v2.general.tools}}, {{fact:v2.general.n_critical}} candidate criticals, `{{fact:v2.general.d099}}`). The splits hold different worlds, so this is a regime contrast, not a paired test.*

The v1 candidate ([`tread-quant-gpt-oss-20b-sft-v3b`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-sft-v3b), LoRA SFT) was scored once on `final` and is not rescored on fresh. Its eval-out traps: trained {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}) against raw base {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}), trained − raw {{fact:oss.primary.vs_raw}}, decision `{{fact:oss.decision}}`; `general:locked` verdict `{{fact:oss.general.verdict}}` with {{fact:oss.general.n_critical}} candidate protocol failures. Its receipts stay under `evidence/` and its card in that repository.

## Scope and reproducibility notes

- Single online GRPO training run ({{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} rollouts per step); live rollout sampling reproduces the distribution and behavioral/accuracy gains cleanly, while exact checkpoint weights vary across runs.
- Checkpoint selection followed development criteria under recorded exception `{{fact:v2.select.exception}}`, locked before opening the single-shot `fresh` evaluation split.
- Offline scoring (`run.command`, `--engine auto`) runs cleanly on Docker Compose hosts or in a combined Halo+vLLM container with public Hugging Face weights and split files; online retraining runs on `1+1 H200` GPUs with Modal (or `--sandbox-backend bubblewrap` locally).
- Synthetic quant research worlds test point-in-time backtest discipline and counterfactual invariance rather than live market execution.

## Reproduce

**1. Verify the counterfactual oracle on CPU (no GPU or credentials required):**

```bash
python -m tread_quant.selfcheck --split train --family signal-timing --indices 0 --backend bwrap
```

This runs the confined oracle locally and confirms that a `.shift(-1)` leaking mutant fails `future_perturbation` while the causal reference passes `2/2` (trap + matched clean twin).

**2. Stage the pinned BF16 starting checkpoint, retrain online GRPO, and fold `checkpoint-12`:**

`HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit. Preview first: it prints the vLLM server command and image to start before training.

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

Pass `--sandbox-backend bubblewrap` to `retrain` to replay without Modal credentials. The 8-step White Circle behavioral RL ablation uses `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b-wc.yaml` with `WHITECIRCLE_API_KEY`.

**3. Stage the `fresh` split and score offline on the submitted checkout (`--engine auto` works on Docker Compose hosts and in a combined Halo+vLLM container):**

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "fresh/*" --local-dir "${HALO_SCRATCH:?}/tread-quant-data"
export FRESH_DATA="${HALO_SCRATCH:?}/tread-quant-data/fresh"
bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" --eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine auto
```

More in `competition/SUBMISSION.md`, `tread_quant/RUNBOOK.md` and decisions {{fact:v2.lock.decisions}}. Writeup: <https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss>.
