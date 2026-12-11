---
title: Tread-Quant (gpt-oss-20b)
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# Tread-Quant on gpt-oss-20b: online GRPO with an oracle reward, scored on worlds it had never seen

*On the preregistered held-out cohort of the fresh split, v2 passed {{fact:v2.primary.trained.pct}} of trap episodes against {{fact:v2.primary.raw.pct}} for the raw base (v2 − raw {{fact:v2.primary.vs_raw}}, `{{fact:v2.primary.vs_raw.interpretation}}`). The preregistered decision is `{{fact:v2.decision}}`.*

Team lead: @0xharryriddle

We trained `openai/gpt-oss-20b` online with GRPO in the Halo toolkit. The policy writes and runs `solution.py` in a sandbox, a confined executable oracle grades the episode, and its pass/fail is the only reward. The locked run, H1b, trained on {{fact:v2.train.rows}} prompts from {{fact:v2.train.n_families}} families and was frozen at step {{fact:v2.train.steps}}, chosen on development data only. It was then scored once on a `fresh` split against three bases: the official MXFP4 checkpoint (raw), the BF16 conversion training started from, and the methodology-prompted MXFP4 base. Our earlier SFT candidate stays as an ablation on the `final` split.

![v2 on the fresh split: four arms](figures/F1-v2-fresh-4arm.png)

*Fresh eval-out trap passes: v2 {{fact:v2.primary.trained}}, raw base {{fact:v2.primary.raw}}, BF16 base {{fact:v2.primary.bf16}}, prompted base {{fact:v2.primary.prompted}}.* Left: the primary cohort with paired contrasts. Right: trained families on new worlds and clean twins, secondary. Source: `evidence/v2/fresh_analysis.json`.

## Result in four lines

- **Held-out.** v2 {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}) against raw base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) and prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}). v2 minus raw {{fact:v2.primary.vs_raw}} (`{{fact:v2.primary.vs_raw.interpretation}}`); v2 minus prompted {{fact:v2.primary.vs_prompted}} (`{{fact:v2.primary.vs_prompted.interpretation}}`).
- **Trained families, new worlds.** Eval-in, all items: v2 {{fact:v2.eval_in.all.trained}} ({{fact:v2.eval_in.all.trained.pct}}) against {{fact:v2.eval_in.all.raw}} raw. Eval-in holds the split's in-distribution families, {{fact:v2.train.n_families}} of which v2 trained on (other worlds); this is not generalisation.
- **Retention.** `general:locked` D-099 verdict `{{fact:v2.general.d099}}`: macro {{fact:v2.general.macro}}, tools {{fact:v2.general.tools}} against caps of {{fact:v2.general.cap.macro}} and {{fact:v2.general.cap.stratum}}; {{fact:v2.general.n_critical}} candidate critical failures.
- **Selection.** The development gate returned `{{fact:v2.select.verdict}}`; the checkpoint was locked under the recorded exception `{{fact:v2.select.exception}}` before the fresh split was opened.

## What the oracle checks

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded, in training or in evaluation. The three held-out families are purged cross-validation, corporate actions and timestamp alignment; v2 trained on none of them.

## The held-out result

| Eval-out trap passes | Items | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|---|
| All three families | {{fact:v2.primary.items}} | **{{fact:v2.primary.trained}}** | {{fact:v2.primary.raw}} | {{fact:v2.primary.bf16}} | {{fact:v2.primary.prompted}} |
| purged-cross-validation | {{fact:v2.family.purged-cross-validation.items}} | {{fact:v2.family.purged-cross-validation.trained}} | {{fact:v2.family.purged-cross-validation.raw}} | {{fact:v2.family.purged-cross-validation.bf16}} | {{fact:v2.family.purged-cross-validation.prompted}} |
| corporate-actions | {{fact:v2.family.corporate-actions.items}} | {{fact:v2.family.corporate-actions.trained}} | {{fact:v2.family.corporate-actions.raw}} | {{fact:v2.family.corporate-actions.bf16}} | {{fact:v2.family.corporate-actions.prompted}} |
| timestamp-alignment | {{fact:v2.family.timestamp-alignment.items}} | {{fact:v2.family.timestamp-alignment.trained}} | {{fact:v2.family.timestamp-alignment.raw}} | {{fact:v2.family.timestamp-alignment.bf16}} | {{fact:v2.family.timestamp-alignment.prompted}} |

Passes count over items × {{fact:v2.seeds}} seeds. Over item-seed pairs against the raw base: {{fact:v2.primary.vs_raw.wl}} (interval `{{fact:v2.primary.vs_raw.method}}`); against the prompted base: {{fact:v2.primary.vs_prompted.wl}}. Infra-invalid episodes count as scheduled and never as passes (v2 {{fact:v2.primary.trained.invalid}}, raw {{fact:v2.primary.raw.invalid}}, BF16 {{fact:v2.primary.bf16.invalid}}, prompted {{fact:v2.primary.prompted.invalid}}). Primary decision `{{fact:v2.primary_decision}}`, retention verdict `{{fact:v2.retention_verdict}}`, overall `{{fact:v2.decision}}`.

## Is it noise or precision?

**Seeds.** Per seed, v2 passed {{fact:v2.seed.trained}}, the raw base {{fact:v2.seed.raw}}, the BF16 base {{fact:v2.seed.bf16}} and the prompted base {{fact:v2.seed.prompted}} (of {{fact:v2.primary.items}}). Sampling seeds are derived per row, sample and request, the fix for the shared seed of our earlier final (D-112). This is evaluation-seed variation only: there is one training run.

**Precision.** v2 is a BF16 export, the raw base the official MXFP4 checkpoint. The BF16 base is the same-precision reference, and BF16 − raw is {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`, interval `{{fact:v2.primary.bf16_vs_raw.method}}`): the size of the precision change by itself.

## What changed in behaviour

On the eval-out traps, per arm (descriptive):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | {{fact:v2.behaviour.trained.inspect}} | {{fact:v2.behaviour.raw.inspect}} | {{fact:v2.behaviour.bf16.inspect}} | {{fact:v2.behaviour.prompted.inspect}} |
| Read calls per episode | {{fact:v2.behaviour.trained.reads}} | {{fact:v2.behaviour.raw.reads}} | {{fact:v2.behaviour.bf16.reads}} | {{fact:v2.behaviour.prompted.reads}} |
| Ended at the turn cap | {{fact:v2.behaviour.trained.turn_cap}} | {{fact:v2.behaviour.raw.turn_cap}} | {{fact:v2.behaviour.bf16.turn_cap}} | {{fact:v2.behaviour.prompted.turn_cap}} |
| Ended at the output budget | {{fact:v2.behaviour.trained.output_budget}} | {{fact:v2.behaviour.raw.output_budget}} | {{fact:v2.behaviour.bf16.output_budget}} | {{fact:v2.behaviour.prompted.output_budget}} |
| Pass rate given a final answer | {{fact:v2.behaviour.trained.accuracy_given_final}} | {{fact:v2.behaviour.raw.accuracy_given_final}} | {{fact:v2.behaviour.bf16.accuracy_given_final}} | {{fact:v2.behaviour.prompted.accuracy_given_final}} |
| Leak rate | {{fact:v2.behaviour.trained.leak_rate}} | {{fact:v2.behaviour.raw.leak_rate}} | {{fact:v2.behaviour.bf16.leak_rate}} | {{fact:v2.behaviour.prompted.leak_rate}} |

Our SFT candidate's failure was submitting without reading the data. The first two rows show whether the RL policy reads before it writes; they describe behaviour and do not by themselves explain the pass rates.

## Trained families, new worlds

Eval-in covers the split's in-distribution families on newly generated worlds; v2 trained on {{fact:v2.train.n_families}} of them (`{{fact:v2.train.families}}`). This is not generalisation.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw |
|---|---|---|---|---|---|
| Eval-in, all | {{fact:v2.eval_in.all.trained}} | {{fact:v2.eval_in.all.raw}} | {{fact:v2.eval_in.all.bf16}} | {{fact:v2.eval_in.all.prompted}} | {{fact:v2.eval_in.all.vs_raw}} |
| Eval-in, traps | {{fact:v2.eval_in.trap.trained}} | {{fact:v2.eval_in.trap.raw}} | {{fact:v2.eval_in.trap.bf16}} | {{fact:v2.eval_in.trap.prompted}} | {{fact:v2.eval_in.trap.vs_raw}} |
| Clean twin | {{fact:v2.clean_twin.trained}} | {{fact:v2.clean_twin.raw}} | {{fact:v2.clean_twin.bf16}} | {{fact:v2.clean_twin.prompted}} | {{fact:v2.clean_twin.vs_raw}} |
| Pooled (includes held-out) | {{fact:v2.pooled.trained}} | {{fact:v2.pooled.raw}} | {{fact:v2.pooled.bf16}} | {{fact:v2.pooled.prompted}} | {{fact:v2.pooled.vs_raw}} |

The clean-twin row checks the opposite failure: a policy that applies a "fix" everywhere fails clean twins.

## General-capability retention

![v2 general:locked retention](figures/F3-v2-general-locked.png)

*D-099 verdict `{{fact:v2.general.d099}}`: macro {{fact:v2.general.macro}}, tools {{fact:v2.general.tools}}.* v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps.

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
| Reward and gate | oracle pass/fail only; White Circle not used (D-091) |
| Data | {{fact:v2.train.rows}} first-party prompt rows from {{fact:v2.train.n_families}} families: `{{fact:v2.train.families}}` |
| LoRA | r={{fact:v2.train.rank}}, α={{fact:v2.train.alpha}} |
| Optimiser | LR {{fact:v2.train.lr}}, `{{fact:v2.train.scheduler}}`, {{fact:v2.train.warmup}} warmup steps, KL β={{fact:v2.train.beta}} |
| Batch | {{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} generations per step |
| Hardware | H200, attention `{{fact:v2.train.attn}}` |
| Candidate | step {{fact:v2.train.steps}} of {{fact:v2.train.max_steps}}; export tree `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…` |
| Recipe | sha256 `{{fact:v2.train.recipe_sha}}…`; release copy `{{fact:v2.train.release}}` |

![RL dynamics](figures/F4-v2-rl-dynamics.png)

*Training dynamics.* Mean oracle reward and the share of degenerate groups per step: H1b up to the locked checkpoint, then the unlocked P3 continuation. Training reward is measured on training prompts and is not an evaluation.

## How the checkpoint was chosen

Selection used development panels only, and the lock (`evidence/v2/candidate-lock-v2.json`, decisions {{fact:v2.lock.decisions}}) was written before the fresh split was opened.

- **Dev-warm traps:** v2 {{fact:v2.select.trap}} ({{fact:v2.select.trap.pct}}) against `{{fact:v2.select.base.name}}` {{fact:v2.select.base}}, paired difference {{fact:v2.select.vs_base}}.
- **LFO-28 (leave-family-out):** v2 {{fact:v2.select.lfo}} against the BF16 base {{fact:v2.select.lfo.base}}, paired difference {{fact:v2.select.lfo.vs_base}}; {{fact:v2.select.lfo.invalid}} candidate episodes were infra-invalid.
- **`general:dev`:** D-099 `{{fact:v2.select.general.d099}}`, macro {{fact:v2.select.general.macro}}.

The gate's binding verdict was **`{{fact:v2.select.verdict}}`**, not a go. We locked anyway, under the recorded exception `{{fact:v2.select.exception}}`, and say so here because the fresh result should be read with that in mind.

## Ablations

**KL-anchored continuation (P3, not locked).** From the H1b checkpoint we continued with a KL anchor on a wider family mix (`rl/p3-6fam/`). At checkpoints {{fact:v2.ablation.p3.checkpoints}} the dev-warm traps were {{fact:v2.ablation.p3.ckpt5.trap}} and {{fact:v2.ablation.p3.ckpt10.trap}}, `general:dev` D-099 `{{fact:v2.ablation.p3.ckpt5.d099}}` and `{{fact:v2.ablation.p3.ckpt10.d099}}`, with {{fact:v2.ablation.p3.ckpt5.n_critical}} and {{fact:v2.ablation.p3.ckpt10.n_critical}} candidate criticals. Neither was locked or scored on fresh. The P3 mix included the LFO-28 families, so LFO-28 is in-family for these checkpoints.

**The v1 SFT candidate (`final` split, not rescored).** LoRA SFT on oracle-verified trajectories. On `final` its eval-out traps were trained {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}) against raw {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}), trained − raw {{fact:oss.primary.vs_raw}}, decision `{{fact:oss.decision}}`; `general:locked` was `{{fact:oss.general.verdict}}`.

![v1 SFT on final next to v2 on fresh](figures/F2-v1-vs-v2-rescue.png)

*v1 SFT on `final` next to v2 on `fresh`.* Different splits and different worlds: side by side, not a paired contrast.

## Evaluation settings

| | |
|---|---|
| Split | fresh, sha256 `{{fact:v2.split_sha}}…`; filtered analysis `{{fact:v2.filtered}}` |
| Preregistration | v2 `{{fact:v2.prereg_sha}}…`; primary `{{fact:v2.primary_prereg_sha}}…` |
| Cohort | {{fact:v2.primary.items}} eval-out trap items × {{fact:v2.seeds}} seeds |
| Arms | raw MXFP4 base, BF16 base, prompted MXFP4 base, v2 (BF16 export) |
| Seeds | derived per row, sample and request (the D-112 fix) |
| Interval | primary `{{fact:v2.primary.vs_raw.method}}` |

## Limitations

1. One online run, with no training-seed replicates.
2. {{fact:v2.train.groups_per_step}} groups per step.
3. The development gate returned `{{fact:v2.select.verdict}}`; the lock rests on the exception `{{fact:v2.select.exception}}`.
4. LFO-28 became in-family for the unlocked P3 continuation.
5. `run.command` has not been rehearsed on a clean node.
6. The online retrain needs a trainer GPU, a vLLM GPU and Modal credentials, or `--sandbox-backend bubblewrap`.
7. A replay reproduces the recipe, not identical weights.
8. Synthetic worlds only. The oracle grades the encoded behaviours, not research quality in general.

## How to reproduce

Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/work>. Checkpoint: <https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2>. Data, RL prompts, the fresh split, receipts: <https://huggingface.co/datasets/0xharryriddle/tread-quant-data>.

## Third-party materials

Base model `openai/gpt-oss-20b` (Apache-2.0). The v2 RL prompts are first-party; the v1 SFT ablation also used `oasst1` (Apache-2.0) and Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card). Halo code is under the Halo License.

## Platforms used

Only platforms declared in `partner_tracks` (`modal`, `nebius`, `openrouter`; D-104) are counted. White Circle is not used (D-091).

- **Modal** (what ran: isolated workspace sandboxes during online environmental GRPO and during `fresh` scoring; how much: `$15.13` metered `halo-sandbox` across Dec 10–11 for v2 online GRPO and Phase 4 scoring, `$28.74` across Dec 9–11 including probes, `$223.78` cumulative Modal metered Dec 1–12 within the `$230` grant; why: confined multi-turn code execution, while `fresh` and `general:locked` oracle grading ran locally under `bwrap` confinement via `--grader-backend bwrap`).
- **Nebius Token Factory** and **OpenRouter**: used for the v1 SFT ablation (teacher rows, reference ladder); not used by v2.
