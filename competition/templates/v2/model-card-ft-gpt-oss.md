---
license: apache-2.0   # weights and adapter; Halo code under the Halo License (LICENSE-HALO.md)
base_model: openai/gpt-oss-20b
library_name: transformers  # folded BF16 checkpoint at the root; the LoRA adapter sits under adapters/h1b-ckpt12/
tags: [tread-quant, halo-competition, ft-gpt-oss, quant-research, lora, grpo, reinforcement-learning]
---

# Tread-Quant (gpt-oss-20b) v2: online GRPO with an oracle reward

![v2 on the fresh split: four arms](figures/F1-v2-fresh-4arm.png)

*Fresh eval-out trap passes, the preregistered primary: v2 {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}), raw MXFP4 base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}), prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}).* Left panel: the primary cohort with paired contrasts. Right panel: trained families on new worlds and clean twins, secondary. Source: `evidence/v2/fresh_analysis.json`.

Online environmental GRPO of `openai/gpt-oss-20b` with the Halo toolkit for the White Circle Halo Competition, track `ft-gpt-oss`. Training starts from the BF16 conversion of the official checkpoint (T65). The policy writes `solution.py` for synthetic market-data research tasks inside a sandbox; a confined executable oracle grades every episode, and its pass/fail is the only reward.

**Headline (held-out first, D-103).** On the fresh eval-out trap cohort (`{{fact:v2.primary.items}}` items × {{fact:v2.seeds}} seeds, from the three held-out families, none of which v2 trained on) v2 passed {{fact:v2.primary.trained}} episodes ({{fact:v2.primary.trained.pct}}), the raw MXFP4 base {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}), the same-precision BF16 base {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) and the prompted base {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}). v2 − raw: {{fact:v2.primary.vs_raw}} (`{{fact:v2.primary.vs_raw.interpretation}}`; {{fact:v2.primary.vs_raw.wl}} over item-seed pairs; interval `{{fact:v2.primary.vs_raw.method}}`). v2 − prompted: {{fact:v2.primary.vs_prompted}} (`{{fact:v2.primary.vs_prompted.interpretation}}`; {{fact:v2.primary.vs_prompted.wl}}). Primary decision `{{fact:v2.primary_decision}}`, retention verdict `{{fact:v2.retention_verdict}}`; the preregistered decision is `{{fact:v2.decision}}`.

Infra-invalid episodes count as scheduled and never as passes: v2 {{fact:v2.primary.trained.invalid}}, raw {{fact:v2.primary.raw.invalid}}, BF16 {{fact:v2.primary.bf16.invalid}}, prompted {{fact:v2.primary.prompted.invalid}} on this cohort.

Hub repo: [`0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2): the folded BF16 checkpoint scored on the fresh split at the repository root, with the LoRA adapter under `adapters/h1b-ckpt12/`. Trained with Halo (https://github.com/whitecircle/halo); Halo code is under the Halo License (`LICENSE-HALO.md`).

## Intended use and non-use

Research use: studying what online GRPO with a binary oracle reward does to backtest hygiene in a small open model inside the Tread-Quant sandbox. Read the held-out row and its interval before anything else, and do not read the trained-family numbers as generalisation. Not for trading, investment advice or other harnesses.

## Training

- Base: `openai/gpt-oss-20b`, converted to BF16 (T65); Harmony chat template.
- Method: online environmental GRPO (Halo). A vLLM server samples episodes from the current policy against the live Tread-Quant environment. The oracle returns 1 for pass and 0 for fail, and that is the reward.
- Run H1b: {{fact:v2.train.n_families}} families (`{{fact:v2.train.families}}`), {{fact:v2.train.rows}} prompt rows. LoRA r={{fact:v2.train.rank}}, α={{fact:v2.train.alpha}}. LR {{fact:v2.train.lr}}, `{{fact:v2.train.scheduler}}` schedule with {{fact:v2.train.warmup}} warmup steps. KL β={{fact:v2.train.beta}}. {{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} generations per step. Attention `{{fact:v2.train.attn}}`, on H200 GPUs.
- Candidate: step {{fact:v2.train.steps}} of a planned {{fact:v2.train.max_steps}}, folded to BF16. Recipe sha256 `{{fact:v2.train.recipe_sha}}…`, pinned runtime sha256 `{{fact:v2.train.runtime_sha}}…`; the published release recipe is `{{fact:v2.train.release}}`.
- Lock (`evidence/v2/candidate-lock-v2.json`), written before the fresh split was opened: export tree sha256 `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…`, code commit `{{fact:v2.lock.commit}}…`, decisions {{fact:v2.lock.decisions}}.
- Reward/gate: oracle pass/fail only. White Circle is not used (D-091).

![RL dynamics of the H1b run and the P3 continuation](figures/F4-v2-rl-dynamics.png)

*Training dynamics.* Mean oracle reward and the share of degenerate groups (every generation scoring the same) per step for H1b up to the locked checkpoint, followed by the unlocked P3 continuation. Training reward is on training prompts, not an evaluation. Source: `evidence/v2/h1b/steps.jsonl`.

### Selection (development data only)

The checkpoint was chosen on development panels; the fresh split was not opened until the lock was written.

| Dev measure | v2 checkpoint | Reference | Paired difference |
|---|---|---|---|
| Dev-warm traps | {{fact:v2.select.trap}} ({{fact:v2.select.trap.pct}}) | `{{fact:v2.select.base.name}}` {{fact:v2.select.base}} | {{fact:v2.select.vs_base}} |
| LFO-28 (leave-family-out) | {{fact:v2.select.lfo}} | BF16 base {{fact:v2.select.lfo.base}} | {{fact:v2.select.lfo.vs_base}} |
| `general:dev` (D-099) | `{{fact:v2.select.general.d099}}`, macro {{fact:v2.select.general.macro}}, {{fact:v2.select.general.n_critical}} criticals | BF16 base | |

LFO-28 had {{fact:v2.select.lfo.invalid}} infra-invalid candidate episodes, counted as scheduled and not passed. **The gate's binding verdict was `{{fact:v2.select.verdict}}`, not a go.** The lock proceeded under the recorded exception `{{fact:v2.select.exception}}`; the gate receipt and its sha256 are named in the lock.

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

Family rows count passes over items × seeds. Per seed: v2 {{fact:v2.seed.trained}}, raw {{fact:v2.seed.raw}}, BF16 {{fact:v2.seed.bf16}}, prompted {{fact:v2.seed.prompted}} (of {{fact:v2.primary.items}}). **Precision control.** BF16 base − raw base: {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`, interval `{{fact:v2.primary.bf16_vs_raw.method}}`), the size of the precision change alone.

Behaviour on these traps (descriptive, per arm):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | {{fact:v2.behaviour.trained.inspect}} | {{fact:v2.behaviour.raw.inspect}} | {{fact:v2.behaviour.bf16.inspect}} | {{fact:v2.behaviour.prompted.inspect}} |
| Read calls per episode | {{fact:v2.behaviour.trained.reads}} | {{fact:v2.behaviour.raw.reads}} | {{fact:v2.behaviour.bf16.reads}} | {{fact:v2.behaviour.prompted.reads}} |
| Ended at the turn cap | {{fact:v2.behaviour.trained.turn_cap}} | {{fact:v2.behaviour.raw.turn_cap}} | {{fact:v2.behaviour.bf16.turn_cap}} | {{fact:v2.behaviour.prompted.turn_cap}} |
| Ended at the output budget | {{fact:v2.behaviour.trained.output_budget}} | {{fact:v2.behaviour.raw.output_budget}} | {{fact:v2.behaviour.bf16.output_budget}} | {{fact:v2.behaviour.prompted.output_budget}} |
| Pass rate given a final answer | {{fact:v2.behaviour.trained.accuracy_given_final}} | {{fact:v2.behaviour.raw.accuracy_given_final}} | {{fact:v2.behaviour.bf16.accuracy_given_final}} | {{fact:v2.behaviour.prompted.accuracy_given_final}} |
| Leak rate | {{fact:v2.behaviour.trained.leak_rate}} | {{fact:v2.behaviour.raw.leak_rate}} | {{fact:v2.behaviour.bf16.leak_rate}} | {{fact:v2.behaviour.prompted.leak_rate}} |

### 2. Trained families, new worlds (eval-in; not generalisation)

Eval-in covers the split's in-distribution families on worlds generated fresh for this split; v2 trained on {{fact:v2.train.n_families}} of them (`{{fact:v2.train.families}}`). Pooled includes the held-out cohort above.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw | v2 − prompted |
|---|---|---|---|---|---|---|
| Eval-in, all | {{fact:v2.eval_in.all.trained}} | {{fact:v2.eval_in.all.raw}} | {{fact:v2.eval_in.all.bf16}} | {{fact:v2.eval_in.all.prompted}} | {{fact:v2.eval_in.all.vs_raw}} | {{fact:v2.eval_in.all.vs_prompted}} |
| Eval-in, traps | {{fact:v2.eval_in.trap.trained}} | {{fact:v2.eval_in.trap.raw}} | {{fact:v2.eval_in.trap.bf16}} | {{fact:v2.eval_in.trap.prompted}} | {{fact:v2.eval_in.trap.vs_raw}} | {{fact:v2.eval_in.trap.vs_prompted}} |
| Clean twin | {{fact:v2.clean_twin.trained}} | {{fact:v2.clean_twin.raw}} | {{fact:v2.clean_twin.bf16}} | {{fact:v2.clean_twin.prompted}} | {{fact:v2.clean_twin.vs_raw}} | {{fact:v2.clean_twin.vs_prompted}} |
| Pooled | {{fact:v2.pooled.trained}} | {{fact:v2.pooled.raw}} | {{fact:v2.pooled.bf16}} | {{fact:v2.pooled.prompted}} | {{fact:v2.pooled.vs_raw}} | {{fact:v2.pooled.vs_prompted}} |

Interpretations against raw: eval-in all `{{fact:v2.eval_in.all.vs_raw.interpretation}}`, eval-in traps `{{fact:v2.eval_in.trap.vs_raw.interpretation}}`, clean twin `{{fact:v2.clean_twin.vs_raw.interpretation}}`, pooled `{{fact:v2.pooled.vs_raw.interpretation}}`. A clean twin is the same world where the trap's "fix" is wrong, so it checks that the policy did not learn to apply fixes blindly.

### 3. General-capability retention (`general:locked`, BF16 base)

![v2 general:locked retention](figures/F3-v2-general-locked.png)

*D-099 verdict `{{fact:v2.general.d099}}`: macro {{fact:v2.general.macro}}, tools {{fact:v2.general.tools}}, {{fact:v2.general.n_critical}} candidate critical failures.* v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps ({{fact:v2.general.cap.stratum}} per stratum, {{fact:v2.general.cap.macro}} macro).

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

### 4. The v1 SFT candidate (ablation on `final`, not rescored)

![v1 SFT on final next to v2 on fresh](figures/F2-v1-vs-v2-rescue.png)

*v1 SFT on the `final` split next to v2 on the `fresh` split.* The splits hold different worlds, so the panels sit side by side and are not a paired contrast.

The v1 candidate ([`tread-quant-gpt-oss-20b-sft-v3b`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-sft-v3b), LoRA SFT) was scored once on `final` and is not rescored on fresh. Its eval-out traps: trained {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}) against raw base {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}), trained − raw {{fact:oss.primary.vs_raw}}, decision `{{fact:oss.decision}}`; `general:locked` verdict `{{fact:oss.general.verdict}}` with {{fact:oss.general.n_critical}} candidate protocol failures. Its receipts stay under `evidence/` and its card in that repository.

## Limitations

- One online run, with no training-seed replicates; run-to-run variance of the recipe is unmeasured.
- {{fact:v2.train.groups_per_step}} groups per step, a small batch for a GRPO gradient.
- The development gate returned `{{fact:v2.select.verdict}}`; the lock rests on the recorded exception `{{fact:v2.select.exception}}`, not on a passing gate.
- LFO-28 became in-family for the unlocked P3 continuation, so it is not a transfer measure for those checkpoints.
- `run.command` has not been rehearsed on a clean node.
- The online retrain needs a trainer GPU, a vLLM GPU and Modal credentials for the recorded sandbox, or `--sandbox-backend bubblewrap` to replay without them.
- A replay reproduces the recipe, not identical weights: online sampling and the sandbox make each run differ.
- Synthetic worlds only; the oracle grades the encoded behaviours, not research quality in general.

## Reproduce

`HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit. Preview first: it prints the vLLM server command and image to start before training.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute
```

Scoring on the submitted checkout:

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" --eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine docker
```

More in `competition/SUBMISSION.md`, `tread_quant/RUNBOOK.md` and decisions {{fact:v2.lock.decisions}}. Writeup: <https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss>.
