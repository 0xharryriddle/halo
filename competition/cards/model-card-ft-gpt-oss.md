---
license: apache-2.0   # weights and adapter; Halo code under the Halo License (LICENSE-HALO.md)
base_model: openai/gpt-oss-20b
library_name: transformers  # folded BF16 checkpoint at the root; the LoRA adapter sits under adapters/h1b-ckpt12/
tags: [tread-quant, halo-competition, ft-gpt-oss, quant-research, lora, grpo, reinforcement-learning]
---

# Tread-Quant (gpt-oss-20b) v2: online GRPO with an oracle reward

![v2 on the fresh split: four arms](figures/F1-v2-fresh-4arm.png)

*Fresh eval-out trap passes, the preregistered primary: v2 60/270 (22.2%), raw MXFP4 base 39/270 (14.4%), BF16 base 31/270 (11.5%), prompted base 23/270 (8.5%).* Left panel: the primary cohort with paired contrasts. Right panel: trained families on new worlds and clean twins, secondary. Source: `evidence/v2/fresh_analysis.json`.

Online environmental GRPO of `openai/gpt-oss-20b` with the Halo toolkit for the White Circle Halo Competition, track `ft-gpt-oss`. Training starts from the BF16 conversion of the official checkpoint (T65). The policy writes `solution.py` for synthetic market-data research tasks inside a sandbox; a confined executable oracle grades every episode, and its pass/fail is the only reward.

**Headline (held-out first, D-103).** On the fresh eval-out trap cohort (`90` items × 3 seeds, from the three held-out families, none of which v2 trained on) v2 passed 60/270 episodes (22.2%), the raw MXFP4 base 39/270 (14.4%), the same-precision BF16 base 31/270 (11.5%) and the prompted base 23/270 (8.5%). v2 − raw: +7.78 pp [+2.96, +12.59] (`positive`; 40 wins, 19 losses over item-seed pairs; interval `stratified_cluster_percentile`). v2 − prompted: +13.70 pp [+7.78, +19.63] (`positive`; 52 wins, 15 losses). Primary decision `superior`, retention verdict `pass`; the preregistered decision is `superior_and_retained`.

Infra-invalid episodes count as scheduled and never as passes: v2 0, raw 0, BF16 0, prompted 0 on this cohort.

Hub repo: [`0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2): the folded BF16 checkpoint scored on the fresh split at the repository root, with the LoRA adapter under `adapters/h1b-ckpt12/`. Trained with Halo (https://github.com/whitecircle/halo); Halo code is under the Halo License (`LICENSE-HALO.md`).

## Intended use and non-use

Research use: studying what online GRPO with a binary oracle reward does to backtest hygiene in a small open model inside the Tread-Quant sandbox. Read the held-out row and its interval before anything else, and do not read the trained-family numbers as generalisation. Not for trading, investment advice or other harnesses.

## Training

- Base: `openai/gpt-oss-20b`, converted to BF16 (T65); Harmony chat template.
- Method: online environmental GRPO (Halo). A vLLM server samples episodes from the current policy against the live Tread-Quant environment. The oracle returns 1 for pass and 0 for fail, and that is the reward.
- Run H1b: 4 families (`holdout-selection, no-edge, return-algebra, survivorship`), 320 prompt rows. LoRA r=32, α=64. LR 1e-05, `cosine` schedule with 3 warmup steps. KL β=0. 4 groups × 8 generations per step. Attention `eager`, on H200 GPUs.
- Candidate: step 12 of a planned 25, folded to BF16. Recipe sha256 `7f64724d…`, pinned runtime sha256 `fd75dfc9…`; the published release recipe is `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml`.
- Lock (`evidence/v2/candidate-lock-v2.json`), written before the fresh split was opened: export tree sha256 `89a80bf35890…`, adapter sha256 `91f8254f…`, code commit `63e5ec79…`, decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142.
- Reward/gate: oracle pass/fail only. White Circle is not used (D-091).

![RL dynamics of the H1b run and the P3 continuation](figures/F4-v2-rl-dynamics.png)

*Training dynamics.* Mean oracle reward and the share of degenerate groups (every generation scoring the same) per step for H1b up to the locked checkpoint, followed by the unlocked P3 continuation. Training reward is on training prompts, not an evaluation. Source: `evidence/v2/h1b/steps.jsonl`.

### Selection (development data only)

The checkpoint was chosen on development panels; the fresh split was not opened until the lock was written.

| Dev measure | v2 checkpoint | Reference | Paired difference |
|---|---|---|---|
| Dev-warm traps | 46/144 (31.9%) | `dev-warm-raw` 31/144 | +10.42 pp [+0.69, +20.83] |
| LFO-28 (leave-family-out) | 28/224 | BF16 base 31/224 | −1.34 pp [−7.14, +4.02] |
| `general:dev` (D-099) | `pass`, macro +3.12 pp [0.00, +6.25], 0 criticals | BF16 base | |

LFO-28 had 40 infra-invalid candidate episodes, counted as scheduled and not passed. **The gate's binding verdict was `PIVOT`, not a go.** The lock proceeded under the recorded exception `D-141`; the gate receipt and its sha256 are named in the lock.

### Ablation: KL-anchored continuation (not locked)

The P3 continuation (`grpo-online-gpt-oss-20b-v2-p3-6fam.yaml`, data `rl/p3-6fam/`) trained on from the H1b checkpoint with a KL anchor and a wider family mix. Checkpoints 5, 10, in that order:

| P3 checkpoint | Dev-warm traps | vs raw base | `general:dev` D-099 | Candidate criticals |
|---|---|---|---|---|
| earlier | 46/144 (31.9%) | +10.42 pp [+1.39, +20.14] | `block` | 1 |
| later | 42/144 (29.2%) | +7.64 pp [−1.39, +16.67] | `block` | 1 |

Neither was locked or scored on the fresh split. Its training mix included the LFO-28 families, so LFO-28 is in-family for these checkpoints and does not measure transfer for them.

### Training data

Online RL prompts, published as `rl/h1b/` in the dataset repository (320 rows from `holdout-selection, no-edge, return-algebra, survivorship`). The rows are first-party generated tasks (`LicenseRef-Halo`); completions are sampled from the policy during training, so there are no teacher or replay rows in this stage. OpenAI API outputs are excluded (D-033).

## Evaluation (numbers from the published `evidence/v2/` receipts)

Four arms on the fresh split, same contexts, 3 seeds: the official MXFP4 base (raw), the BF16 conversion that training started from (BF16), the methodology-prompted MXFP4 base (prompted) and v2. Split sha256 `16ae667a…`, v2 preregistration `5f23cdb6…`, primary preregistration `bc61f2d0…`, filtered analysis: `no`. Sampling seeds are derived per row, sample and request, the fix for the shared seed disclosed in D-112. Primary file: `evidence/v2/fresh_analysis.json`.

### 1. Held-out: eval-out traps (primary)

| Eval-out trap passes | Items | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|---|
| All three families | 90 | **60/270** | 39/270 | 31/270 | 23/270 |
| purged-cross-validation | 30 | 40 | 30 | 21 | 16 |
| corporate-actions | 30 | 20 | 9 | 10 | 7 |
| timestamp-alignment | 30 | 0 | 0 | 0 | 0 |

Family rows count passes over items × seeds. Per seed: v2 17/17/26, raw 12/12/15, BF16 5/12/14, prompted 7/6/10 (of 90). **Precision control.** BF16 base − raw base: −2.96 pp [−8.52, +2.59] (`inconclusive`, interval `stratified_cluster_percentile`), the size of the precision change alone.

Behaviour on these traps (descriptive, per arm):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | 65.2% | 73.7% | 78.2% | 75.6% |
| Read calls per episode | 1.16 | 1.29 | 1.46 | 1.34 |
| Ended at the turn cap | 49.6% | 52.2% | 59.3% | 58.1% |
| Ended at the output budget | 11.8% | 18.1% | 13.3% | 18.1% |
| Pass rate given a final answer | 57.7% | 48.8% | 41.9% | 35.9% |
| Leak rate | 0.0% | 0.0% | 0.0% | 0.0% |

### 2. Trained families, new worlds (eval-in; not generalisation)

Eval-in covers the split's in-distribution families on worlds generated fresh for this split; v2 trained on 4 of them (`holdout-selection, no-edge, return-algebra, survivorship`). Pooled includes the held-out cohort above.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw | v2 − prompted |
|---|---|---|---|---|---|---|
| Eval-in, all | 93/378 | 73/378 | 75/378 | 76/378 | +5.29 pp [+1.06, +9.52] | +4.50 pp [−0.26, +9.26] |
| Eval-in, traps | 51/189 | 33/189 | 32/189 | 38/189 | +9.52 pp [+3.70, +15.34] | +6.88 pp [0.00, +13.76] |
| Clean twin | 102/459 | 85/459 | 91/459 | 81/459 | +3.70 pp [−0.41, +7.84] | +4.58 pp [−0.09, +9.15] |
| Pooled | 213/918 | 157/918 | 154/918 | 142/918 | +6.10 pp [+3.38, +8.82] | +7.73 pp [+4.36, +11.00] |

Interpretations against raw: eval-in all `positive`, eval-in traps `positive`, clean twin `inconclusive`, pooled `positive`. A clean twin is the same world where the trap's "fix" is wrong, so it checks that the policy did not learn to apply fixes blindly.

### 3. General-capability retention (`general:locked`, BF16 base)

![v2 general:locked retention](figures/F3-v2-general-locked.png)

*D-099 verdict `pass`: macro +1.04 pp [−1.56, +4.17], tools +2.08 pp [−6.25, +10.42], 0 candidate critical failures.* v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps (−5.00 pp per stratum, −3.00 pp macro).

| stratum | items | Δ | 95% CI | cap | verdict |
|---|---|---|---|---|---|
| python | 48 | +0.00 pp | [−39.21, +39.21] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| instruction | 48 | +2.08 pp | [−4.17, +8.33] (bootstrap on only 3 discordant items) | −5.00 pp | within cap |
| math_knowledge | 48 | +0.00 pp | [−39.21, +39.21] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| math | 24 | +0.00 pp | [−55.44, +55.44] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| knowledge | 24 | +0.00 pp | [−55.44, +55.44] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| tools | 48 | +2.08 pp | [−6.25, +10.42] | −5.00 pp | within cap |
| macro | 192 | +1.04 pp | [−1.56, +4.17] | −3.00 pp | within cap |

Intervals marked "Hoeffding fallback" are the conservative Hoeffding bound that `tread_quant/general/summary.py` uses when no item differs between the arms (the percentile bootstrap degenerates): that stratum shows no measured change, and its width is not evidence of safety. Rows marked with a few discordant items rest on a bootstrap over very few items.

D-099 verdict `pass`; 0 candidate protocol failures (none). Source: `evidence/v2/general_summary.json`.

### 4. The v1 SFT candidate (ablation on `final`, not rescored)

![v1 SFT on final next to v2 on fresh](figures/F2-v1-vs-v2-rescue.png)

*v1 SFT on the `final` split next to v2 on the `fresh` split.* The splits hold different worlds, so the panels sit side by side and are not a paired contrast.

The v1 candidate ([`tread-quant-gpt-oss-20b-sft-v3b`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-sft-v3b), LoRA SFT) was scored once on `final` and is not rescored on fresh. Its eval-out traps: trained 9/270 (3.3%) against raw base 28/270 (10.4%), trained − raw −7.04 pp [−11.11, −2.96], decision `not_shown`; `general:locked` verdict `block` with 2 candidate protocol failures. Its receipts stay under `evidence/` and its card in that repository.

## Limitations

- One online run, with no training-seed replicates; run-to-run variance of the recipe is unmeasured.
- 4 groups per step, a small batch for a GRPO gradient.
- The development gate returned `PIVOT`; the lock rests on the recorded exception `D-141`, not on a passing gate.
- LFO-28 became in-family for the unlocked P3 continuation, so it is not a transfer measure for those checkpoints.
- `run.command` has not been rehearsed on a clean node.
- The online retrain needs a trainer GPU, a vLLM GPU and Modal credentials for the recorded sandbox, or `--sandbox-backend bubblewrap` to replay without them.
- A replay reproduces the recipe, not identical weights: online sampling and the sandbox make each run differ.
- Synthetic worlds only; the oracle grades the encoded behaviours, not research quality in general.

## Reproduce

`HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit. Preview first: it prints the vLLM server command and image to start before training.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute
```

Scoring on the submitted checkout:

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" --eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine docker
```

More in `competition/SUBMISSION.md`, `tread_quant/RUNBOOK.md` and decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142. Writeup: <https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss>.
