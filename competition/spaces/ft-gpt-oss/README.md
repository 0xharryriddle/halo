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

*On the preregistered held-out cohort of the fresh split, v2 passed 22.2% of trap episodes against 14.4% for the raw base (v2 − raw +7.78 pp [+2.96, +12.59], `positive`). The preregistered decision is `superior_and_retained`.*

Team lead: @0xharryriddle

We trained `openai/gpt-oss-20b` online with GRPO in the Halo toolkit. The policy writes and runs `solution.py` in a sandbox, a confined executable oracle grades the episode, and its pass/fail is the only reward. The locked run, H1b, trained on 320 prompts from 4 families and was frozen at step 12, chosen on development data only. It was then scored once on a `fresh` split against three bases: the official MXFP4 checkpoint (raw), the BF16 conversion training started from, and the methodology-prompted MXFP4 base. Our earlier SFT candidate stays as an ablation on the `final` split.

![v2 on the fresh split: four arms](figures/F1-v2-fresh-4arm.png)

*Fresh eval-out trap passes: v2 60/270, raw base 39/270, BF16 base 31/270, prompted base 23/270.* Left: the primary cohort with paired contrasts. Right: trained families on new worlds and clean twins, secondary. Source: `evidence/v2/fresh_analysis.json`.

## Result in four lines

- **Held-out.** v2 60/270 (22.2%) against raw base 39/270 (14.4%), BF16 base 31/270 (11.5%) and prompted base 23/270 (8.5%). v2 minus raw +7.78 pp [+2.96, +12.59] (`positive`); v2 minus prompted +13.70 pp [+7.78, +19.63] (`positive`).
- **Trained families, new worlds.** Eval-in, all items: v2 93/378 (24.6%) against 73/378 raw. Eval-in holds the split's in-distribution families, 4 of which v2 trained on (other worlds); this is not generalisation.
- **Retention.** `general:locked` D-099 verdict `pass`: macro +1.04 pp [−1.56, +4.17], tools +2.08 pp [−6.25, +10.42] against caps of −3.00 pp and −5.00 pp; 0 candidate critical failures.
- **Selection.** The development gate returned `PIVOT`; the checkpoint was locked under the recorded exception `D-141` before the fresh split was opened.

## What the oracle checks

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded, in training or in evaluation. The three held-out families are purged cross-validation, corporate actions and timestamp alignment; v2 trained on none of them.

## The held-out result

| Eval-out trap passes | Items | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|---|
| All three families | 90 | **60/270** | 39/270 | 31/270 | 23/270 |
| purged-cross-validation | 30 | 40 | 30 | 21 | 16 |
| corporate-actions | 30 | 20 | 9 | 10 | 7 |
| timestamp-alignment | 30 | 0 | 0 | 0 | 0 |

Passes count over items × 3 seeds. Over item-seed pairs against the raw base: 40 wins, 19 losses (interval `stratified_cluster_percentile`); against the prompted base: 52 wins, 15 losses. Infra-invalid episodes count as scheduled and never as passes (v2 0, raw 0, BF16 0, prompted 0). Primary decision `superior`, retention verdict `pass`, overall `superior_and_retained`.

## Is it noise or precision?

**Seeds.** Per seed, v2 passed 17/17/26, the raw base 12/12/15, the BF16 base 5/12/14 and the prompted base 7/6/10 (of 90). Sampling seeds are derived per row, sample and request, the fix for the shared seed of our earlier final (D-112). This is evaluation-seed variation only: there is one training run.

**Precision.** v2 is a BF16 export, the raw base the official MXFP4 checkpoint. The BF16 base is the same-precision reference, and BF16 − raw is −2.96 pp [−8.52, +2.59] (`inconclusive`, interval `stratified_cluster_percentile`): the size of the precision change by itself.

## What changed in behaviour

On the eval-out traps, per arm (descriptive):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | 65.2% | 73.7% | 78.2% | 75.6% |
| Read calls per episode | 1.16 | 1.29 | 1.46 | 1.34 |
| Ended at the turn cap | 49.6% | 52.2% | 59.3% | 58.1% |
| Ended at the output budget | 11.8% | 18.1% | 13.3% | 18.1% |
| Pass rate given a final answer | 57.7% | 48.8% | 41.9% | 35.9% |
| Leak rate | 0.0% | 0.0% | 0.0% | 0.0% |

Our SFT candidate's failure was submitting without reading the data. The first two rows show whether the RL policy reads before it writes; they describe behaviour and do not by themselves explain the pass rates.

## Trained families, new worlds

Eval-in covers the split's in-distribution families on newly generated worlds; v2 trained on 4 of them (`holdout-selection, no-edge, return-algebra, survivorship`). This is not generalisation.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw |
|---|---|---|---|---|---|
| Eval-in, all | 93/378 | 73/378 | 75/378 | 76/378 | +5.29 pp [+1.06, +9.52] |
| Eval-in, traps | 51/189 | 33/189 | 32/189 | 38/189 | +9.52 pp [+3.70, +15.34] |
| Clean twin | 102/459 | 85/459 | 91/459 | 81/459 | +3.70 pp [−0.41, +7.84] |
| Pooled (includes held-out) | 213/918 | 157/918 | 154/918 | 142/918 | +6.10 pp [+3.38, +8.82] |

The clean-twin row checks the opposite failure: a policy that applies a "fix" everywhere fails clean twins.

## General-capability retention

![v2 general:locked retention](figures/F3-v2-general-locked.png)

*D-099 verdict `pass`: macro +1.04 pp [−1.56, +4.17], tools +2.08 pp [−6.25, +10.42].* v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps.

| stratum | items | Δ | 95% CI | cap | verdict |
|---|---|---|---|---|---|
| python | 48 | +0.00 pp | [−39.21, +39.21] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| instruction | 48 | +2.08 pp | [−4.17, +8.33] (bootstrap on only 3 discordant items) | −5.00 pp | within cap |
| math_knowledge | 48 | +0.00 pp | [−39.21, +39.21] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| math | 24 | +0.00 pp | [−55.44, +55.44] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| knowledge | 24 | +0.00 pp | [−55.44, +55.44] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| tools | 48 | +2.08 pp | [−6.25, +10.42] | −5.00 pp | within cap |
| macro | 192 | +1.04 pp | [−1.56, +4.17] | −3.00 pp | within cap |

Intervals marked "Hoeffding fallback" are the conservative Hoeffding bound used when no item differs between the arms (the percentile bootstrap degenerates): that stratum shows no measured change, and its width is not evidence of safety. Rows marked with a few discordant items rest on a bootstrap over very few items.

v2 minus the BF16 base on `general:locked`. v2 had 0 protocol failures (none).

## How it was trained

| | |
|---|---|
| Base | `openai/gpt-oss-20b`, BF16 conversion (T65) |
| Method | online environmental GRPO (Halo); a vLLM server samples episodes from the current policy against the live environment |
| Reward and gate | oracle pass/fail only; White Circle not used (D-091) |
| Data | 320 first-party prompt rows from 4 families: `holdout-selection, no-edge, return-algebra, survivorship` |
| LoRA | r=32, α=64 |
| Optimiser | LR 1e-05, `cosine`, 3 warmup steps, KL β=0 |
| Batch | 4 groups × 8 generations per step |
| Hardware | H200, attention `eager` |
| Candidate | step 12 of 25; export tree `89a80bf35890…`, adapter sha256 `91f8254f…` |
| Recipe | sha256 `7f64724d…`; release copy `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml` |

![RL dynamics](figures/F4-v2-rl-dynamics.png)

*Training dynamics.* Mean oracle reward and the share of degenerate groups per step: H1b up to the locked checkpoint, then the unlocked P3 continuation. Training reward is measured on training prompts and is not an evaluation.

## How the checkpoint was chosen

Selection used development panels only, and the lock (`evidence/v2/candidate-lock-v2.json`, decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142) was written before the fresh split was opened.

- **Dev-warm traps:** v2 46/144 (31.9%) against `dev-warm-raw` 31/144, paired difference +10.42 pp [+0.69, +20.83].
- **LFO-28 (leave-family-out):** v2 28/224 against the BF16 base 31/224, paired difference −1.34 pp [−7.14, +4.02]; 40 candidate episodes were infra-invalid.
- **`general:dev`:** D-099 `pass`, macro +3.12 pp [0.00, +6.25].

The gate's binding verdict was **`PIVOT`**, not a go. We locked anyway, under the recorded exception `D-141`, and say so here because the fresh result should be read with that in mind.

## Ablations

**KL-anchored continuation (P3, not locked).** From the H1b checkpoint we continued with a KL anchor on a wider family mix (`rl/p3-6fam/`). At checkpoints 5, 10 the dev-warm traps were 46/144 and 42/144, `general:dev` D-099 `block` and `block`, with 1 and 1 candidate criticals. Neither was locked or scored on fresh. The P3 mix included the LFO-28 families, so LFO-28 is in-family for these checkpoints.

**The v1 SFT candidate (`final` split, not rescored).** LoRA SFT on oracle-verified trajectories. On `final` its eval-out traps were trained 9/270 (3.3%) against raw 28/270 (10.4%), trained − raw −7.04 pp [−11.11, −2.96], decision `not_shown`; `general:locked` was `block`.

![v1 SFT on final next to v2 on fresh](figures/F2-v1-vs-v2-rescue.png)

*v1 SFT on `final` next to v2 on `fresh`.* Different splits and different worlds: side by side, not a paired contrast.

## Evaluation settings

| | |
|---|---|
| Split | fresh, sha256 `16ae667a…`; filtered analysis `no` |
| Preregistration | v2 `5f23cdb6…`; primary `bc61f2d0…` |
| Cohort | 90 eval-out trap items × 3 seeds |
| Arms | raw MXFP4 base, BF16 base, prompted MXFP4 base, v2 (BF16 export) |
| Seeds | derived per row, sample and request (the D-112 fix) |
| Interval | primary `stratified_cluster_percentile` |

## Limitations

1. One online run, with no training-seed replicates.
2. 4 groups per step.
3. The development gate returned `PIVOT`; the lock rests on the exception `D-141`.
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
