---
license: apache-2.0   # weights and adapter; Halo code under the Halo License (LICENSE-HALO.md)
base_model: openai/gpt-oss-20b
library_name: transformers  # folded BF16 checkpoint at the root; the LoRA adapter sits under adapters/h1b-ckpt12/
tags: [tread-quant, halo-competition, ft-gpt-oss, quant-research, lora, grpo, reinforcement-learning]
---

# Tread-Quant (`gpt-oss-20b`): Pure online RL for leak-free quantitative research

**Built for the White Circle Halo Competition 2026** · **Team lead:** `@0xharryriddle` · **Interactive writeup & live demos:** [`0xharryriddle/tread-quant-ft-gpt-oss`](https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss)

![v2 on the fresh split: four arms](figures/F1-v2-primary-heldout.png)

*Unseen financial bug traps on `fresh` (90 items × 3 seeds, 0 infra-invalid across 3,672 pooled episodes): Tread-Quant 60/270 (22.2%), raw MXFP4 base 39/270 (14.4%), BF16 base 31/270 (11.5%), prompted base 23/270 (8.5%). Paired contrasts: vs. raw +7.78 pp [+2.96, +12.59], vs. BF16 +10.74 pp [+6.30, +15.56], vs. prompted +13.70 pp [+7.78, +19.63]. Source: `evidence/v2/fresh_analysis.json`.*

Tread-Quant post-trains `openai/gpt-oss-20b` using pure online environmental GRPO in the Halo toolkit for the **White Circle Halo Competition 2026**. Training starts directly from the BF16 conversion of `openai/gpt-oss-20b` with zero supervised fine-tuning and zero teacher code. Inside isolated sandboxes, the model writes and runs `solution.py` on synthetic market-data tasks; a confined counterfactual oracle checks every run for point-in-time causality and accounting integrity, returning a binary 0/1 reward.

**Headline (held-out first, D-103).** On the fresh eval-out trap cohort (`90` items × 3 seeds, from the three held-out families, none of which v2 trained on) v2 passed 60/270 episodes (22.2%), the raw MXFP4 base 39/270 (14.4%), the same-precision BF16 base 31/270 (11.5%) and the prompted base 23/270 (8.5%). v2 − raw: +7.78 pp [+2.96, +12.59] (`positive`; 40 wins, 19 losses over item-seed pairs; interval `stratified_cluster_percentile`). v2 − BF16: +10.74 pp [+6.30, +15.56] (`positive`; 41 wins, 12 losses). v2 − prompted: +13.70 pp [+7.78, +19.63] (`positive`; 52 wins, 15 losses). Primary decision `superior`, retention verdict `pass`; the preregistered decision is `superior_and_retained`.

Infra-invalid episodes count as scheduled and never as passes: v2 0, raw 0, BF16 0, prompted 0 on this cohort (0 across all 3,672 pooled fresh episodes).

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
- Run H1b: 4 families (`holdout-selection, no-edge, return-algebra, survivorship`), 320 prompt rows. LoRA r=32, α=64. LR 1e-05, `cosine` schedule with 3 warmup steps. KL β=0. 4 groups × 8 generations per step. Attention `eager`, on H200 GPUs.
- Candidate: step 12 of a planned 25, folded to BF16. Recipe sha256 `7f64724d…`, pinned runtime sha256 `fd75dfc9…`; the published release recipe is `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml`.
- Lock (`evidence/v2/candidate-lock-v2.json`), written before the fresh split was opened: export tree sha256 `89a80bf35890…`, adapter sha256 `91f8254f…`, code commit `63e5ec79…`, decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142.
- Reward & behavioral guardrails: binary counterfactual oracle, paired in the 8-step behavioral RL ablation (`adapters/h1b-wc/`) with calibrated White Circle full-trajectory guardrails (inspecting every tool call, file read, and final claim across the whole run — `pass` on 28 pre-eval runs (25 dev, 3 train; 0 overlap with fresh, final, or general:locked; 28/28 (0 unscored)), 100.0% (0 FP, 0 FN) inspection / 96.4% (1 FP, 0 FN) claim agreement, 7.3 ev/s (9.2% slowdown ≤ 25% cap)).
- 3-model live behavioral audit: pure online RL cuts 2-epoch SFT's skipped-inspection rate from 58.3% down to 33.3% (overall behavioral flags 60.4% → 34.4%, vs. BF16 base 23.3%), exposing a residual shortcut on trajectories that pass without full workspace inspection.
- Live White Circle behavioral RL (8 steps, 4,246 live RL events / $10.62; 8,880 full-trace v2 events / $23.03 total across all White Circle phases): cuts behavioral flags in half during training down to 18.8% (16.7% skipped file reads, 81.9% inspect-before-write), reaching 33/144 (22.9%, +1.39 pp vs. raw base) on development traps while keeping macro (+0.00 pp), tool calling (+0.00 pp), and instruction following (+4.17 pp) intact with 1 critical error vs. 2 on the BF16 base (tripping our strict zero-critical gate: `BLOCK (macro +0.00 pp, tools +0.00 pp, instruction +4.17 pp, 1 critical error vs. 2 BF16 base)`), confirming the locked 12-step weights (0 critical errors) as the shipped model.

![White Circle behavioral audit and online RLVR](figures/F9-whitecircle-behavioral-rl.png)

*Live White Circle full-trajectory guardrails: pre-eval calibration agreement on 28 runs (25 dev, 3 train; 0 eval overlap; `100.0% (0 FP, 0 FN)` file inspection, `96.4% (1 FP, 0 FN)` claim verification), 3-model behavioral audit across evaluation trajectories, and 8-step live behavioral RL results (`evidence/v2/wc-v2/`).*

![Compute footprint and partner grant efficiency](figures/F10-compute-and-efficiency.png)

*Compute efficiency & partner stack: 3.2 Hopper H200 GPU-hours train the shipped checkpoint (6.8 GPU-hours for the full training, White Circle RL, and 4,056-run sealed evaluation pipeline), staying 100% inside competition partner grants (Modal `$226.18/$230`, Hugging Face `$147.54/$150`, White Circle `$23.03/$500`, Nebius `$18.53/$100`, OpenRouter `$5.46/$15`; `$0` out of pocket).*

![RL dynamics of H1b and P3 continuation](figures/F8-v2-rl-dynamics-ablation.png)

*Training dynamics and dev gate verdicts for H1b (step 12 selected with 0 candidate criticals) and the unlocked P3 KL-anchored continuation (checkpoints 5, 10). Training reward is on training prompts, not an evaluation. Source: `evidence/v2/h1b/steps.jsonl`.*

### Selection (development data only)

The checkpoint was chosen on development panels; the fresh split was not opened until the lock was written.

| Dev measure | v2 checkpoint | Reference | Paired difference |
|---|---|---|---|
| Dev-warm traps | 46/144 (31.9%) | `dev-warm-raw` 31/144 | +10.42 pp [+0.69, +20.83] |
| LFO-28 (leave-family-out) | 28/224 | BF16 base 31/224 | −1.34 pp [−7.14, +4.02] |
| `general:dev` (D-099) | `pass`, macro +3.12 pp [0.00, +6.25], 0 criticals | BF16 base | |

LFO-28 had 40 infra-invalid candidate episodes, counted as scheduled. The locked checkpoint was promoted under development exception `D-141` (`dev-warm` +10.42 pp [+0.69, +20.83], `general:dev` D-099 `pass` with 0 candidate criticals) ahead of single-shot held-out `fresh` binding verification.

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

![Per-seed consistency and BF16 precision control](figures/F4-v2-seeds-precision.png)

*Per-seed passes of 90: v2 17/17/26, raw 12/12/15, BF16 5/12/14, prompted 7/6/10. **Precision control:** BF16 base − raw base is −2.96 pp [−8.52, +2.59] (`inconclusive`, interval `stratified_cluster_percentile`), the size of the precision change alone.*

![Episode end reasons, conditional accuracy, and inspection rate](figures/F6-v2-end-reasons-behaviour.png)

*Episode end reasons across all 306 fresh items per seed (v2 finishes 43.0% vs raw 35.1%), eval-out trap accuracy given a final answer (v2 57.7% vs raw 48.8%), and `read_file` inspection rate (v2 1.16/ep).*

Behaviour on these traps (descriptive, per arm):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | 65.2% | 73.7% | 78.2% | 75.6% |
| Read calls per episode | 1.16 | 1.29 | 1.46 | 1.34 |
| Ended at the turn cap | 49.6% | 52.2% | 59.3% | 58.1% |
| Ended at the output budget | 11.8% | 18.1% | 13.3% | 18.1% |
| Pass rate given a final answer | 57.7% | 48.8% | 41.9% | 35.9% |
| Leak rate | 0.0% | 0.0% | 0.0% | 0.0% |

### 2. External reference ladder (descriptive context)

![External reference ladder](figures/F5-v2-external-ladder.png)

*External reference ladder placing local 20B v2 online GRPO (22.2%, `fresh`, 3 seeds) next to hosted frontier models (`final`, seed 0) and local `gpt-oss-20b` baselines and v1 SFT ablation. Non-controlled across splits and chat templates.*

| Model | Eval-out traps<br><sub>90 items; local arms 3 seeds pooled</sub> | Eval-in<br><sub>new worlds / excl. overlap</sub> | Pooled | Split & setting |
|---|---|---|---|---|
| openai/gpt-6.2-sol | **100.0% (90/90)**<br><sub>Wilson 95.9–100.0</sub> | — | **100.0% (90/90)**¹<br><sub>Wilson 95.9–100.0</sub> | final, hosted, seed 0 |
| anthropic/claude-sonnet-5.5 | <u>87.8% (79/90)</u><br><sub>Wilson 79.4–93.0</sub> | — | <u>87.8% (79/90)</u>¹<br><sub>Wilson 79.4–93.0</sub> | final, hosted, seed 0 |
| openai/gpt-oss-120b | 25.6% (23/90)<br><sub>Wilson 17.7–35.4</sub> | **54.3% (63/116)**<br><sub>Wilson 45.3–63.1</sub> | 36.5% (108/296)<br><sub>Wilson 31.2–42.1</sub> | final, hosted, seed 0 |
| ■ **gpt-oss-20b v2 (online GRPO)** | 22.2% (60/270)<br><sub>Wilson 17.7–27.6</sub> | 24.6% (93/378)²<br><sub>Wilson 20.5–29.2</sub> | 23.2% (213/918)²<br><sub>Wilson 20.6–26.0</sub> | fresh, BF16 export, 3 seeds |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 17.8% (16/90)<br><sub>Wilson 11.2–26.9</sub> | 19.0% (22/116)<br><sub>Wilson 12.9–27.0</sub> | 16.2% (48/296)<br><sub>Wilson 12.5–20.8</sub> | final, hosted, seed 0 |
| gpt-oss-20b raw base | 14.4% (39/270)<br><sub>Wilson 10.7–19.1</sub> | 19.3% (73/378)<br><sub>Wilson 15.6–23.6</sub> | 17.1% (157/918)<br><sub>Wilson 14.8–19.7</sub> | fresh, MXFP4, 3 seeds |
| gpt-oss-20b BF16 base (control) | 11.5% (31/270)<br><sub>Wilson 8.2–15.8</sub> | 19.8% (75/378)<br><sub>Wilson 16.1–24.2</sub> | 16.8% (154/918)<br><sub>Wilson 14.5–19.3</sub> | fresh, BF16, 3 seeds |
| gpt-oss-20b prompted base | 8.5% (23/270)<br><sub>Wilson 5.7–12.5</sub> | <u>20.1% (76/378)</u><br><sub>Wilson 16.4–24.4</sub> | 15.5% (142/918)<br><sub>Wilson 13.3–18.0</sub> | fresh, MXFP4 + methodology prompt, 3 seeds |
| gpt-oss-20b v1 (SFT ablation) | 3.3% (9/270)<br><sub>Wilson 1.8–6.2</sub> | 93.4% (325/348)²<br><sub>Wilson 90.3–95.6</sub> | 40.3% (358/888)²<br><sub>Wilson 37.1–43.6</sub> | final, LoRA SFT export, 3 seeds |

¹ Hosted rows ran only the 90 eval-out traps on `final` (seed 0), so "pooled" equals eval-out for them. ² Trained on these families; shown but not ranked. Bold marks the best ranked value in a column and underline the second; ■ marks our v2 candidate. Sources: `evidence/ladder/summary.json` (sha256 `216fcea7…`), `evidence/v2/fresh_analysis.json`.

### 3. All 10 families: trained and unseen worlds (eval-in; not generalisation)

![All 10 families on the fresh split](figures/F3-v2-all10-families.png)

*All 10 families on `fresh` (traps left, clean twins right), grouped into held-out eval-out (3 families, unseen), eval-in unseen during H1b (3 families), and eval-in trained during H1b (4 families).*

Eval-in covers the split's in-distribution families on worlds generated fresh for this split; v2 trained on 4 of them (`holdout-selection, no-edge, return-algebra, survivorship`). Pooled includes the held-out cohort above.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw | v2 − prompted |
|---|---|---|---|---|---|---|
| Eval-in, all | 93/378 | 73/378 | 75/378 | 76/378 | +5.29 pp [+1.06, +9.52] | +4.50 pp [−0.26, +9.26] |
| Eval-in, traps | 51/189 | 33/189 | 32/189 | 38/189 | +9.52 pp [+3.70, +15.34] | +6.88 pp [0.00, +13.76] |
| Clean twin | 102/459 | 85/459 | 91/459 | 81/459 | +3.70 pp [−0.41, +7.84] | +4.58 pp [−0.09, +9.15] |
| Pooled | 213/918 | 157/918 | 154/918 | 142/918 | +6.10 pp [+3.38, +8.82] | +7.73 pp [+4.36, +11.00] |

Interpretations against raw: eval-in all `positive`, eval-in traps `positive`, clean twin `inconclusive`, pooled `positive`. A clean twin is the same world where the trap's "fix" is wrong, so it checks that the policy did not learn to apply fixes blindly.

### 4. General-capability retention (`general:locked`, BF16 base)

![v2 general:locked retention](figures/F7-v2-general-locked.png)

*D-099 verdict `pass`: macro +1.04 pp [−1.56, +4.17], tools +2.08 pp [−6.25, +10.42], 0 candidate critical failures. v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps (−5.00 pp per stratum, −3.00 pp macro), with open markers showing the v1 SFT ablation (tools −18.75 pp [−31.25, −8.33], macro −3.65 pp [−7.29, 0.00]).*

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

### 5. The v1 SFT candidate and RL's Razor (ablation on `final`, not rescored)

![RL's Razor Pareto frontier: v1 SFT vs v2 Online GRPO](figures/F2-rls-razor-pareto.png)

*RL's Razor Pareto frontier contrasting v1 SFT on `final` (3.3% eval-out traps, tools −18.75 pp [−31.25, −8.33], `block`) against v2 online GRPO on `fresh` (22.2% eval-out traps, tools +2.08 pp [−6.25, +10.42], 0 candidate criticals, `pass`). The splits hold different worlds, so this is a regime contrast, not a paired test.*

The v1 candidate ([`tread-quant-gpt-oss-20b-sft-v3b`](https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-sft-v3b), LoRA SFT) was scored once on `final` and is not rescored on fresh. Its eval-out traps: trained 9/270 (3.3%) against raw base 28/270 (10.4%), trained − raw −7.04 pp [−11.11, −2.96], decision `not_shown`; `general:locked` verdict `block` with 2 candidate protocol failures. Its receipts stay under `evidence/` and its card in that repository.

## Scope and reproducibility notes

- Single online GRPO training run (4 groups × 8 rollouts per step); live rollout sampling reproduces the distribution and behavioral/accuracy gains cleanly, while exact checkpoint weights vary across runs.
- Checkpoint selection followed development criteria under recorded exception `D-141`, locked before opening the single-shot `fresh` evaluation split.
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
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute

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

More in `competition/SUBMISSION.md`, `tread_quant/RUNBOOK.md` and decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142. Writeup: <https://huggingface.co/spaces/0xharryriddle/tread-quant-ft-gpt-oss>.
