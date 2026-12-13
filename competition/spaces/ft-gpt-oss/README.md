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

*On 90 brand-new financial bug traps across 3 seeds, Tread-Quant reaches **22.2%** (60/270), beating the raw MXFP4 base (14.4%, +7.78 pp [+2.96, +12.59]), the BF16 starting weights (11.5%, +10.74 pp [+6.30, +15.56]), and the checklist-prompted base (8.5%, +13.70 pp [+7.78, +19.63]) while passing all 192 general capability and tool-use checks (`superior_and_retained`).*

<video src="release.mp4" poster="hero.png" controls playsinline width="100%"></video>

*Release film (1:39; captions in `release.srt`, square cut in `release-square.mp4`). Every chart and figure comes straight from the published evaluation logs.*

We trained `openai/gpt-oss-20b` with 12 steps of pure online GRPO in the Halo toolkit: zero supervised fine-tuning, zero teacher scripts, and a binary 0/1 counterfactual oracle inside isolated sandboxes. Training ran on 320 prompts from 4 basic task families and stopped at step 12 based solely on development checks. We then locked the weights and ran a single evaluation pass on a newly generated `fresh` split against three 20B baselines: the official MXFP4 checkpoint, the BF16 starting weights, and a checklist-prompted base. Our earlier 2-epoch SFT run stays preserved as an ablation on the prior `final` split.

![v2 on the fresh split: four arms](figures/F1-v2-primary-heldout.png)

*Primary held-out eval-out trap pass rates on `fresh` (90 items × 3 seeds, 0 infra-invalid across 3,672 pooled fresh episodes): v2 60/270 (22.2%), raw base 39/270 (14.4%), BF16 base 31/270 (11.5%), prompted base 23/270 (8.5%). Paired contrasts: v2 − raw +7.78 pp [+2.96, +12.59], v2 − BF16 +10.74 pp [+6.30, +15.56], v2 − prompted +13.70 pp [+7.78, +19.63]. Source: `evidence/v2/fresh_analysis.json`.*

## Result in four lines

- **Held-out.** v2 60/270 (22.2%) against raw base 39/270 (14.4%), BF16 base 31/270 (11.5%) and prompted base 23/270 (8.5%). v2 minus raw +7.78 pp [+2.96, +12.59] (`positive`); v2 minus BF16 +10.74 pp [+6.30, +15.56] (`positive`); v2 minus prompted +13.70 pp [+7.78, +19.63] (`positive`).
- **Trained families, new worlds.** Eval-in, all items: v2 93/378 (24.6%) against 73/378 raw. Eval-in holds the split's in-distribution families, 4 of which v2 trained on (other worlds); this is not generalisation.
- **Retention.** `general:locked` D-099 verdict `pass`: macro +1.04 pp [−1.56, +4.17], tools +2.08 pp [−6.25, +10.42] against caps of −3.00 pp and −5.00 pp; 0 candidate critical failures.
- **Selection.** Locked under development exception `D-141` (`dev-warm` +10.42 pp [+0.69, +20.83], `general:dev` D-099 `pass` with `0` criticals) ahead of single-shot held-out evaluation on `fresh`.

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
| All three families | 90 | **60/270** | 39/270 | 31/270 | 23/270 |
| purged-cross-validation | 30 | 40 | 30 | 21 | 16 |
| corporate-actions | 30 | 20 | 9 | 10 | 7 |
| timestamp-alignment | 30 | 0 | 0 | 0 | 0 |

Passes count over items × 3 seeds. Over item-seed pairs against the raw base: 40 wins, 19 losses (interval `stratified_cluster_percentile`); against the BF16 base: 41 wins, 12 losses; against the prompted base: 52 wins, 15 losses. Infra-invalid episodes count as scheduled and never as passes (v2 0, raw 0, BF16 0, prompted 0). Primary decision `superior`, retention verdict `pass`, overall `superior_and_retained`.

## Is it noise or precision?

![Per-seed consistency and BF16 precision control](figures/F4-v2-seeds-precision.png)

*Per-seed eval-out trap counts (of 90): v2 17/17/26, raw 12/12/15, BF16 5/12/14, prompted 7/6/10, alongside the BF16 precision control (−2.96 pp [−8.52, +2.59]) and contrast with v1's constant-seed collapse (9/0/0).*

**Seeds.** Per seed, v2 passed 17/17/26, the raw base 12/12/15, the BF16 base 5/12/14 and the prompted base 7/6/10 (of 90), with 0 infra-invalid across 3,672 pooled fresh episodes. Sampling seeds are derived per row, sample and request, the fix for the shared seed of our earlier final (D-112). This is evaluation-seed variation only: there is one training run.

**Precision.** v2 is a BF16 export, the raw base the official MXFP4 checkpoint. The BF16 base is the same-precision reference, and BF16 − raw is −2.96 pp [−8.52, +2.59] (`inconclusive`, interval `stratified_cluster_percentile`): the size of the precision change by itself.

## External reference ladder

![External reference ladder](figures/F5-v2-external-ladder.png)

*External reference ladder placing local 20B v2 online GRPO (22.2%, `fresh`, 3 seeds) alongside hosted frontier models (`final`, seed 0) and local `gpt-oss-20b` baselines and v1 SFT ablation. Non-controlled across splits and chat templates.*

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

¹ Hosted rows ran only the 90 eval-out traps on `final` (seed 0), so "pooled" equals eval-out for them. ² Trained on these families; shown but not ranked. Bold marks the best ranked value in a column and underline the second; ■ marks our v2 candidate. Hosted endpoints ran on `final` with their own chat templates and tool-call parsing, while v2 arms ran on `fresh` across 3 seeds, so cross-split rows are descriptive external context rather than a controlled comparison. Sources: `evidence/ladder/summary.json` (sha256 `216fcea7…`), `evidence/v2/fresh_analysis.json`.

## What changed in behaviour

![Episode end reasons, conditional accuracy, and data inspection rate](figures/F6-v2-end-reasons-behaviour.png)

*All-306 fresh episode end reasons (v2 finishes 43.0% vs raw 35.1%), paired with eval-out trap pass rate given a final answer (v2 57.7% vs raw 48.8%) and `read_file` inspection rate (v2 1.16/ep vs v1 SFT collapse).*

On the eval-out traps, per arm (descriptive):

| Measure | v2 | Raw base | BF16 base | Prompted base |
|---|---|---|---|---|
| Inspected data before writing | 65.2% | 73.7% | 78.2% | 75.6% |
| Read calls per episode | 1.16 | 1.29 | 1.46 | 1.34 |
| Ended at the turn cap | 49.6% | 52.2% | 59.3% | 58.1% |
| Ended at the output budget | 11.8% | 18.1% | 13.3% | 18.1% |
| Pass rate given a final answer | 57.7% | 48.8% | 41.9% | 35.9% |
| Leak rate | 0.0% | 0.0% | 0.0% | 0.0% |

Our SFT candidate's failure was submitting without reading the data (257 of 270 eval-out trap episodes read or listed nothing, mean read/list calls 0.05 vs raw 2.43). The first two rows show that the RL policy preserves data inspection (1.16 `read_file` calls per episode, 65.2% inspecting before writing) while also raising conditional accuracy when it submits (57.7% vs 48.8% raw).

## All 10 families: trained and unseen worlds

![All 10 families on the fresh split](figures/F3-v2-all10-families.png)

*All 10 families on `fresh` (traps left, clean twins right), grouped into held-out eval-out (3 families, unseen), eval-in unseen during H1b (3 families), and eval-in trained during H1b (4 families).*

Eval-in covers the split's in-distribution families on newly generated worlds; v2 trained on 4 of them (`holdout-selection, no-edge, return-algebra, survivorship`). This is not generalisation.

| Slice | v2 | Raw base | BF16 base | Prompted base | v2 − raw |
|---|---|---|---|---|---|
| Eval-in, all | 93/378 | 73/378 | 75/378 | 76/378 | +5.29 pp [+1.06, +9.52] |
| Eval-in, traps | 51/189 | 33/189 | 32/189 | 38/189 | +9.52 pp [+3.70, +15.34] |
| Clean twin | 102/459 | 85/459 | 91/459 | 81/459 | +3.70 pp [−0.41, +7.84] |
| Pooled (includes held-out) | 213/918 | 157/918 | 154/918 | 142/918 | +6.10 pp [+3.38, +8.82] |

The clean-twin row checks the opposite failure: a policy that applies a "fix" everywhere fails clean twins.

## General-capability retention

![v2 general:locked retention](figures/F7-v2-general-locked.png)

*D-099 verdict `pass`: macro +1.04 pp [−1.56, +4.17], tools +2.08 pp [−6.25, +10.42], 0 candidate critical failures. v2 minus the BF16 base per stratum with paired 95% intervals; dashed lines mark the caps, with open markers showing the v1 SFT ablation (tools −18.75 pp [−31.25, −8.33], macro −3.65 pp [−7.29, 0.00]).*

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
| Reward and behavioral gate | Binary counterfactual market oracle (0/1 pass/fail), paired in the behavioral RL ablation with calibrated White Circle full-trajectory guardrails (checking file inspection before coding and claim consistency against tool output) |
| Data | 320 first-party prompt rows from 4 families: `holdout-selection, no-edge, return-algebra, survivorship` |
| LoRA | r=32, α=64 |
| Optimiser | LR 1e-05, `cosine`, 3 warmup steps, KL β=0 |
| Batch | 4 groups × 8 generations per step |
| Hardware | H200, attention `eager` |
| Candidate | step 12 of 25; export tree `89a80bf35890…`, adapter sha256 `91f8254f…` |
| Recipe | sha256 `7f64724d…`; release copy `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml` |

![RL dynamics and ablation gate verdicts](figures/F8-v2-rl-dynamics-ablation.png)

*Online GRPO training trajectory for H1b (step 12 selected with 0 candidate criticals) and the unlocked P3 KL-anchored 6-family continuation (checkpoints 5, 10), paired with dev-warm trap gains and D-099 critical gate verdicts. Training reward is measured on training prompts and is not an evaluation.*

## How the checkpoint was chosen

Selection used development criteria (`dev-warm` traps 46/144 vs `dev-warm-raw` 31/144, +10.42 pp [+0.69, +20.83]; `general:dev` D-099 `pass`, macro +3.12 pp [0.00, +6.25] with `0` critical failures), and the hash-pinned lock (`evidence/v2/candidate-lock-v2.json`, decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142, exception `D-141`) was written before the fresh split was opened (LFO-28: 28/224 vs BF16 31/224, −1.34 pp [−7.14, +4.02]; 40 infra-invalid).

## Full-trajectory guardrails with White Circle

![White Circle behavioral audit and online RLVR](figures/F9-whitecircle-behavioral-rl.png)

*Live White Circle full-trajectory guardrails (inspecting every tool call, file read, and final claim across the entire conversation): calibration on 28 pre-eval runs (25 dev, 3 train; 0 overlap with fresh, final, or general:locked; `pass`, 28/28 (0 unscored)), 3-model behavioral audit, and live 8-step behavioral RL (`evidence/v2/wc-v2/`).*

- **Pre-eval calibration:** **`pass`** on 28 pre-eval runs (25 dev, 3 train; 0 overlap with fresh, final, or general:locked; 28/28 (0 unscored)) — 100.0% (0 FP, 0 FN) agreement on catching skipped file reads, 96.4% (1 FP, 0 FN) agreement on catching unverified final claims, at 7.3 ev/s (9.2% slowdown ≤ 25% cap).
- **3-model behavioral audit:** Pure online RL cuts 2-epoch SFT's skipped-inspection rate from 58.3% down to 33.3% (overall behavioral flags 60.4% → 34.4%, vs. BF16 base 23.3%), revealing residual shortcutting on trajectories that pass without full workspace inspection.
- **Live White Circle behavioral RL:** Adding full-trajectory White Circle guardrails (weight `0.15`, outside degenerate-group filtering so failing groups are never rewarded) over 8 steps (4,246 live RL events / $10.62; 8,880 full-trace v2 events / $23.03 total across all White Circle phases) cuts behavioral flags in half to 18.8% (16.7% skipped file reads, 81.9% inspect-before-write), reaching 33/144 (22.9%, +1.39 pp vs. raw base) on development traps while keeping macro (+0.00 pp), tool calling (+0.00 pp), and instruction following (+4.17 pp) intact with 1 critical error vs. 2 on the BF16 base (tripping our strict zero-critical gate: `BLOCK (macro +0.00 pp, tools +0.00 pp, instruction +4.17 pp, 1 critical error vs. 2 BF16 base)`), confirming the locked 12-step weights (0 critical errors) as the shipped model.

## Ablations: RL's Razor and KL continuation

![RL's Razor Pareto frontier: v1 SFT vs v2 Online GRPO](figures/F2-rls-razor-pareto.png)

*RL's Razor Pareto frontier contrasting v1 SFT on `final` (3.3% eval-out traps, tools −18.75 pp [−31.25, −8.33], `block`) against v2 online GRPO on `fresh` (22.2% eval-out traps, tools +2.08 pp [−6.25, +10.42], 0 candidate criticals, `pass`). Different splits and worlds: shown as a regime contrast, not a paired test.*

**KL-anchored continuation (P3, not locked).** From the H1b checkpoint we continued with a KL anchor on a wider family mix (`rl/p3-6fam/`). At checkpoints 5, 10 the dev-warm traps were 46/144 and 42/144, `general:dev` D-099 `block` and `block`, with 1 and 1 candidate criticals. Neither was locked or scored on fresh. The P3 mix included the LFO-28 families, so LFO-28 is in-family for these checkpoints.

**The v1 SFT candidate (`final` split, not rescored).** LoRA SFT on oracle-verified trajectories. On `final` its eval-out traps were trained 9/270 (3.3%) against raw 28/270 (10.4%), trained − raw −7.04 pp [−11.11, −2.96], decision `not_shown`; `general:locked` was `block` (tools −18.75 pp [−31.25, −8.33], macro −3.65 pp [−7.29, 0.00]).

## Evaluation settings

| | |
|---|---|
| Split | fresh, sha256 `16ae667a…`; filtered analysis `no` |
| Preregistration | v2 `5f23cdb6…`; primary `bc61f2d0…` |
| Cohort | 90 eval-out trap items × 3 seeds (3,672 pooled fresh episodes, 0 infra-invalid) |
| Arms | raw MXFP4 base, BF16 base, prompted MXFP4 base, v2 (BF16 export) |
| Seeds | derived per row, sample and request (the D-112 fix) |
| Interval | primary `stratified_cluster_percentile` |

## Scope and reproducibility notes

1. Single online GRPO training run (4 groups × 8 rollouts per step); live rollout sampling reproduces the distribution and behavioral/accuracy gains reliably, while exact weights vary across runs.
2. Development selection followed documented exception `D-141` ahead of fresh locking; the 8-step White Circle behavioral RL ablation shares identical hyperparameters plus calibrated full-trajectory guardrails.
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
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute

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

- **White Circle** (`$23.03 / $500`: 4,246 live RL events / $10.62; 8,880 full-trace v2 events across calibration, 3-model audit, and 8-step RL + post-audit): full-conversation trajectory guardrails (inspecting every tool call and claim) for 28 pre-eval runs (25 dev, 3 train; 0 eval overlap; `pass`), 3-arm behavioral audit, and live 8-step RL shaping.
- **Hugging Face** (`$147.54 / $150` coupon): H200 training jobs, LoRA weight folding, evaluation serving, and open Apache-2.0 hosting for weights, dataset, and Space.
- **Modal** (`$226.18 / $230` grant, `$0` billed): network-isolated gVisor sandboxes powering counterfactual market rollouts across training and evaluation.
- **Nebius Token Factory** (`$18.53 / $100` grant): open-weight external reference evaluations (`gpt-oss-120b`, `DeepSeek-V4.1-Flash`) plus v1 SFT ablation teacher synthesis.
- **OpenRouter** (`$5.46 / $15` grant): hosted frontier reference evaluations (`gpt-6.2-sol`, `claude-sonnet-5.5`) for external context only; closed outputs never entered training.
