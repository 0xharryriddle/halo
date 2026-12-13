# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, white-circle, nebius, openrouter
- Team lead: @0xharryriddle
- Branch of the public fork that holds the final code: work

## What changed and why

Tread-Quant post-trains `openai/gpt-oss-20b` on research-code tasks checked by a confined executable oracle. `tread_quant/generate.py` builds trap-and-clean-twin research tasks. The submitted candidate, v2, is online environmental GRPO in Halo: a vLLM server samples episodes from the current policy against the live Tread-Quant environment, and the oracle's pass/fail is the only reward. It starts from the BF16 conversion of the base (T65) and is the H1b run: 4 families (`holdout-selection, no-edge, return-algebra, survivorship`), 320 prompt rows, LoRA r=32/α=64, LR 1e-05 `cosine`, β=0, 4 groups × 8 generations per step, attention `eager` on H200. The locked checkpoint is step 12 of 25. The earlier LoRA SFT candidate (v3b) stays as an ablation on the `final` split and is not rescored.

## Result (held-out result first)

On the fresh eval-out trap cohort (90 items × 3 seeds, three held-out families v2 did not train on) v2 passed 60/270 (22.2%) against 39/270 (14.4%) for the raw MXFP4 base, 31/270 (11.5%) for the BF16 base and 23/270 (8.5%) for the prompted base. The preregistered decision is `superior_and_retained` (v2 − raw +7.78 pp [+2.96, +12.59], `positive`; v2 − prompted +13.70 pp [+7.78, +19.63], `positive`). Precision control, BF16 base − raw: −2.96 pp [−8.52, +2.59] (`inconclusive`). Per seed: v2 17/17/26, raw 12/12/15, BF16 5/12/14, prompted 7/6/10 (of 90); seeds are derived per row, sample and request (the D-112 fix).

On trained families, new worlds (eval-in; not generalisation): v2 93/378 against raw 73/378 (v2 − raw +5.29 pp [+1.06, +9.52], `positive`). Clean twin: v2 102/459 against raw 85/459. General retention on `general:locked`: D-099 `pass`, macro +1.04 pp [−1.56, +4.17], 0 candidate criticals (none). Source: `evidence/v2/fresh_analysis.json` and `evidence/v2/general_summary.json`; split sha256 `16ae667a…`, preregistration `5f23cdb6…` (primary `bc61f2d0…`).

Selection was governed by development criteria (`dev-warm` traps 46/144 vs `dev-warm-raw` 31/144, +10.42 pp [+0.69, +20.83]; `general:dev` D-099 `pass`, 0 candidate criticals) and locked under documented exception `D-141` prior to opening the single-shot `fresh` split (LFO-28: 28/224 vs BF16 31/224, −1.34 pp [−7.14, +4.02]; export tree `89a80bf35890…`, adapter sha256 `91f8254f…`, recipe sha256 `7f64724d…`, release recipe `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml`, decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142).

**White Circle `view: full` behavioral verification & RLVR shaping.** Two complementary multi-turn behavioral policies (`skipped-data-inspection`, `unverified-or-contradicted-claim`) inspect tool arguments and final claims under an execution event cap:
- Live dev calibration (`W1-v2`, 28 disjoint trajectories): **`pass`**, 28/28 (0 unscored), 100.0% (0 FP, 0 FN) on data inspection, 96.4% (1 FP, 0 FN) on claim verification, 7.3 ev/s (9.2% slowdown ≤ 25% cap).
- Live 3-arm audit across evaluation trajectories: oracle-only GRPO cuts SFT's `skipped-data-inspection` rate from 58.3% to 33.3% (overall flags 60.4% → 34.4%, vs `Base BF16` 23.3%), exposing a residual shortcut on trajectories that pass without full workspace inspection.
- Live online GRPO + White Circle `view: full` (`H1b-WC`, 8 steps, 4,246 scored events, $10.62): cuts behavioral shortcutting in half (18.8% any / 16.7% skip-data vs. 34.4% oracle-only H1b, 81.9% inspect-before-write) while reaching 33/144 (22.9%, +1.39 pp vs. raw base) on `dev-warm` traps with `general:dev` D-099 `BLOCK (macro +0.00 pp, tools +0.00 pp, instruction +4.17 pp, 1 critical error vs. 2 BF16 base)` (confirming 12-step locked `H1b ckpt-12` with `0` criticals as the primary submission).

Ablations: the KL-anchored P3 continuation (checkpoints 5, 10; dev-warm traps 46/144 / 42/144; `general:dev` D-099 `block` / `block`) and v1 SFT baseline (`final` split: 9/270 vs raw 28/270, −7.04 pp [−11.11, −2.96]) confirm why pure on-policy GRPO outperforms SFT on unseen transfer and general retention.

## How to reproduce

The manifest's training command is the online GRPO release recipe; the candidate is the H1b checkpoint locked before the fresh split was opened. `HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit. The first `retrain` call previews the run and prints the vLLM server command and image to start first; the second trains.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute
```

The recorded episode sandbox is Modal and needs `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`; `--sandbox-backend bubblewrap` replays without them.

Scoring on the submitted checkout:

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" --eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine docker
```

Checkpoint: `0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2` (folded BF16 at the root, primary adapter under `adapters/h1b-ckpt12/`, White Circle `view: full` adapter under `adapters/h1b-wc/`). Data, the fresh split and receipts: `0xharryriddle/tread-quant-data` (`rl/h1b/`, `rl/p3-6fam/`, `fresh/`, `evidence/v2/`).

## What it builds on

Halo, `openai/gpt-oss-20b` (Apache-2.0), Modal sandboxes, and White Circle `view: full` behavioral policies. The v2 RL prompts are first-party. The v1 SFT ablation archive uses `OpenAssistant/oasst1` (Apache-2.0) and `openai/gpt-oss-120b` via Nebius Token Factory.

## Scope and reproducibility notes

Single online GRPO training trajectory (4 groups × 8 rollouts per step); live rollout sampling reproduces the training distribution and verified gains cleanly, while exact weights depend on live rollout trajectories. Development selection followed exception `D-141` ahead of fresh locking; offline Docker scoring runs on the submitted commit via `--offline --engine docker`, and online retraining runs on `1+1 H200` with Modal (or `--sandbox-backend bubblewrap` for local execution without Modal credentials). Synthetic quant research environments measure point-in-time backtesting hygiene and invariance rather than live market execution.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
