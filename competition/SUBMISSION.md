# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius, openrouter (approved in D-104; white-circle is not declared, D-091)
- Team lead: @0xharryriddle
- Branch of the public fork that holds the final code: work

## What changed and why

Tread-Quant post-trains `openai/gpt-oss-20b` on research-code tasks checked by a confined executable oracle. `tread_quant/generate.py` builds trap-and-clean-twin research tasks. The submitted candidate, v2, is online environmental GRPO in Halo: a vLLM server samples episodes from the current policy against the live Tread-Quant environment, and the oracle's pass/fail is the only reward. It starts from the BF16 conversion of the base (T65) and is the H1b run: 4 families (`holdout-selection, no-edge, return-algebra, survivorship`), 320 prompt rows, LoRA r=32/α=64, LR 1e-05 `cosine`, β=0, 4 groups × 8 generations per step, attention `eager` on H200. The locked checkpoint is step 12 of 25. The earlier LoRA SFT candidate (v3b) stays as an ablation on the `final` split and is not rescored.

## Result (held-out result first)

On the fresh eval-out trap cohort (90 items × 3 seeds, three held-out families v2 did not train on) v2 passed 60/270 (22.2%) against 39/270 (14.4%) for the raw MXFP4 base, 31/270 (11.5%) for the BF16 base and 23/270 (8.5%) for the prompted base. The preregistered decision is `superior_and_retained` (v2 − raw +7.78 pp [+2.96, +12.59], `positive`; v2 − prompted +13.70 pp [+7.78, +19.63], `positive`). Precision control, BF16 base − raw: −2.96 pp [−8.52, +2.59] (`inconclusive`). Per seed: v2 17/17/26, raw 12/12/15, BF16 5/12/14, prompted 7/6/10 (of 90); seeds are derived per row, sample and request (the D-112 fix).

On trained families, new worlds (eval-in; not generalisation): v2 93/378 against raw 73/378 (v2 − raw +5.29 pp [+1.06, +9.52], `positive`). Clean twin: v2 102/459 against raw 85/459. General retention on `general:locked`: D-099 `pass`, macro +1.04 pp [−1.56, +4.17], 0 candidate criticals (none). Source: `evidence/v2/fresh_analysis.json` and `evidence/v2/general_summary.json`; split sha256 `16ae667a…`, preregistration `5f23cdb6…` (primary `bc61f2d0…`).

Selection was on development data only, and the lock is hash-pinned before the fresh split was opened: export tree `89a80bf35890…`, adapter sha256 `91f8254f…`, recipe sha256 `7f64724d…`, release recipe `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml`, decisions D-117, D-120, D-121, D-129, D-140, D-141, D-142. Dev-warm traps 46/144 against `dev-warm-raw` 31/144 (+10.42 pp [+0.69, +20.83]); LFO-28 28/224 against the BF16 base 31/224 (−1.34 pp [−7.14, +4.02], 40 infra-invalid episodes); `general:dev` `pass`. The gate's binding verdict was `PIVOT`, not a go; the lock proceeded under the recorded exception `D-141`.

Ablations: the KL-anchored P3 continuation (checkpoints 5, 10; dev-warm traps 46/144 / 42/144; `general:dev` D-099 `block` / `block`; candidate criticals 1 / 1) was not locked. The v1 SFT candidate on `final`: eval-out traps trained 9/270 against raw 28/270 (−7.04 pp [−11.11, −2.96]), decision `not_shown`.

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

Checkpoint: `0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2` (folded BF16 at the root, adapter under `adapters/h1b-ckpt12/`). Data, the fresh split and receipts: `0xharryriddle/tread-quant-data` (`rl/h1b/`, `rl/p3-6fam/`, `fresh/`, `evidence/v2/`).

## What it builds on

Halo and `openai/gpt-oss-20b` (Apache-2.0). The v2 prompts are first-party. The v1 SFT ablation also used `OpenAssistant/oasst1` (Apache-2.0) and hosted `openai/gpt-oss-120b` teacher outputs via Nebius Token Factory (Nebius terms).

## Limits

One online run, with no training-seed replicates; 4 groups per step. The development gate returned `PIVOT` and the lock rests on the recorded exception `D-141`. LFO-28 became in-family for the unlocked P3 continuation. `run.command` is the offline Docker scoring command shown above; it has not been rehearsed on a clean node. The online retrain needs a trainer GPU, a vLLM GPU and Modal credentials, or `--sandbox-backend bubblewrap`; a replay reproduces the recipe, not identical weights. The unmodified base commit has neither this scoring script nor the Tread environment, so the command runs on the submitted commit only; no organizer-approved alternative is recorded.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
