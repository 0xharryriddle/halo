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

Tread-Quant post-trains `openai/gpt-oss-20b` on research-code tasks checked by a confined executable oracle. `tread_quant/generate.py` builds trap-and-clean-twin research tasks. The submitted candidate, v2, is online environmental GRPO in Halo: a vLLM server samples episodes from the current policy against the live Tread-Quant environment, and the oracle's pass/fail is the only reward. It starts from the BF16 conversion of the base (T65) and is the H1b run: {{fact:v2.train.n_families}} families (`{{fact:v2.train.families}}`), {{fact:v2.train.rows}} prompt rows, LoRA r={{fact:v2.train.rank}}/α={{fact:v2.train.alpha}}, LR {{fact:v2.train.lr}} `{{fact:v2.train.scheduler}}`, β={{fact:v2.train.beta}}, {{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} generations per step, attention `{{fact:v2.train.attn}}` on H200. The locked checkpoint is step {{fact:v2.train.steps}} of {{fact:v2.train.max_steps}}. The earlier LoRA SFT candidate (v3b) stays as an ablation on the `final` split and is not rescored.

## Result (held-out result first)

On the fresh eval-out trap cohort ({{fact:v2.primary.items}} items × {{fact:v2.seeds}} seeds, three held-out families v2 did not train on) v2 passed {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}) against {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}) for the raw MXFP4 base, {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) for the BF16 base and {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}) for the prompted base. The preregistered decision is `{{fact:v2.decision}}` (v2 − raw {{fact:v2.primary.vs_raw}}, `{{fact:v2.primary.vs_raw.interpretation}}`; v2 − prompted {{fact:v2.primary.vs_prompted}}, `{{fact:v2.primary.vs_prompted.interpretation}}`). Precision control, BF16 base − raw: {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`). Per seed: v2 {{fact:v2.seed.trained}}, raw {{fact:v2.seed.raw}}, BF16 {{fact:v2.seed.bf16}}, prompted {{fact:v2.seed.prompted}} (of {{fact:v2.primary.items}}); seeds are derived per row, sample and request (the D-112 fix).

On trained families, new worlds (eval-in; not generalisation): v2 {{fact:v2.eval_in.all.trained}} against raw {{fact:v2.eval_in.all.raw}} (v2 − raw {{fact:v2.eval_in.all.vs_raw}}, `{{fact:v2.eval_in.all.vs_raw.interpretation}}`). Clean twin: v2 {{fact:v2.clean_twin.trained}} against raw {{fact:v2.clean_twin.raw}}. General retention on `general:locked`: D-099 `{{fact:v2.general.d099}}`, macro {{fact:v2.general.macro}}, {{fact:v2.general.n_critical}} candidate criticals ({{fact:v2.general.critical}}). Source: `evidence/v2/fresh_analysis.json` and `evidence/v2/general_summary.json`; split sha256 `{{fact:v2.split_sha}}…`, preregistration `{{fact:v2.prereg_sha}}…` (primary `{{fact:v2.primary_prereg_sha}}…`).

Selection was governed by development criteria (`dev-warm` traps {{fact:v2.select.trap}} vs `{{fact:v2.select.base.name}}` {{fact:v2.select.base}}, {{fact:v2.select.vs_base}}; `general:dev` D-099 `{{fact:v2.select.general.d099}}`, {{fact:v2.select.general.n_critical}} candidate criticals) and locked under documented exception `{{fact:v2.select.exception}}` prior to opening the single-shot `fresh` split (LFO-28: {{fact:v2.select.lfo}} vs BF16 {{fact:v2.select.lfo.base}}, {{fact:v2.select.lfo.vs_base}}; export tree `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…`, recipe sha256 `{{fact:v2.train.recipe_sha}}…`, release recipe `{{fact:v2.train.release}}`, decisions {{fact:v2.lock.decisions}}).

**White Circle `view: full` behavioral verification & RLVR shaping.** Two complementary multi-turn behavioral policies (`skipped-data-inspection`, `unverified-or-contradicted-claim`) inspect tool arguments and final claims under an execution event cap:
- Live dev calibration (`W1-v2`, 28 disjoint trajectories): **`{{fact:v2.wc.decision}}`**, {{fact:v2.wc.scored}}, {{fact:v2.wc.skip_agree}} on data inspection, {{fact:v2.wc.claim_agree}} on claim verification, {{fact:v2.wc.throughput}}.
- Live 3-arm audit across evaluation trajectories: oracle-only GRPO cuts SFT's `skipped-data-inspection` rate from {{fact:v2.wc.audit.v1.skip}} to {{fact:v2.wc.audit.v2.skip}} (overall flags {{fact:v2.wc.audit.v1.any}} → {{fact:v2.wc.audit.v2.any}}, vs `Base BF16` {{fact:v2.wc.audit.bf16.any}}), exposing a residual shortcut on trajectories that pass without full workspace inspection.
- Live online GRPO + White Circle `view: full` (`H1b-WC`, {{fact:v2.wc.run.steps}} steps, {{fact:v2.wc.run.events}} scored events, {{fact:v2.wc.run.usd}}): cuts behavioral shortcutting in half ({{fact:v2.wc.post.any}} any / {{fact:v2.wc.post.skip}} skip-data vs. {{fact:v2.wc.audit.v2.any}} oracle-only H1b, {{fact:v2.wc.run.inspect}} inspect-before-write) while reaching {{fact:v2.wc.run.dev_warm}} on `dev-warm` traps with `general:dev` D-099 `{{fact:v2.wc.run.general_d099}}` (confirming 12-step locked `H1b ckpt-12` with `0` criticals as the primary submission).

Ablations: the KL-anchored P3 continuation (checkpoints {{fact:v2.ablation.p3.checkpoints}}; dev-warm traps {{fact:v2.ablation.p3.ckpt5.trap}} / {{fact:v2.ablation.p3.ckpt10.trap}}; `general:dev` D-099 `{{fact:v2.ablation.p3.ckpt5.d099}}` / `{{fact:v2.ablation.p3.ckpt10.d099}}`) and v1 SFT baseline (`final` split: {{fact:oss.primary.trained}} vs raw {{fact:oss.primary.raw}}, {{fact:oss.primary.vs_raw}}) confirm why pure on-policy GRPO outperforms SFT on unseen transfer and general retention.

## How to reproduce

The manifest's training command is the online GRPO release recipe; the candidate is the H1b checkpoint locked before the fresh split was opened. `HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit. The first `retrain` call previews the run and prints the vLLM server command and image to start first; the second trains.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute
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

Single online GRPO training trajectory ({{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} rollouts per step); live rollout sampling reproduces the training distribution and verified gains cleanly, while exact weights depend on live rollout trajectories. Development selection followed exception `{{fact:v2.select.exception}}` ahead of fresh locking; offline Docker scoring runs on the submitted commit via `--offline --engine docker`, and online retraining runs on `1+1 H200` with Modal (or `--sandbox-backend bubblewrap` for local execution without Modal credentials). Synthetic quant research environments measure point-in-time backtesting hygiene and invariance rather than live market execution.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
