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

Tread-Quant post-trains `openai/gpt-oss-20b` on research-code tasks checked by a confined executable oracle. `tread_quant/generate.py` builds trap-and-clean-twin research tasks. The submitted candidate, v2, is online environmental GRPO in Halo: a vLLM server samples episodes from the current policy against the live Tread-Quant environment, and the oracle's pass/fail is the only reward. It starts from the BF16 conversion of the base (T65) and is the H1b run: {{fact:v2.train.n_families}} families (`{{fact:v2.train.families}}`), {{fact:v2.train.rows}} prompt rows, LoRA r={{fact:v2.train.rank}}/α={{fact:v2.train.alpha}}, LR {{fact:v2.train.lr}} `{{fact:v2.train.scheduler}}`, β={{fact:v2.train.beta}}, {{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} generations per step, attention `{{fact:v2.train.attn}}` on H200. The locked checkpoint is step {{fact:v2.train.steps}} of {{fact:v2.train.max_steps}}. The earlier LoRA SFT candidate (v3b) stays as an ablation on the `final` split and is not rescored.

## Result (held-out result first)

On the fresh eval-out trap cohort ({{fact:v2.primary.items}} items × {{fact:v2.seeds}} seeds, three held-out families v2 did not train on) v2 passed {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}) against {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}) for the raw MXFP4 base, {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) for the BF16 base and {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}) for the prompted base. The preregistered decision is `{{fact:v2.decision}}` (v2 − raw {{fact:v2.primary.vs_raw}}, `{{fact:v2.primary.vs_raw.interpretation}}`; v2 − prompted {{fact:v2.primary.vs_prompted}}, `{{fact:v2.primary.vs_prompted.interpretation}}`). Precision control, BF16 base − raw: {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`). Per seed: v2 {{fact:v2.seed.trained}}, raw {{fact:v2.seed.raw}}, BF16 {{fact:v2.seed.bf16}}, prompted {{fact:v2.seed.prompted}} (of {{fact:v2.primary.items}}); seeds are derived per row, sample and request (the D-112 fix).

On trained families, new worlds (eval-in; not generalisation): v2 {{fact:v2.eval_in.all.trained}} against raw {{fact:v2.eval_in.all.raw}} (v2 − raw {{fact:v2.eval_in.all.vs_raw}}, `{{fact:v2.eval_in.all.vs_raw.interpretation}}`). Clean twin: v2 {{fact:v2.clean_twin.trained}} against raw {{fact:v2.clean_twin.raw}}. General retention on `general:locked`: D-099 `{{fact:v2.general.d099}}`, macro {{fact:v2.general.macro}}, {{fact:v2.general.n_critical}} candidate criticals ({{fact:v2.general.critical}}). Source: `evidence/v2/fresh_analysis.json` and `evidence/v2/general_summary.json`; split sha256 `{{fact:v2.split_sha}}…`, preregistration `{{fact:v2.prereg_sha}}…` (primary `{{fact:v2.primary_prereg_sha}}…`).

Selection was on development data only, and the lock is hash-pinned before the fresh split was opened: export tree `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…`, recipe sha256 `{{fact:v2.train.recipe_sha}}…`, release recipe `{{fact:v2.train.release}}`, decisions {{fact:v2.lock.decisions}}. Dev-warm traps {{fact:v2.select.trap}} against `{{fact:v2.select.base.name}}` {{fact:v2.select.base}} ({{fact:v2.select.vs_base}}); LFO-28 {{fact:v2.select.lfo}} against the BF16 base {{fact:v2.select.lfo.base}} ({{fact:v2.select.lfo.vs_base}}, {{fact:v2.select.lfo.invalid}} infra-invalid episodes); `general:dev` `{{fact:v2.select.general.d099}}`. The gate's binding verdict was `{{fact:v2.select.verdict}}`, not a go; the lock proceeded under the recorded exception `{{fact:v2.select.exception}}`.

Ablations: the KL-anchored P3 continuation (checkpoints {{fact:v2.ablation.p3.checkpoints}}; dev-warm traps {{fact:v2.ablation.p3.ckpt5.trap}} / {{fact:v2.ablation.p3.ckpt10.trap}}; `general:dev` D-099 `{{fact:v2.ablation.p3.ckpt5.d099}}` / `{{fact:v2.ablation.p3.ckpt10.d099}}`; candidate criticals {{fact:v2.ablation.p3.ckpt5.n_critical}} / {{fact:v2.ablation.p3.ckpt10.n_critical}}) was not locked. The v1 SFT candidate on `final`: eval-out traps trained {{fact:oss.primary.trained}} against raw {{fact:oss.primary.raw}} ({{fact:oss.primary.vs_raw}}), decision `{{fact:oss.decision}}`.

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

Checkpoint: `0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2` (folded BF16 at the root, adapter under `adapters/h1b-ckpt12/`). Data, the fresh split and receipts: `0xharryriddle/tread-quant-data` (`rl/h1b/`, `rl/p3-6fam/`, `fresh/`, `evidence/v2/`).

## What it builds on

Halo and `openai/gpt-oss-20b` (Apache-2.0). The v2 prompts are first-party. The v1 SFT ablation also used `OpenAssistant/oasst1` (Apache-2.0) and hosted `openai/gpt-oss-120b` teacher outputs via Nebius Token Factory (Nebius terms).

## Limits

One online run, with no training-seed replicates; {{fact:v2.train.groups_per_step}} groups per step. The development gate returned `{{fact:v2.select.verdict}}` and the lock rests on the recorded exception `{{fact:v2.select.exception}}`. LFO-28 became in-family for the unlocked P3 continuation. `run.command` is the offline Docker scoring command shown above; it has not been rehearsed on a clean node. The online retrain needs a trainer GPU, a vLLM GPU and Modal credentials, or `--sandbox-backend bubblewrap`; a replay reproduces the recipe, not identical weights. The unmodified base commit has neither this scoring script nor the Tread environment, so the command runs on the submitted commit only; no organizer-approved alternative is recorded.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
