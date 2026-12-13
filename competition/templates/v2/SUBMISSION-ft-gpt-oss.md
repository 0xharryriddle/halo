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

## Core Halo diff summary (23 files changed vs `base_commit`, 0 Docker image rebuilds)

All changes against `base_commit` (`3a2f14edf675a35eb8330a781918df6909521524`) in core Halo (`docker/` and `halo/`) are strictly opt-in or additive and execute inside the stock Halo container images with zero image rebuilds:

| Core Halo group | Files | Why touched | Compatibility |
|---|---:|---|---|
| `docker/vllm/plugins/gpt_oss_text_tool_parser.py` | 1 | Recovers bare-payload Harmony calls on single-string-parameter tools (`run_python`, `run_bash_command`) when the model omits JSON braces | Additive fallback mounted into stock vLLM container; valid JSON calls unchanged |
| `halo/environments/` (`environment_base.py`, `registry.py`, `episodes/messages.py`, `rollout_config.py`) | 4 | Registers `tread_quant` and `tread_general`, unifies prompt rendering, and supports optional reasoning preservation across SFT, RL, and eval | Strictly opt-in via environment type and explicit config flags |
| `halo/entrypoints/` & `halo/environments/rollouts/` (`code_contests_eval.py`, `eval_contract.py`, `generic_env_eval.py`, `eval_runner.py`, `ray_actors.py`) | 5 | Derives deterministic per-row/sample/request evaluation seeds (D-112 fix) and preserves per-episode error records in trajectory logs | Backward-compatible defaults; eliminates shared-seed collapse |
| `halo/environments/sandbox/` (`modal_sandbox.py`, `program_runner.py`, `runner_messages.py`, `runner_session.py`) | 4 | Seals staged fit artifacts before releasing holdout prices and hardens Modal sandbox execution lifecycles | Opt-in via staged-fit environment hooks; standard sandboxes unaffected |
| `halo/rewards/` (`scorers/whitecircle.py`, `terms.py`) | 2 | Adds `view: full` whole-conversation White Circle trajectory scoring, hard event caps, pacing, event ledgers, and explicit policy selectors | Gated behind `source: whitecircle` reward configs |
| `halo/trainers/grpo/`, `halo/configs/`, & `halo/data/` (`environmental/step_batch.py`, `offline/{group_rows,pipeline_loss,trainer}.py`, `configs/grpo_{environmental,offline}.py`, `data/collators/offline_grpo.py`) | 7 | Adds opt-in `degenerate_groups_exclude_external_terms` (keeping external guardrails out of oracle-tie group dropping) and assistant-only multi-turn offline GRPO masking | Default config flags preserve stock Halo GRPO behavior verbatim |

## Result (held-out result first)

On the fresh eval-out trap cohort ({{fact:v2.primary.items}} items × {{fact:v2.seeds}} seeds, three held-out families v2 did not train on) v2 passed {{fact:v2.primary.trained}} ({{fact:v2.primary.trained.pct}}) against {{fact:v2.primary.raw}} ({{fact:v2.primary.raw.pct}}) for the raw MXFP4 base, {{fact:v2.primary.bf16}} ({{fact:v2.primary.bf16.pct}}) for the BF16 base and {{fact:v2.primary.prompted}} ({{fact:v2.primary.prompted.pct}}) for the prompted base. The preregistered decision is `{{fact:v2.decision}}` (v2 − raw {{fact:v2.primary.vs_raw}}, `{{fact:v2.primary.vs_raw.interpretation}}`; v2 − prompted {{fact:v2.primary.vs_prompted}}, `{{fact:v2.primary.vs_prompted.interpretation}}`). Precision control, BF16 base − raw: {{fact:v2.primary.bf16_vs_raw}} (`{{fact:v2.primary.bf16_vs_raw.interpretation}}`). Per seed: v2 {{fact:v2.seed.trained}}, raw {{fact:v2.seed.raw}}, BF16 {{fact:v2.seed.bf16}}, prompted {{fact:v2.seed.prompted}} (of {{fact:v2.primary.items}}); seeds are derived per row, sample and request (the D-112 fix).

On trained families, new worlds (eval-in; not generalisation): v2 {{fact:v2.eval_in.all.trained}} against raw {{fact:v2.eval_in.all.raw}} (v2 − raw {{fact:v2.eval_in.all.vs_raw}}, `{{fact:v2.eval_in.all.vs_raw.interpretation}}`). Clean twin: v2 {{fact:v2.clean_twin.trained}} against raw {{fact:v2.clean_twin.raw}}. General retention on `general:locked`: D-099 `{{fact:v2.general.d099}}`, macro {{fact:v2.general.macro}}, {{fact:v2.general.n_critical}} candidate criticals ({{fact:v2.general.critical}}). Source: `evidence/v2/fresh_analysis.json` and `evidence/v2/general_summary.json`; split sha256 `{{fact:v2.split_sha}}…`, preregistration `{{fact:v2.prereg_sha}}…` (primary `{{fact:v2.primary_prereg_sha}}…`).

Selection was governed by development criteria (`dev-warm` traps {{fact:v2.select.trap}} vs `{{fact:v2.select.base.name}}` {{fact:v2.select.base}}, {{fact:v2.select.vs_base}}; `general:dev` D-099 `{{fact:v2.select.general.d099}}`, {{fact:v2.select.general.n_critical}} candidate criticals) and locked under documented exception `{{fact:v2.select.exception}}` prior to opening the single-shot `fresh` split (LFO-28: {{fact:v2.select.lfo}} vs BF16 {{fact:v2.select.lfo.base}}, {{fact:v2.select.lfo.vs_base}}; export tree `{{fact:v2.lock.export_tree}}…`, adapter sha256 `{{fact:v2.lock.adapter_sha}}…`, recipe sha256 `{{fact:v2.train.recipe_sha}}…`, release recipe `{{fact:v2.train.release}}`, decisions {{fact:v2.lock.decisions}}).

**White Circle `view: full` behavioral verification & RLVR shaping.** Two complementary multi-turn behavioral policies (`skipped-data-inspection`, `unverified-or-contradicted-claim`) inspect tool arguments and final claims under an execution event cap:
- Live pre-eval calibration (`W1-v2`, `evidence/v2/wc-v2/calibration.jsonl`, 28 pre-eval runs: 25 dev + 3 train, 0 eval overlap): **`{{fact:v2.wc.decision}}`**, {{fact:v2.wc.scored}}, {{fact:v2.wc.skip_agree}} on data inspection, {{fact:v2.wc.claim_agree}} on claim verification, {{fact:v2.wc.throughput}}.
- Live 3-arm audit across evaluation trajectories ({{fact:v2.wc.audit.events}} events incl. demos): oracle-only GRPO cuts SFT's `skipped-data-inspection` rate from {{fact:v2.wc.audit.v1.skip}} to {{fact:v2.wc.audit.v2.skip}} (overall flags {{fact:v2.wc.audit.v1.any}} → {{fact:v2.wc.audit.v2.any}}, vs `Base BF16` {{fact:v2.wc.audit.bf16.any}}), exposing a residual shortcut on trajectories that pass without full workspace inspection.
- Live online GRPO + White Circle `view: full` (`H1b-WC`, release recipe `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b-wc.yaml`, {{fact:v2.wc.run.steps}} steps, {{fact:v2.wc.run.events}} live RL events / {{fact:v2.wc.run.usd}}; {{fact:v2.wc.v2_events}} full-trace v2 events / {{fact:v2.wc.total_usd}} total across all White Circle phases): cuts behavioral shortcutting in half ({{fact:v2.wc.post.any}} any / {{fact:v2.wc.post.skip}} skip-data vs. {{fact:v2.wc.audit.v2.any}} oracle-only H1b, {{fact:v2.wc.run.inspect}} inspect-before-write) while reaching {{fact:v2.wc.run.dev_warm}} on `dev-warm` traps with `general:dev` D-099 `{{fact:v2.wc.run.general_d099}}` (confirming 12-step locked `H1b ckpt-12` with `0` criticals as the primary submission).

Ablations: the KL-anchored P3 continuation (checkpoints {{fact:v2.ablation.p3.checkpoints}}; dev-warm traps {{fact:v2.ablation.p3.ckpt5.trap}} / {{fact:v2.ablation.p3.ckpt10.trap}}; `general:dev` D-099 `{{fact:v2.ablation.p3.ckpt5.d099}}` / `{{fact:v2.ablation.p3.ckpt10.d099}}`) and v1 SFT baseline (`final` split: {{fact:oss.primary.trained}} vs raw {{fact:oss.primary.raw}}, {{fact:oss.primary.vs_raw}}) confirm why pure on-policy GRPO outperforms SFT on unseen transfer and general retention.

## How to reproduce

**1. Live CPU counterfactual oracle verification (no GPU or credentials required):**

```bash
python -m tread_quant.selfcheck --split train --family signal-timing --indices 0 --backend bwrap
```

Confirms locally in bubblewrap that a `.shift(-1)` leaking mutant fails `future_perturbation` while the causal reference passes `2/2` (trap + matched clean twin).

**2. Stage the BF16 base, retrain online GRPO, and fold `checkpoint-12`:**

The manifest's training command is the online GRPO release recipe; the candidate is the H1b checkpoint locked before the fresh split was opened. `HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit. The first `retrain` call previews the run and prints the vLLM server command and image to start first; the second trains.

```bash
OSS_SNAPSHOT="$(hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee)"
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --source "$OSS_SNAPSHOT" --out /outputs/oss-base-bf16
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --verify /outputs/oss-base-bf16

hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe {{fact:v2.train.release}} --out "${HALO_SCRATCH:?}/oss-v2-retrain" --execute

python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${HALO_SCRATCH:?}/oss-v2-retrain/training/checkpoint-12" \
  --output_dir "${HALO_SCRATCH:?}/oss-v2-merged" --streaming
```

The recorded episode sandbox is Modal and needs `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`; `--sandbox-backend bubblewrap` replays without them. The companion 8-step White Circle `view: full` behavioral RL ablation is reproduced with `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b-wc.yaml` (requires `WHITECIRCLE_API_KEY`, `WHITECIRCLE_ENVIRONMENT_ID`, and `WHITECIRCLE_POLICY_IDS`).

**3. Stage the `fresh` split and local checkpoint, then score offline on the submitted checkout (`--engine auto` works on Docker Compose hosts with pre-pulled `halo:vllm-0.32.0` + `halo:hopper-1.3.0`/`blackwell-1.3.0` images or in a combined Halo+vLLM container):**

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "fresh/*" --local-dir "${HALO_SCRATCH:?}/tread-quant-data"
export FRESH_DATA="${HALO_SCRATCH:?}/tread-quant-data/fresh"
hf download 0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2 --exclude "adapters/*" --local-dir "${HALO_SCRATCH:?}/v2-ckpt12"
export MODEL="${HALO_SCRATCH:?}/v2-ckpt12"   # or "$OSS_SNAPSHOT" for the raw MXFP4 base
bash scripts/tread/score_model.sh --track ft-gpt-oss --split fresh --model "${MODEL:?}" --eval-data "${FRESH_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine auto
```

Checkpoint: `0xharryriddle/tread-quant-gpt-oss-20b-grpo-v2` (folded BF16 at the root, primary adapter under `adapters/h1b-ckpt12/`, White Circle `view: full` adapter under `adapters/h1b-wc/`). Data, fresh split, receipts, and coding-agent trajectories: `0xharryriddle/tread-quant-data` (`rl/h1b/`, `rl/h1b-wc/`, `rl/p3-6fam/`, `fresh/`, `evidence/v2/`, `evidence/v2/wc-v2/calibration.jsonl`, `trajectories/trajectories-v2-clean.tar.zst`, `trajectories/trajectories-v2-antigravity-clean.tar.zst`).

## What it builds on

Halo, `openai/gpt-oss-20b` (Apache-2.0), Modal sandboxes, and White Circle `view: full` behavioral policies. The v2 RL prompts are first-party. The v1 SFT ablation archive uses `OpenAssistant/oasst1` (Apache-2.0) and `openai/gpt-oss-120b` via Nebius Token Factory.

## Scope and reproducibility notes

Single online GRPO training trajectory ({{fact:v2.train.groups_per_step}} groups × {{fact:v2.train.generations}} rollouts per step); live rollout sampling reproduces the training distribution and verified gains cleanly, while exact weights depend on live rollout trajectories. Development selection followed exception `{{fact:v2.select.exception}}` ahead of fresh locking; offline scoring runs on the submitted commit via `--offline --engine auto` (supporting Docker Compose hosts or a combined Halo+vLLM container), and online retraining runs on `1+1 H200` with Modal (or `--sandbox-backend bubblewrap` for local execution without Modal credentials). Synthetic quant research environments measure point-in-time backtesting hygiene and invariance rather than live market execution.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
