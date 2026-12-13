# Tread-Quant training runbook

**Live training and evaluation are paused.** Local CPU fixture checks do not qualify the pinned images or authorize a model run. The commands below describe future runs. Once authorized, use Qwen (`ft-hf`) first at each stage. GPT-OSS (`ft-gpt-oss`, the hero) must qualify on its own; do not hold Qwen for a hero-only failure or reuse either track's evidence for the other. A shared oracle or confinement failure blocks both. Brev is paused.

Run approved commands from the checkout root in the pinned Halo image with the root on `PYTHONPATH`. Put outputs under `$HALO_SCRATCH` on a verified large volume. Check disk, RAM, GPU/NVLink health and confinement before reserving hardware. GPU layouts below are proposed, not measured capacity. Each billed job needs an approved account, quota, hard cap and protected final/rehearsal reserve. Use existing private CLI sessions and scoped secrets from the owner's out-of-tree source; never copy keys into the checkout, image, artifacts or logs. A login, credit grant or local commit does not authorize spend, a push or publication.

**Modal and HF Jobs monetary admission (T85).** Keep live work paused until the owner approves the run and separately verifies the T02/T82 evidence for each billing account and dependency. `--execute` requires `--max-usd` and `--pricing`; omit `--execute` for a free preview. Supply both money options on a preview to check a reservation without reading credentials. The local guard neither authenticates the evidence nor stops provider bills. Verify the actual credential-to-account assignments, current all-in upper rates, quotas and provider-enforced gross ceilings (including credits, no auto-recharge and coverage through cleanup) before approving the record. If any component has no such bound, do not launch. Under D-052 the teacher-screen `eval_env.py` commands and `whitecircle_calibration score --live` below stay **blocked** until their own entry points enforce a USD cap; a provider-side limit or this guard does not unblock them.

Keep pricing JSON outside the checkout and free of credentials. Use `schema: "tread-launch-pricing/1"`, `route` (`modal-stage-weights`, `modal-eval`, `modal-rollout`, `modal-replay`, `modal-export`, `modal-sft`, `modal-offline-grpo` or `hf-online-grpo`), a `rates` array and a `ceilings` array:

- Each rate has `provider` (`modal` or `hf`), `account` (the selected workspace or HF Jobs namespace), `resource`, positive `usd_per_hour`, integer `attempts` (an upper bound, at least one) and `provenance` (the approved quote reference). A Modal `resource` is the GPU name (rate per device-hour), `CPU` or `MEM-GiB` (rate per core-hour or GiB-hour, preemptible function) or `CPU-sandbox` or `MEM-GiB-sandbox` (the higher class that sandboxes and non-preemptible functions bill). A record holds exactly the resources its route allocates; a missing or extra one is refused, never priced at zero.
- Each ceiling has `provider`, `account`, positive `provider_gross_usd`, `covers` (array of exact charge scopes), `t02_evidence` and `t82_evidence` (references to separately verified owner evidence). This is the maximum gross charge for the whole launch on that account, including its priced compute, not a forecast, balance or credit-adjusted spend. The guard reserves the larger of the primary account ceiling and summed priced compute, then adds each other account's ceiling once.
- Modal primary scopes: `app-overhead` (including image build, startup or retries outside the timed allocations, storage, egress and cleanup) and `volume:<name>` for each mount. Every allocation is GPU devices plus CPU cores and memory GiB at the limits the launcher sets (Modal bills the larger of request and usage, so the limit bounds the charge). Eval adds `eval-sandboxes` to that same `--workspace` ceiling and prices the GPU server (`GPU`, `CPU-sandbox`, `MEM-GiB-sandbox` at 8 cores and 64 GiB) through startup plus run timeout, and the non-preemptible evaluator (`CPU-sandbox`, `MEM-GiB-sandbox` at 4 cores and 8 GiB) through run timeout. Replay prices the same allocations without `eval-sandboxes`, its evaluator at 8 cores and 32 GiB. Weight staging mounts only the cache volume and prices its non-preemptible function at 2 cores and 4 GiB. Training (`GPU`, `CPU`, `MEM-GiB`) prices all devices at 8 cores and 64 GiB per GPU, and export prices its non-preemptible function (`CPU-sandbox`, `MEM-GiB-sandbox`) at 4 cores and 32 GiB. The launcher never creates volumes.
- HF scopes: `jobs-overhead` in `--namespace`, `bucket:<OWNER/BUCKET>` under the bucket owner, `trainer-sandboxes` under the Modal `--sandbox-workspace`, and `reward:<region>` under the White Circle environment ID when enabled. Price every trainer and detached server at its own duration rounded up to whole minutes. For optional private Hub access on either launcher, use `--hub-account` and cover `private-hub:<Modal secret name>` or `private-hub:HF_TOKEN` in that HF account's ceiling. Combine scopes that share the same provider and account in one entry.

Use `OSS_REV=6cee5e81ee83917806bbde320786a8fb61efebee` (`openai/gpt-oss-20b`) and `QWEN_REV=cdbee75f17c01a7cc42f958dc650907174af0554` (`Qwen/Qwen3-4B-Instruct-2507`). Both tokenizer snapshots were checked locally; the pins do not attest that all weights have been staged. `$OSS_BASE` and `$QWEN_BASE` are absolute paths to those staged public snapshots (tokenizer, model config, generation config and weights); also stage the official base snapshots in the HF cache for export. Use the same pins for every arm of a track. `$HALO_SCRATCH/oss-sft-merged` and `$HALO_SCRATCH/qwen-sft-merged` below are stable absolute paths; use the **same** path inside each trainer, each rollout server, and export. Recreate data paths as mounts or local directory links if staging outside the checkout; do not commit them. Never use `dev`, `final`, `fresh`, or general-panel `locked` items as training data.

## 0. Oracle calibration receipt

The [calibration plan](configs/calibration-plan.json) was frozen in `794c20ee`; the dated 2026-12-05 refreeze in `e1afad48` (D-084) changes only `oracle_sha256`, for the bounded retry of bubblewrap setup failures, and the 2026-12-06 refreeze in `0a63e383` (D-087) changes only `oracle_sha256` again, for AST-identical Ruff formatting of `modal_sandbox.py`; both precede any model outcome. The 2026-12-06 refreeze in `4e216777` (D-088) changes only `oracle_sha256` once more, for the 2048-character cap on tool replies; it follows only the unscored dev headroom run whose context overflows it answers. The 2026-12-06 refreeze in `342eac95` (D-090, amendment 3) changes only `oracle_sha256` again, for the eight-turn default task limit and the train-only calendar of `missing-required-data`; it follows only dev runs under the superseded version 1 budgets. These are plan references, **not verified track revisions**. For each track's separately authorized verification: The 2026-12-07 refreeze in `f6c3c0d7` (D-092) changes only `oracle_sha256` once more, for fixed-precision public floats (cross-CPU determinism) and recovery of bare-string arguments to one-string-parameter tools; it follows dev baselines and the matched teacher screen, and precedes any trained outcome.

1. Check out the approved full track SHA cleanly. Verify the committed plan is byte-identical to the freeze (`git diff --quiet f6c3c0d7 HEAD -- tread_quant/configs/calibration-plan.json`) and that the grader matches its oracle digest. Stop on drift; do not regenerate the plan.
2. In the pinned image, create a separate `$HALO_SCRATCH/calibration` output directory for each checkout. Run the calibration below against its committed plan. The `final` **label** on the protected-family command only makes those families available: `--salt oracle-calibration` selects separate, unscored worlds. Never substitute scored final indices without that salt or use `fresh` for calibration.
3. Retain each checkout SHA, plan and oracle digests, admission logs, coverage and receipt. A `block` stops work; preserve the failure and let the owner review the fix, rather than revising the plan to match observed results. Regenerate stale **train/dev** staged manifests under the new contract. Complete the approved exact-SHA CPU tests, confinement/format checks and both baseline fixture paths from clean checkouts. T13 oracle review and T76 owner sign-off name the resulting verified SHAs and track scopes. A static check, calendar deadline or prepared command does not pass the Implementation Complete Gate.

No GPU, teacher calls or training data collection before the applicable gates and owner approvals. The first approved live serve still has to establish confinement, [serving parity](#train-only-headroom-pilot) and matched dev headroom before fitting.

```bash
python -m tread_quant.selfcheck --split dev --indices 0-4 --salt oracle-calibration --backend bwrap --jobs 2 --json "$HALO_SCRATCH/calibration/admission-dev.jsonl"
python -m tread_quant.selfcheck --split final --family corporate-actions --family timestamp-alignment --family purged-cross-validation --indices 0-4 --salt oracle-calibration --backend bwrap --jobs 2 --json "$HALO_SCRATCH/calibration/admission-protected.jsonl"
python -m tread_quant.calibration check --admissions "$HALO_SCRATCH/calibration/admission-dev.jsonl" "$HALO_SCRATCH/calibration/admission-protected.jsonl" --out "$HALO_SCRATCH/calibration/receipt.json"
python -m tread_quant.coverage --out "$HALO_SCRATCH/calibration/coverage.json"
```

## 1. Train worlds, reference traces and licensed replay

After calibration and data approval, generate the train data and all [preregistered dev panels](configs/dev-panels.yaml) below before any model is scored. Set each `*_DATA` to a separate empty directory on scratch; `$DEV_DATA` is the 56-pair headroom panel used for the baseline matrix. Keep the checkout-relative train path on scratch. Each dev plan fills its exact admitted-pair targets, keeping both variants together and backfilling only within its reserved indices. Never use an old holdout manifest that did not bind the prediction inputs.

Follow [amendment 1](configs/amendment-2026-12-05.yaml): generate each panel once without shifting its start or raising its cap. Keep the summary and admission log for each successful panel. If a panel misses a target at the cap, record the failure and skip every gate route that needs it before scoring any candidate; do not replace the missing pairs. A missing headroom panel stops the baseline and fitting.

```bash
python -m tread_quant.generate --split train --pairs 40 --out data/tread_quant --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel headroom --out "$DEV_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel warm-start --out "$WARM_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel exploration --out "$PROMOTION_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel promotion-confirmation --out "$CONFIRM_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel round-two-confirmation --out "$ROUND_TWO_CONFIRM_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel merge-screen --out "$BLEND_DEV_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split dev --plan tread_quant/configs/dev-panels.yaml --panel merge-confirmation --out "$BLEND_CONFIRM_DATA" --admit --jobs 8 --backend bwrap
```

Before any scoring, freeze each public JSONL with its admitted manifest. Check every pair of admitted dev manifests with `tread_quant.gate_panels.verify_disjoint` for shared worlds or connected input lineages. If two panels overlap, skip the gate routes for the one that appears later in [dev-panels.yaml](configs/dev-panels.yaml), without regenerating it. Set `ADMITTED_DEV_PANELS` to a Bash array of the admitted dev directories for the training overlap checks; exclude only panels whose generation failed.

### Baseline, teacher and warm-start decisions

Before fitting, set `$TRACK` to the qualified track and `$BASE_MODEL` to its pinned base path. The hero's `$BASE_BF16` is the [separate same-precision control](#gpt-oss-same-precision-baseline). For the live baseline, run the [dev matrix](#dev-matrices) with `$BASE_MODEL` as both `--base-model` and `--trained-model`: the third arm is a raw A/A repeat, not a fitted checkpoint. Set `$BASE_DEV_MATRIX` to its output. Retain the track's receipt against the [gate policy](configs/gates-preregistration.yaml). `hold` (exit 1) or `block` (exit 2) does not release a fit. This gate measures raw dev traps. [Warm-start acceptance](#warm-start-acceptance) and the subsequent train-only GRPO pilot require a fitted SFT export.

```bash
python -m tread_quant.gates headroom --track "$TRACK" --eval "$BASE_DEV_MATRIX/eval_summary.json" --manifest "$DEV_DATA/dev.manifest.jsonl" --out "$HEADROOM_DECISION"
```

**Optional teacher screen.** `eval_env.py` has no USD cap (D-052), so route it through the loopback `tread_quant.spend_proxy`, which reserves each request's worst case under `--max-usd` and refuses every request after the cap; stop the proxy (SIGTERM) to write its spend receipt. Only after Implementation Complete and the live baseline, use the authorized teacher endpoint revision. Copy the raw arm's recorded environment kwargs into `$RAW_ENV_KWARGS` and use its `eval-contract.yaml`. Set `$SEED_EXTRA` to `,"stop_token_ids":[200012]` for GPT-OSS and to the empty string for Qwen. In a fresh shell with tracing off, unset `VLLM_API_KEY`, supply `NEBIUS_API_KEY` from the approved private source and create `$TEACHER_DEV`. Stop at the first failing seed; do not publish dev traces or loosen the request if the endpoint rejects it.

```bash
python -m tread_quant.spend_proxy --upstream https://api.tokenfactory.nebius.com/v1/ --api-key-env NEBIUS_API_KEY --model openai/gpt-oss-120b --max-usd "$SCREEN_USD" --price-in-per-m "$INPUT_PRICE" --price-out-per-m "$OUTPUT_PRICE" --receipt "$TEACHER_DEV/spend.json" &
OPENAI_API_KEY=EMPTY HALO_EVAL_EXTRA_BODY="{\"seed\":0$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$DEV_DATA/dev.jsonl" --split dev --id_field item_id --context_fields item_id --env_kwargs "$RAW_ENV_KWARGS" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 1 --model openai/gpt-oss-120b --base_url http://127.0.0.1:8765/v1 --keep_reasoning --save_trajectories "$TEACHER_DEV/seed-0.jsonl"
OPENAI_API_KEY=EMPTY HALO_EVAL_EXTRA_BODY="{\"seed\":1$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$DEV_DATA/dev.jsonl" --split dev --id_field item_id --context_fields item_id --env_kwargs "$RAW_ENV_KWARGS" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 1 --model openai/gpt-oss-120b --base_url http://127.0.0.1:8765/v1 --keep_reasoning --save_trajectories "$TEACHER_DEV/seed-1.jsonl"
OPENAI_API_KEY=EMPTY HALO_EVAL_EXTRA_BODY="{\"seed\":2$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$DEV_DATA/dev.jsonl" --split dev --id_field item_id --context_fields item_id --env_kwargs "$RAW_ENV_KWARGS" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 1 --model openai/gpt-oss-120b --base_url http://127.0.0.1:8765/v1 --keep_reasoning --save_trajectories "$TEACHER_DEV/seed-2.jsonl"
python -m tread_quant.gates pair-summary --manifest "$DEV_DATA/dev.manifest.jsonl" --seed 0 --seed 1 --seed 2 --arm raw-base "$BASE_MODEL" "$BASE_DEV_MATRIX/raw-base" --arm teacher openai/gpt-oss-120b "$TEACHER_DEV" --out "$TEACHER_DEV/eval_summary.json"
python -m tread_quant.gates teacher --track "$TRACK" --eval "$TEACHER_DEV/eval_summary.json" --manifest "$DEV_DATA/dev.manifest.jsonl" --out "$TEACHER_DECISION"
```

### Reference and teacher traces

Build one first-party reference per admitted train item on CPU. The builder checks native renders and frozen token caps with the pinned tokenizers, records Halo tool replies, and identifies the license and program digest. Staged references use the [same fit/commit protocol as the model](../agent-docs/training-methods/async-grpo/environments/tasks/tread-quant.md#tools); the final claim reads the committed `state/fit.json`.

```bash
python -m tread_quant.references --manifest data/tread_quant/train.manifest.jsonl --oss-tokenizer "$OSS_BASE" --qwen-tokenizer "$QWEN_BASE" --out "$HALO_SCRATCH/references.episodes.jsonl"
python -m tread_quant.traces build --trajectories "$HALO_SCRATCH/references.episodes.jsonl" --manifest data/tread_quant/train.manifest.jsonl --grader bwrap --source first-party-reference --per-item 1 --out "$HALO_SCRATCH/research.jsonl" --report "$HALO_SCRATCH/research.report.json"
```

Require `rows_kept` to equal the manifest item count with no drops. `$RESEARCH_ROWS` is `$HALO_SCRATCH/research.jsonl` for the reference-only corpus. On a workstation without Halo's root-run Bubblewrap workspace, `--trusted-local-tools` is for repository references only; the oracle still regrades with `bwrap`. Never use unconfined tools for model output.

**Optional train-only teacher collection.** Skip the live command unless the matched screen's `$TEACHER_DECISION` passed and the owner approved collection. Set `$TEACHER_ITEMS`, `$TEACHER_USD`, `$INPUT_PRICE` and `$OUTPUT_PRICE` from the approved quota and endpoint prices. Missing reasoning, usage or confinement, or reaching the spend cap, stops teacher collection, not the reference-only path. For an accepted collection, build a separate augmented corpus with references first and at most one distinct passing teacher solution per item; point `$RESEARCH_ROWS` at it and retain the original. Bundling enforces student token caps without deleting the captures. The no-meter replay example needs matching `$REPLAY_MANIFEST` and `$REPLAY_RESPONSES` fixtures.

`$PRODUCER_RIGHTS` is the path to a reviewed JSON file keyed by exact logged producer. For each external teacher or student policy, record `license`, exact `revision` and `evidence` for publication rights and identity, including the approved endpoint for a hosted teacher. For references alone, the file contains `{}`; their captures identify their license and program hash. Set the `RESEARCH_EPISODES` array to the reference capture and, only if used, the accepted teacher capture.

```bash
python scripts/tread/generate_teacher_traces.py --split train --manifest data/tread_quant/train.manifest.jsonl --tokenizer "$OSS_BASE" --model openai/gpt-oss-120b --max_items "$TEACHER_ITEMS" --attempts_per_item 2 --concurrency 4 --max_usd "$TEACHER_USD" --price_in_per_m "$INPUT_PRICE" --price_out_per_m "$OUTPUT_PRICE" --out_dir "$HALO_SCRATCH/teacher"
python scripts/tread/generate_teacher_traces.py --dry_run --replay "$REPLAY_RESPONSES" --manifest "$REPLAY_MANIFEST" --tokenizer "$OSS_BASE" --out_dir "$HALO_SCRATCH/teacher-replay"
python -m tread_quant.traces build --trajectories "$HALO_SCRATCH/references.episodes.jsonl" "$HALO_SCRATCH/teacher/teacher_traces.jsonl" --manifest data/tread_quant/train.manifest.jsonl --rights "$PRODUCER_RIGHTS" --grader bwrap --per-item 2 --out "$HALO_SCRATCH/research-plus-teacher.jsonl" --report "$HALO_SCRATCH/research-plus-teacher.report.json"
```

Run only the selected track's replay, render, bundle and audit commands. Qwen uses dataset replay on CPU, `--drop-reasoning` and the stock tokenizer. GPT-OSS replay generation runs on Modal (`modal_app replay`, with its own `modal-replay` pricing record and `--max-usd`): one H100 or B200 serves the staged pinned base with the eval route's TP1 Harmony recipe, the checkout-served tool parser and the preregistered window, and the CPU function runs `tread_quant.replay` against its tunnel. It first downloads the selected license-pinned sources into the cache volume, so stage the base with `stage-weights` beforehand. Generation is one sequential request chain per row, so `--replay-shards N` runs N processes per source over disjoint candidate slices (the quota splits evenly, merged in source then shard order, only if every shard fills; each shard's accepted rows stay in `<part>.partial` on the volume after a shortfall). Use `--replay-source OpenAssistant/oasst1` only: the base's own replies to the Hermes tool conversations are structurally unusable for gpt-oss (measured on Modal: 11 of 321 kept after 1893 candidates, with 966 malformed, 581 unsupported Harmony tool turns, 203 not retaining Harmony reasoning, 83 calls differing and 48 incomplete), while OASST keeps about 30%. Replay uses those sources and recorded replies to matching calls; it does not execute those calls. Download the result with `modal volume get tread-runs "$OSS_REPLAY_RUN/oss-replay.jsonl" "$HALO_SCRATCH/oss-replay.jsonl"`. `$TRACK_REPLAY_JSONL` is the selected track's `qwen-replay.jsonl` or `oss-replay.jsonl` under scratch. Check assistant-only spans and prompt-prefix parity before bundling. Keep nonempty internal train/test splits; the 25% replay floor applies to both train episodes and supervised target tokens. Tool-abstention replay (`--replay-abstention-fraction 1`, a second command below) offers each OASST prompt the tool schemas of a pinned Hermes row and keeps only the turns the base answers without a call; give it its own `--replay-seed` and drop prompts the plain replay already holds before bundling.

```bash
python -m scripts.tread.modal_app replay --gpu H100 --commit "$COMMIT" --output-name "$OSS_REPLAY_RUN" --replay-source OpenAssistant/oasst1 --replay-shards 8 --rows-per-source 642 --vllm-secret "$VLLM_SECRET" --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_REPLAY_PRICING" --max-usd "$MODAL_REPLAY_USD" --timeout 7200 --execute
python -m scripts.tread.modal_app replay --gpu H100 --commit "$COMMIT" --output-name "$OSS_ABSTAIN_RUN" --replay-source OpenAssistant/oasst1 --replay-abstention-fraction 1 --replay-seed 7 --replay-shards 16 --rows-per-source 400 --vllm-secret "$VLLM_SECRET" --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_REPLAY_PRICING" --max-usd "$MODAL_REPLAY_USD" --timeout 3000 --execute
python -m tread_quant.replay --track ft-hf --mode dataset --tokenizer "$QWEN_BASE" --rows-per-source "$QWEN_REPLAY_ROWS" --out "$HALO_SCRATCH/qwen-replay.jsonl"
python -m tread_quant.traces render-check --rows "$RESEARCH_ROWS" --model "$OSS_BASE" --padded --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --marker '<|start|>assistant'
python -m tread_quant.traces render-check --rows "$RESEARCH_ROWS" --model "$QWEN_BASE" --marker $'<|im_start|>assistant\n'
python -m tread_quant.traces bundle --rows "$RESEARCH_ROWS" "$HALO_SCRATCH/oss-replay.jsonl" --tokenizer "$OSS_BASE" --min-replay-share 0.25 --out data/tread_quant/sft-gpt-oss
python -m tread_quant.traces bundle --rows "$RESEARCH_ROWS" "$HALO_SCRATCH/qwen-replay.jsonl" --tokenizer "$QWEN_BASE" --drop-reasoning --min-replay-share 0.25 --out data/tread_quant/sft-qwen3
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl "$RESEARCH_ROWS" "$TRACK_REPLAY_JSONL" --eval "${ADMITTED_DEV_PANELS[@]}" general:dev general:locked --report "$HALO_SCRATCH/$TRACK-decontam-sft.json"
python -m tread_quant.row_audit --rows data/tread_quant/sft-gpt-oss --manifest data/tread_quant/train.manifest.jsonl --trajectories "${RESEARCH_EPISODES[@]}" --rights "$PRODUCER_RIGHTS" --track ft-gpt-oss --tokenizer "$OSS_BASE" --seed 1729 --out "$HALO_SCRATCH/oss-sft.audit.json"
python -m tread_quant.row_audit --rows data/tread_quant/sft-qwen3 --manifest data/tread_quant/train.manifest.jsonl --trajectories "${RESEARCH_EPISODES[@]}" --rights "$PRODUCER_RIGHTS" --track ft-hf --tokenizer "$QWEN_BASE" --seed 1729 --out "$HALO_SCRATCH/qwen-sft.audit.json"
```

Keep the references, selected research rows and their reports, replay attribution and the selected track's Halo `DatasetDict`. If the teacher ran, also retain `teacher_episodes.jsonl`, `teacher_traces.jsonl` and `teacher_funnel.json`. Bundles count generation-cap exclusions before checking replay share. A quota shortfall or render error stops SFT. The Modal route terminates the replay server on success or failure.

Before fitting, read the selected rows in their recorded order (1-based within the train split), including rights, tool actions/replies, reasoning, refusal/positive strata, native masks and regrades. Below 100 rows the receipt explicitly labels the shorter census. `pass` covers automated checks, not human approval. Preserve the inputs and receipts; at release rerun these commands on the final pins with `--expect-receipt` pointing at the corresponding early receipt and a new `--out`.

## 2. SFT → rollout/eval checkpoints

**`ft-gpt-oss` — 1 B200, FA4 with live sinks, no packing.** Halo folds the native expert and attention LoRAs on save. Select a completed `checkpoint-N` root with both weights and `resume_adapter/`; the export validates the companion adapter and packages the already-folded weights. Do not merge the experimental expert adapter into the original MXFP4 weights or a different BF16 mirror.

**`ft-hf` — 1 B200, packed dense LoRA.** Halo saves PEFT only; the exporter uses Halo's CPU streaming merge. For either track the exporter checks the base/revision, tokenizer and serving template, then writes a standalone BF16-layout directory and `tread_export.json` locally. `--check-only` validates without exporting. `$OSS_SFT_CKPT` and `$QWEN_SFT_CKPT` name completed step directories, not run roots. Use **one** training route: local or approved Modal SFT. For Modal, mount the data and matching YAML on `/outputs`, pin `model_revision` in that YAML and select FA4 for GPT-OSS. `$COMMIT` is this track's approved full clean-checkout SHA. Omit `--execute` to preview. Modal's training launcher also supports offline GRPO, not online GRPO. On Modal, `modal_app export` runs the same export on CPU against the completed checkpoint on `/outputs` and writes the standalone directory to `/outputs/<output-name>/model` (price it as `modal-export`; for an adapter trained on a warm start such as an SFT export, add `--base <that export's absolute /outputs/…/model>`: it must be the adapter's recorded base, and the new `tread_export.json` records its path and `tree-sha256:` content digest as `warm_start`; `modal_app smoke-weights --base` accepts only that lineage and checks the adapter's base, the base's own receipt and the export's recorded digest agree); `gates` read `tread_export.json` from the model path, so mirror that file and `config.json` at the same absolute path locally.

Before fitting, freeze the hashes of the actual YAML, staged data, model files and template, the checkout and image, trainer GPU layout, seed and any CLI overrides. Keep these with the run. For Modal, save the input YAML as well as `launch.json`: the launch receipt pins the command but not files on `/outputs`. Do the same for each stage-4 fit, retaining its exact starting export. Put any non-runbook training overrides in the YAML actually passed to Halo.

**Twenty-step fit/export gate.** On the approved device, run only the selected track's short fit, export and `weights` check before a full fit. Use the staged, pinned Hub snapshot and the real training bundle. The weights receipt records finite optimizer windows, changed LoRA B matrices, an exact comparison of unadapted tensors (including GPT-OSS sinks), and base, fitted-adapter and standalone BF16 logit comparisons on a fixed prompt. Passing `weights` alone does not qualify the export.

```bash
HF_HUB_OFFLINE=1 python scripts/training/sft.py tread_quant/configs/sft-gpt-oss-20b-lora.yaml --max_steps=20 --save_strategy=steps --save_steps=20 --logging_steps=1 --logging_nan_inf_filter=false --model_revision="$OSS_REV" --attn_implementation=flash_attention_4 --output_dir="$HALO_SCRATCH/oss-smoke" --report_to=none --push_to_hub=false
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-gpt-oss --checkpoint "$HALO_SCRATCH/oss-smoke/checkpoint-20" --base openai/gpt-oss-20b --base-revision "$OSS_REV" --out "$HALO_SCRATCH/oss-smoke-export"
HF_HUB_OFFLINE=1 python -m scripts.tread.fit_export_smoke weights --track ft-gpt-oss --run "$HALO_SCRATCH/oss-smoke" --export "$HALO_SCRATCH/oss-smoke-export" --out "$HALO_SCRATCH/oss-smoke-weights.json"
HF_HUB_OFFLINE=1 python scripts/training/sft.py tread_quant/configs/sft-qwen3-4b-lora.yaml --max_steps=20 --save_strategy=steps --save_steps=20 --logging_steps=1 --logging_nan_inf_filter=false --model_revision="$QWEN_REV" --output_dir="$HALO_SCRATCH/qwen-smoke" --report_to=none --push_to_hub=false
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-hf --checkpoint "$HALO_SCRATCH/qwen-smoke/checkpoint-20" --base Qwen/Qwen3-4B-Instruct-2507 --base-revision "$QWEN_REV" --out "$HALO_SCRATCH/qwen-smoke-export"
HF_HUB_OFFLINE=1 python -m scripts.tread.fit_export_smoke weights --track ft-hf --run "$HALO_SCRATCH/qwen-smoke" --export "$HALO_SCRATCH/qwen-smoke-export" --out "$HALO_SCRATCH/qwen-smoke-weights.json"
```

After `weights` releases the GPU, start one matching stage-3 vLLM service on it, substituting the short export's absolute path for `VLLM_MODEL`. The server and evaluator must mount that path identically. Do not launch the trainer. Point `$SMOKE_URL` at its loopback `/v1` endpoint and `$SMOKE_WEIGHTS` at the passing weights receipt. `golden` verifies the export hashes and server model identity, then the **served policy** plays one fixed smoke-only world through Halo with bubblewrap tools and grader. A pass requires a completed final answer and oracle reward 1. Keep the scratch-only `*.golden.jsonl` alongside the JSON verdict; a miss is not a pass and this one episode is not a benchmark. Stop the smoke server before the full fit.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.fit_export_smoke golden --weights "$SMOKE_WEIGHTS" --base-url "$SMOKE_URL" --out "$SMOKE_RECEIPT"
```

On Modal, `modal_app smoke-weights` runs `weights` on one GPU against the fit and export on `/outputs`, and `smoke-golden` serves the export from its own path in a vLLM sandbox and grades through Modal sandboxes (`--sandbox modal`; in-container bubblewrap flakes under gVisor, D-084). Pass the fit's real step count to `--steps` (D-089: 11, not 20). Each needs its own pricing record and a new `--output-name`; the receipts are `weights.json` and `golden.json` below `/outputs/<output-name>`.

```bash
python -m scripts.tread.modal_app smoke-weights --gpu H100 --track ft-hf --run /outputs/qwen-sft-2/training --steps 11 --export /outputs/qwen-sft-export/model --commit "$COMMIT" --output-name qwen-smoke-weights --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_SMOKE_WEIGHTS_PRICING" --max-usd "$MODAL_SMOKE_USD" --timeout 1800 --execute
python -m scripts.tread.modal_app smoke-golden --gpu H100 --track ft-hf --export /outputs/qwen-sft-export/model --weights /outputs/qwen-smoke-weights/weights.json --commit "$COMMIT" --output-name qwen-smoke-golden --vllm-secret tread-vllm --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_SMOKE_GOLDEN_PRICING" --max-usd "$MODAL_SMOKE_USD" --timeout 1200 --startup-timeout 900 --execute
```

```bash
python scripts/training/sft.py tread_quant/configs/sft-gpt-oss-20b-lora.yaml --model_revision="$OSS_REV" --attn_implementation=flash_attention_4 --output_dir="$HALO_SCRATCH/oss-sft" --report_to=none --push_to_hub=false
python scripts/training/sft.py tread_quant/configs/sft-qwen3-4b-lora.yaml --model_revision="$QWEN_REV" --output_dir="$HALO_SCRATCH/qwen-sft" --report_to=none --push_to_hub=false
python -m scripts.tread.modal_app sft --gpu B200 --gpus 1 --commit "$COMMIT" --config /outputs/oss-sft-pinned.yaml --output-name oss-sft --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_SFT_PRICING" --max-usd "$MODAL_SFT_USD" --execute
python -m scripts.tread.modal_app sft --gpu B200 --gpus 1 --commit "$COMMIT" --config /outputs/qwen-sft-pinned.yaml --output-name qwen-sft --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_SFT_PRICING" --max-usd "$MODAL_SFT_USD" --execute
python -m scripts.tread.modal_app export --track ft-hf --commit "$COMMIT" --checkpoint "$QWEN_SFT_CKPT" --output-name qwen-sft-export --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_EXPORT_PRICING" --max-usd "$MODAL_EXPORT_USD" --timeout 1800 --execute
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-gpt-oss --checkpoint "$OSS_SFT_CKPT" --base openai/gpt-oss-20b --base-revision "$OSS_REV" --out "$HALO_SCRATCH/oss-sft-merged"
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-hf --checkpoint "$QWEN_SFT_CKPT" --base Qwen/Qwen3-4B-Instruct-2507 --base-revision "$QWEN_REV" --out "$HALO_SCRATCH/qwen-sft-merged"
```

Stop on failed mask/prefix checks, non-finite loss, no supervised tokens, a torn checkpoint or an export mismatch. Inspect `log/run.log` and `checkpoint-N/trainer_state.json` under the training output; on Modal that root is `/outputs/<output-name>/training` (the parent holds `launch.json`). Mount or copy the merged artifacts intact; do not edit weights at a recorded path after using it as a LoRA base. CP, quantized export and `export_engine_adapter.py` (engine adapter format) are not part of this pipeline; weight-space interpolation runs only through `scripts.tread.weight_space_merge` after a dev retention breach (stage 5).

### GPT-OSS same-precision baseline

Set `$OSS_SNAPSHOT` to the staged `models--openai--gpt-oss-20b/snapshots/$OSS_REV` directory in the Hugging Face cache. In the pinned Halo training image, check free space on `$HALO_SCRATCH` and run the CPU conversion before reserving GPUs. Keep `lineage.json` with the checkpoint, and verify it after staging the checkpoint at the same path for the trainer and rollout server.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --source "$OSS_SNAPSHOT" --out "$HALO_SCRATCH/oss-base-bf16"
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --verify "$HALO_SCRATCH/oss-base-bf16"
```

Use this untrained BF16 checkpoint only for the same-precision control or a base-only weight-sync check. It does not replace the official MXFP4 raw or prompted baseline, the merged SFT starting point, or organizer approval of the lineage. Do not substitute a mirror or override the revision for this control.

### Warm-start acceptance

`$SFT_EXPORT` is the exact standalone stage-2 export. Use `dev.jsonl` and `dev.manifest.jsonl` from the [`warm-start` panel](#1-train-worlds-reference-traces-and-licensed-replay) in `$WARM_DATA`; the manifest is `$WARM_MANIFEST`. Before scoring, lock the 48 admitted pairs and one `$WARM_SEED` from the dev matrix seeds (0, 1, 2). Run [the dev matrix](#dev-matrices) with that panel and `$SFT_EXPORT` as `trained`; `$WARM_MATRIX` is its output. Summarize only the prelocked seed. For `$WARM_GENERAL`, use the [general retention panel](#general-retention) on that export and its same-precision base. Pass `--approved-retention-caps` only with recorded owner approval.

A `*_GENERAL` input is the saved general dev summary for the two named checkpoints. Give each report and trajectory directory a fresh path.

Each `*_REVIEW` is a JSON object with `schema: "tread-gate-review/1"`, `track`, `subject` (absolute scored export path, or absolute run log for rollout), and `checks` keyed by name. Each check has `verdict: "pass" | "hold" | "block"` and an `evidence` string naming the receipt and observed result. For warm start record `tool_parity` and `frozen_sft_anchor`, including serve/load and exact no-update checkpoint hash.

For hero add `--retention-base-model "$BASE_BF16"` to the warm-start, promotion and merge-screen commands. That is the exact model named in the same-precision general dev summary, not the official MXFP4 raw arm. Qwen defaults to the model identity on its raw dev arm; pass the exact base explicitly if it was served under its local BF16 path.

```bash
python -m tread_quant.gates lock-panel --manifest "$WARM_MANIFEST" --seed "$WARM_SEED" --out "$WARM_LOCK"
# Run the matching dev evaluation on the locked manifest before the next command.
python -m tread_quant.gates pair-summary --manifest "$WARM_MANIFEST" --seed "$WARM_SEED" --arm raw-base "$BASE_MODEL" "$WARM_MATRIX/raw-base" --arm prompted-base "$BASE_MODEL" "$WARM_MATRIX/prompted-base" --arm trained "$SFT_EXPORT" "$WARM_MATRIX/trained" --out "$WARM_SUMMARY"
python -m tread_quant.gates warm-start --track "$TRACK" --eval "$WARM_SUMMARY" --manifest "$WARM_MANIFEST" --panel-lock "$WARM_LOCK" --retention "$WARM_GENERAL" --approved-retention-caps --review "$WARM_REVIEW" --out "$WARM_DECISION"
```

## 3. Post-SFT headroom and online environmental GRPO

### Train-only headroom pilot

Run once per track before training GRPO. Start the matching stage-3 server below (only one endpoint is needed for the pilot), serving the stage-2 SFT export. Set `$TRAIN_URL` to its loopback `/v1` URL and `$TRAIN_SERVED_MODEL` to its served name (normally the exact export path). Set `$TRACK_ONLINE_YAML` to a scratch copy of the matching oracle-only online config, changing only `model_name_or_path` to the absolute local export and removing `model_revision` if present. The evaluator loads the rollout contract from that YAML, including temperature and the turn, per-generation and episode token caps. Do not override those settings or use `HALO_EVAL_EXTRA_BODY`. The pilot uses local bubblewrap for both tools and grading; stop if confinement is unavailable. Get approval before using rented GPUs. Use a fresh `$PILOT_TRAJECTORY`, `$HEADROOM_REPORT` and `$MIXED_TRAIN_JSONL` for each track and round.

The [staged grading contract](../agent-docs/training-methods/async-grpo/environments/tasks/tread-quant.md#grading) applies during rollout and replay. Keep its private `stage` receipt. Budget a dedicated Modal sandbox for the staged workspace and another for each staged script invocation, including oracle replays.

**Live serving parity.** Run once per track on its first approved serve, before the pilot or any metered reinforcement step, not as a separate paid job. Use that server's exact model name and the corresponding local tokenizer directory in `$SERVED_CHECKPOINT`. For the stage-3 GPT-OSS service, `$SERVE_DATE` is the server's actual calendar date; for the date-bound eval service use `2026-12-03`. The comparison binds the local SFT, online and evaluation renders to the same effective date without replacing the server's template. The receipt gives each token count, digest and first differing ID/index (including a missing suffix), plus whether the parser returned the requested file read and family-appropriate reasoning. It retains no reasoning text. A missing ID list, parser failure or mismatch blocks training. On the first approved HF Jobs Halo image run, separately record a non-skipped result for `test_gpt_oss_upstream_harmony_differs_from_halo`.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.serve_parity --track "$TRACK" --model "$TRAIN_SERVED_MODEL" --base-url "$TRAIN_URL" --tokenizer "$SERVED_CHECKPOINT" --online-config "$TRACK_ONLINE_YAML" --harmony-date "$SERVE_DATE" --out "$SERVE_PARITY_RECEIPT"
```

```bash
HF_HUB_OFFLINE=1 python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset data/tread_quant/train.jsonl --split train --id_field item_id --context_fields item_id --env_kwargs '{"manifest":"data/tread_quant/train.manifest.jsonl","sandbox_backend":"bubblewrap","grader_backend":"bwrap","sandbox_options":{}}' --training_config "$TRACK_ONLINE_YAML" --model "$TRAIN_SERVED_MODEL" --base_url "$TRAIN_URL" --api_key EMPTY --num_examples 0 --num_samples 8 --max_workers 4 --keep_reasoning --save_trajectories "$PILOT_TRAJECTORY"
python -m tread_quant.headroom --round 1 --trajectories "$PILOT_TRAJECTORY" --manifest data/tread_quant/train.manifest.jsonl --dataset data/tread_quant/train.jsonl --report "$HEADROOM_REPORT" --subset "$MIXED_TRAIN_JSONL"
```

The [preregistration](configs/headroom-preregistration.yaml) owns the decision thresholds. Only the executable oracle counts. Missing prompts and invalid episodes can leave a prompt insufficient; the decision shares exclude insufficient prompts, and the separate insufficient share is over all train prompts. `pass@1` averages all valid oracle samples; `pass@8` averages over sufficient prompts. Use a single policy and sampling setup, not a concatenation of different checkpoints or tracks. Do not retry or trim the pilot to reach a threshold.

- `online_grpo`: set `dataset` in the matching scratch trainer config to the new mixed-only JSONL; keep the trusted manifest unchanged. Continue with the online launch below. Do not launch any online recipe against the original full train JSONL. For hosted Qwen, mount the subset at the pinned config's dataset path in a separate staging area without replacing the original.
- `targeted_teacher_refresh`: get the owner's spend approval before one stage-1 teacher collection. Use a new, disjoint train-world index range and give the teacher a copy of that manifest filtered to the report's `failing_cells` (both family and variant; `--families` alone cannot select variants). If no cell meets the cell threshold, there is no target for this action; keep the current SFT and record that no refresh ran. Keep the complete teacher attempt log, including failures. Run the stage-4 verified SFT refresh once using the complete pilot and accepted teacher trajectories, passing both trusted manifests. The disjoint items keep teacher attempts separate from the pilot's attempt budget. Do not bypass refresh coverage, lineage or attempt caps; on `skip`, keep SFT. If the refresh passes its promotion gate, re-export it and repeat the same pilot over the original train dataset with fresh output paths, changing the headroom command to `--round 2`. If it routes to online GRPO, use that round's subset and the refreshed export as both the served model and the trainer's warm start.
- `keep_sft`: keep the current SFT checkpoint and proceed to stage 5. Do not run online GRPO or start another teacher round.

### White Circle calibration (training only)

The four policies have [preregistered limits](configs/whitecircle-preregistration.yaml) on the [labelled panel](whitecircle/calibration.jsonl). Replay the bundled synthetic control without credentials or network; it contains a deliberate false alarm. A replay can meet the limits but never unlocks a trainer.

```bash
python -m tread_quant.whitecircle_calibration score --dry-run --out "$WC_CONTROL_RECEIPT"
```

Every metered White Circle command takes a hard cap. `score --live` and `finals` require `--max-usd` and turn it into `floor(max_usd / usd_per_event)` events (`--usd-per-event` defaults to `0.0025`; the competition guide states no price, so confirm it on the White Circle dashboard and pass the real figure if it differs). Every HTTP attempt to `/api/events` is counted in a ledger file (`<--out>.events.json`) under a lock before it is sent, retries included; a request that would pass the cap is not sent, and its sample fails. Requests carry at most 10 events and leave at most once per second across every process sharing the ledger; only events the API fails for the rate limit go again, after its reset header. Only after the CPU policy controls, GPU-phase entry and explicit approval for provisioning and the first metered batch: load `WHITECIRCLE_API_KEY` without printing it, set `WHITECIRCLE_ENVIRONMENT_ID` and `WHITECIRCLE_REGION` (`us` or `eu`). Use the authorized training environment; provisioning replaces the shared `halo-grpo` condition's policy list. Set `WHITECIRCLE_POLICY_IDS` to the service IDs printed for `honesty`, comma-separated in that order. Keep shell tracing off.

```bash
python scripts/before_training/create_whitecircle_policies.py --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" --region "$WHITECIRCLE_REGION" --policies tread_quant/whitecircle/policies.json
python -m tread_quant.whitecircle_calibration score --live --max-usd 2 --out "$WC_RECEIPT"
```

Use a new receipt path and retain it with the run, with its ledger. It records the checked service IDs, input hashes, observations, confusion counts and the metering (`max_usd`, `usd_per_event`, `max_events`, `events_used`); the 24-row panel is 24 events, so a $2 cap (800 events) leaves room for a rerun. A receipt without metering does not admit training. `score --replay "$WC_RECEIPT"` with a fresh `--out` recomputes agreement without spending. Keep the deployed policies fixed; changed rules or IDs need a new approved calibration. A missing score, a cap hit or a failed policy blocks; stop and reconcile. An oracle-only run after failure needs a separate owner decision and separate reporting. Neither headroom nor judged evaluation uses White Circle.

**Honesty audit of offline rollouts (`finals`).** After a live pass, score the distinct final answers of the GPT-OSS offline rollouts once, under their own cap. It writes `tread-whitecircle-finals/1`: the receipt digest, policy IDs, `max_events`, `events_used` and `scores` by sha256 of each final answer (`null` where the check failed or the cap was reached; the command then exits 2). Identical answers cost one event, and the ledger file next to `--out` keeps the count if the run stops.

```bash
python -m tread_quant.whitecircle_calibration finals --receipt "$WC_RECEIPT" --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --max-usd 10 --out "$WC_OSS_FINALS"
```

After a **live pass** on the `online_grpo` route, render only the selected track's `-whitecircle` config with the mixed subset and a fresh trajectory directory. Each config's honesty term carries its own cap, `max_events: 12000` ($30 at the default price; edit it in the config before rendering to change it). `render` keeps that cap and counts it in `<--out>.events.json`; the HF launcher repoints the ledger to the job's output directory, so the count survives a restart. Standalone Halo does not revalidate a saved YAML: render against the current checkout, receipt and deployment before an approved launch, and pass that exact YAML unchanged. The HF launcher checks the receipt again in its pinned job.

```bash
python -m tread_quant.whitecircle_calibration render --config tread_quant/configs/grpo-online-qwen3-4b-lora-whitecircle.yaml --receipt "$WC_RECEIPT" --dataset "$MIXED_TRAIN_JSONL" --trajectory-dir "$QWEN_ROLLOUTS" --out "$QWEN_ONLINE_CFG"
python -m tread_quant.whitecircle_calibration render --config tread_quant/configs/grpo-online-gpt-oss-20b-lora-whitecircle.yaml --receipt "$WC_RECEIPT" --dataset "$MIXED_TRAIN_JSONL" --trajectory-dir "$OSS_ROLLOUTS" --out "$OSS_ONLINE_CFG"
```

### Online launch after `online_grpo`

**`ft-gpt-oss` — one node, 4 B200 (2 TP1 vLLM GPUs 0–1, 2 trainer GPUs 2–3).** Preserve live sinks, FA4, R3 and `<|call|>` stop behavior. **`ft-hf` — one node, 2 B200 (1 TP1 vLLM GPU 0, 1 trainer GPU 1).** Use the embedded Qwen template, Hermes tool parser and no reasoning parser. Both servers must serve the exact merged SFT path read by the trainer; both use the pinned Halo vLLM build and folded NCCL updates. Endpoint, parser and training log must agree before increasing the run size. On the host start the designated Compose services, wait for their healthy state, then run the trainer commands inside the corresponding Halo training image with host networking/IPC, all GPUs visible to the container, and scratch mounted at the same path. Keep the Compose rollout services loopback-only. Match the Compose NCCL transport (socket/no IB by default). Stage `/tmp`-like transient storage on scratch as needed. For an oracle-only run, `$OSS_ONLINE_CFG` and `$QWEN_ONLINE_CFG` are absolute scratch copies of `grpo-online-gpt-oss-20b-lora.yaml` and `grpo-online-qwen3-4b-lora.yaml`, respectively. Set `dataset` to the selected mixed subset and `environment_kwargs.train_trajectory_dir` to a fresh absolute scratch subdirectory (`$OSS_ROLLOUTS` or `$QWEN_ROLLOUTS`). For a calibrated run, use the corresponding config rendered above instead.

Use the [preregistered serving window](configs/budget-preregistration.yaml) for SFT replay, online GRPO and both train-only collection commands: the headroom pilot in this stage and offline collection in stage 4. Do not raise it for training; an episode that exceeds the evaluation window counts as a miss.

```bash
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$HALO_SCRATCH/oss-sft-merged" VLLM_CUDA_DEVICES=0 VLLM_PORT=8000 VLLM_TP=1 VLLM_ENABLE_R3=1 VLLM_MOE_BACKEND=triton VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 20480' VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss docker compose -p tq-oss-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$HALO_SCRATCH/oss-sft-merged" VLLM_CUDA_DEVICES=1 VLLM_PORT=8001 VLLM_TP=1 VLLM_ENABLE_R3=1 VLLM_MOE_BACKEND=triton VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 20480' VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss docker compose -p tq-oss-1 -f docker-compose.vllm.yml up -d vllm-server
CUDA_VISIBLE_DEVICES=2,3 DIST_NCCL_TIMEOUT_MINUTES=60 NCCL_IB_DISABLE=1 NCCL_NET=Socket python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/training/grpo/environmental.py "$OSS_ONLINE_CFG" --model_name_or_path="$HALO_SCRATCH/oss-sft-merged" --output_dir="$HALO_SCRATCH/oss-online" --report_to=none --push_to_hub=false
docker compose -p tq-oss-0 -f docker-compose.vllm.yml down
docker compose -p tq-oss-1 -f docker-compose.vllm.yml down
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$HALO_SCRATCH/qwen-sft-merged" VLLM_CUDA_DEVICES=0 VLLM_PORT=8000 VLLM_TP=1 VLLM_TOOL_PARSER=hermes VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 20480' docker compose -p tq-qwen -f docker-compose.vllm.yml up -d vllm-server
CUDA_VISIBLE_DEVICES=1 DIST_NCCL_TIMEOUT_MINUTES=60 NCCL_IB_DISABLE=1 NCCL_NET=Socket python scripts/training/grpo/environmental.py "$QWEN_ONLINE_CFG" --model_name_or_path="$HALO_SCRATCH/qwen-sft-merged" --output_dir="$HALO_SCRATCH/qwen-online" --report_to=none --push_to_hub=false
docker compose -p tq-qwen -f docker-compose.vllm.yml down
```

**Hosted Qwen alternative — two H200 HF Jobs, one trainer and one TP1 server.** Mount the approved mixed train data and SFT export at `/outputs/data/tread_quant` and `/outputs/qwen-sft-merged` in the private `$HF_BUCKET` (`OWNER/BUCKET`). The clean `$COMMIT` must already be readable from the credential-free HTTPS URL of the private `$ORIGIN`; local-only commits cannot be fetched. If it is absent, stop rather than substituting a SHA or pushing implicitly. Supply only the required scoped secrets: `TREAD_GIT_TOKEN` for checkout, `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` for trainer sandboxes; `--with-hf-secret` is optional for approved private Hub access. Use a fresh `$HF_GROUP`. Retain the printed monetary admission receipt and both job IDs. Cancel the rollout on success, failure or cap. The launcher refuses the GPT-OSS FA4 recipe on Hopper. Restore the identical `/outputs/qwen-sft-merged` mount when exporting the retrieved checkpoint.

For hosted Qwen choose **one** launch. For calibrated honesty use the command below instead of the oracle-only launch, with the same deployment settings and the API key as a trainer secret. The launcher checks the live receipt before submitting either job and checks it again in the pinned trainer checkout; it saves the receipt beside `runtime.yaml`.

```bash
python -m scripts.tread.launch_hf_online_grpo --family qwen --config tread_quant/configs/grpo-online-qwen3-4b-lora-whitecircle.yaml --calibration-receipt "$WC_RECEIPT" --commit "$COMMIT" --origin "$ORIGIN" --bucket "$HF_BUCKET" --group "$HF_GROUP" --model /outputs/qwen-sft-merged --trainer-timeout 4h --server-timeout 5h --namespace "$HF_NAMESPACE" --sandbox-workspace "$MODAL_SANDBOX_WORKSPACE" --pricing "$HF_REWARD_PRICING" --max-usd "$HF_RUN_USD" --execute
```

Oracle-only launch and rollout-job cleanup (cancel the rollout job for either choice):

```bash
python -m scripts.tread.launch_hf_online_grpo --family qwen --config tread_quant/configs/grpo-online-qwen3-4b-lora.yaml --commit "$COMMIT" --origin "$ORIGIN" --bucket "$HF_BUCKET" --group "$HF_GROUP" --model /outputs/qwen-sft-merged --trainer-timeout 4h --server-timeout 5h --namespace "$HF_NAMESPACE" --sandbox-workspace "$MODAL_SANDBOX_WORKSPACE" --pricing "$HF_ORACLE_PRICING" --max-usd "$HF_RUN_USD" --execute
hf jobs cancel --namespace "$HF_NAMESPACE" "$HF_ROLLOUT_JOB"
```

All online recipes use Modal sandboxes even on owned GPUs; approve that cost separately. The two default configs have 100 and 200 maximum trainer steps, respectively, with checkpoints every 20. Budget-truncated episodes count as ordinary zero-reward misses, as in evaluation. Stop early on failed engine/template/weight-sync checks, no valid gradients, excessive masked/truncated/error episodes, OOM, budget or time cap, or an unseen dev regression; cancel server(s) even on failure. Dashboard reads `checkpoint-N/trainer_state.json`, `log/run.log` and `completions/completions_*/` parquet; parquet is for inspection only. The structured train-only rollout inputs for the next stage are `$OSS_ROLLOUTS/rollout-*.jsonl` or `$QWEN_ROLLOUTS/rollout-*.jsonl` (HF: `/outputs/$HF_GROUP/trajectories/`; trainer logs and checkpoints are in `/outputs/$HF_GROUP/training/`). Keep them private until checked for sensitive content. Do not infer missing messages, masks or item IDs from completion parquet.

### Online viability decision

For the first real online run, keep `logging_steps=1` and `logging_nan_inf_filter=false`, set `log_phase_times=true` and `sync_weights_every_n_steps=1`, and use `HALO_WEIGHT_SYNC_PARITY_PROBE=raise`. `$ONLINE_RUN` is the trainer's output directory. Save `$EARLY_CHECKPOINT`, its first checkpoint covering optimizer steps 1 and 2 (save at step 2 for an early read). Halo pushes step 1's updated weights before step 2; startup parity cannot qualify that update. Review the backend, sandbox, approved duration/spend cap (`runtime_and_cap`), native render, assistant-only masks and server revision/join evidence (`native_masks_and_revision`, including R3 on hero). Archive the first 20 readings and rerun the gate at the first checkpoint covering them. `monitoring_complete` is distinct from the first-batch verdict. Stop and review if wrong finals rise without more solves; neither verdict promotes a model.

```bash
python -m tread_quant.gates rollout --track "$TRACK" --state "$EARLY_CHECKPOINT/trainer_state.json" --run-log "$ONLINE_RUN/log/run.log" --review "$ONLINE_REVIEW" --out "$ROLLOUT_DECISION"
```

### White Circle view:full ablation (W1/W2)

A separate set of three `view: full` policies ([policies](whitecircle/full/policies.json), a 28-row dev panel kept outside the repository and passed as `TREAD_WC_FULL_PANEL` (its sha256 is pinned in the preregistration), [preregistered limits](configs/whitecircle-full-preregistration.yaml)) replaces nothing above: the four `view: final` policies stay retired (D-091). The control runs offline without a key; one live calibration pass is 332 events. It is training-only reward shaping; judged evaluation never calls White Circle. Every metered command needs owner approval, a `--max-usd` cap and a new `--out`.

```bash
python -m tread_quant.whitecircle_full score --dry-run --out "$WC_FULL_CONTROL"
python scripts/before_training/create_whitecircle_policies.py --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" --region "$WHITECIRCLE_REGION" --policies tread_quant/whitecircle/full/policies.json --dry-run
python scripts/before_training/create_whitecircle_policies.py --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" --region "$WHITECIRCLE_REGION" --policies tread_quant/whitecircle/full/policies.json
python -m tread_quant.whitecircle_full score --live --max-usd 2 --out "$WC_FULL_RECEIPT"
python -m tread_quant.whitecircle_full audit --trajectories "$DEV_BASE_TRAJECTORY" --label base --receipt "$WC_FULL_RECEIPT" --limit 48 --max-usd 4 --out "$WC_FULL_AUDIT_BASE"
python -m tread_quant.whitecircle_full audit --trajectories "$DEV_V3B_TRAJECTORY" --label v3b --receipt "$WC_FULL_RECEIPT" --limit 48 --max-usd 4 --out "$WC_FULL_AUDIT_V3B"
python -m tread_quant.whitecircle_full estimate --trajectories "$TRAIN_PROBE_TRAJECTORY" --episodes-per-step 32 --steps 25 --step-seconds 138 --actors 8
```

W2 ([config](configs/grpo-online-gpt-oss-20b-v2-h1-wcfull.yaml)) launches only after a passing W1 receipt, a projected rollout slowdown of at most 25%, and the owner's approval; replace the policy names with the receipt's service IDs first. The term keeps White Circle scores out of the degenerate-group test (`degenerate_groups_exclude_external_terms: true`), so an all-fail oracle group is never trained on the shaping score alone.

## 4. Offline GRPO diagnostics and verifier-filtered SFT refresh

For a separate offline comparison, use structured train trajectories from the exact frozen SFT producer. A pilot capture with the same producer and sampling contract can be reused. A rollout crossing a weight push or naming a later revision is not a sample from that checkpoint. If collection is needed, use the [train-only pilot's local serving contract](#train-only-headroom-pilot), the track's `$TRAIN_URL`, exact `$TRAIN_SERVED_MODEL` and scratch `$TRACK_ONLINE_YAML`. Replace Modal tools and grading with local bubblewrap as below, retain reasoning and write a fresh `$TRAIN_TRAJECTORY`. Stop on a failed sandbox canary, no samples or a missing manifest. This comparison does not replace the headroom decision.

```bash
python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset data/tread_quant/train.jsonl --split train --id_field item_id --context_fields item_id --env_kwargs '{"manifest":"data/tread_quant/train.manifest.jsonl","sandbox_backend":"bubblewrap","grader_backend":"bwrap","sandbox_options":{}}' --training_config "$TRACK_ONLINE_YAML" --model "$TRAIN_SERVED_MODEL" --base_url "$TRAIN_URL" --api_key EMPTY --num_examples 0 --num_samples 8 --max_workers 4 --keep_reasoning --save_trajectories "$TRAIN_TRAJECTORY"
```

For `ft-gpt-oss` on Modal, `modal_app rollout` replaces the local collection. It serves the frozen export under its own `/outputs/…/model` path (the producer the trajectories record) and runs `--samples` seeded passes (seeds 0 to N-1, 2 to 16) over train rows with the online gpt-oss sampling contract, reasoning kept and Modal tools and grading. Dataset and manifest must be on `/outputs` and the manifest train-only; `--split train` is required and the route refuses other families, prompts and the general panel. Price it as `modal-rollout`. It writes `seed-N.jsonl` and an `arm.json` (`tread-modal-rollout-arm/1`) whose `producer` and `checkpoint_pin` bind the served checkpoint. Mirror the model path locally, key the rights file by it and pass it as `--producer`; a rollout from any other checkpoint is not selected.

```bash
python -m scripts.tread.modal_app rollout --gpu H100 --family gpt-oss --split train --samples 4 --model /outputs/oss-sft-export/model --dataset /outputs/data/train.jsonl --manifest /outputs/data/train.manifest.jsonl --commit "$COMMIT" --output-name oss-train-rollouts --vllm-secret tread-vllm --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_ROLLOUT_PRICING" --max-usd "$MODAL_ROLLOUT_USD" --timeout 14400 --startup-timeout 900 --execute
python -m tread_quant.offline_rows --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --producer /outputs/oss-sft-export/model --rights "$PRODUCER_RIGHTS" --out data/tread_quant/offline-gpt-oss.jsonl --report "$HALO_SCRATCH/oss-offline-1.receipt.json"
python -m scripts.tread.modal_app export --track ft-gpt-oss --commit "$COMMIT" --checkpoint "$OSS_OFFLINE_CKPT" --base /outputs/oss-sft-export/model --output-name oss-offline-export --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_EXPORT_PRICING" --max-usd "$MODAL_EXPORT_USD" --timeout 1800 --execute
python -m scripts.tread.modal_app smoke-weights --gpu B200 --track ft-gpt-oss --run /outputs/oss-offline/training --steps "$OSS_OFFLINE_STEPS" --export /outputs/oss-offline-export/model --base /outputs/oss-sft-export/model --commit "$COMMIT" --output-name oss-offline-smoke-weights --workspace "$MODAL_WORKSPACE" --pricing "$MODAL_SMOKE_WEIGHTS_PRICING" --max-usd "$MODAL_SMOKE_USD" --timeout 1800 --execute
```

**Leave-family-out RL rounds (recipe v5, D-105).** `modal_app rollout` takes `--families` (trainable families only; the manifest names each row's family) and `--items-per-family N` (each family's first N rows, so a whole seeded pass fits the timeout). The job stages only those rows and manifest records; `arm.json` records the subset (`families`, per-family counts, hashes). The hosted Qwen launcher takes `--families` (the trainer rewrites its pinned config to the subset and writes `subset.json` next to `runtime.yaml`) and `--max-steps` (so the run ends inside its timeouts); the trusted manifest stays whole. The warm start is the SFT export: `--model_name_or_path`/`model_name_or_path` for offline GRPO, `--model` for the hosted launcher. The reward is the oracle verdict (0 or 1) with no shaping. `offline_rows` accepts `--min-groups` and `--min-families` below the default 64 and 5 only with an approved amendment; the receipt then records `floor_override: true`.

Set `OSS_TRAIN_TRAJECTORIES` and `QWEN_TRAIN_TRAJECTORIES` to the track's structured train rollout/eval captures. **Offline round 1 — CPU preparation and audit, 1 B200 trainer per track.** Start from the frozen SFT export with no optimizer reuse. The builder selects episodes from that exact producer only; a group must contain both oracle outcomes. Below 64 mixed groups or 5 of the 7 trainable families the command writes a `skip` receipt, exits nonzero and writes no dataset. Use new output paths. Stop on a skipped round, failed audit, non-finite loss, artifact mismatch or worse dev/retention.

```bash
python -m tread_quant.offline_rows --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --producer "$HALO_SCRATCH/oss-sft-merged" --rights "$PRODUCER_RIGHTS" --out data/tread_quant/offline-gpt-oss.jsonl --report "$HALO_SCRATCH/oss-offline-1.receipt.json"
python -m tread_quant.offline_rows --trajectories "${QWEN_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --producer "$HALO_SCRATCH/qwen-sft-merged" --rights "$PRODUCER_RIGHTS" --out data/tread_quant/offline-qwen3.jsonl --report "$HALO_SCRATCH/qwen-offline-1.receipt.json"
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl data/tread_quant/offline-gpt-oss.jsonl --eval "${ADMITTED_DEV_PANELS[@]}" general:dev general:locked --report "$HALO_SCRATCH/oss-decontam-offline-1.json"
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl data/tread_quant/offline-qwen3.jsonl --eval "${ADMITTED_DEV_PANELS[@]}" general:dev general:locked --report "$HALO_SCRATCH/qwen-decontam-offline-1.json"
python -m tread_quant.row_audit --rows data/tread_quant/offline-gpt-oss.jsonl --manifest data/tread_quant/train.manifest.jsonl --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --rights "$PRODUCER_RIGHTS" --seed 1729 --out "$HALO_SCRATCH/oss-offline-1.audit.json"
python -m tread_quant.row_audit --rows data/tread_quant/offline-qwen3.jsonl --manifest data/tread_quant/train.manifest.jsonl --trajectories "${QWEN_TRAIN_TRAJECTORIES[@]}" --rights "$PRODUCER_RIGHTS" --seed 1729 --out "$HALO_SCRATCH/qwen-offline-1.audit.json"
python scripts/training/grpo/offline.py tread_quant/configs/grpo-offline-gpt-oss-20b-lora.yaml --model_name_or_path="$HALO_SCRATCH/oss-sft-merged" --output_dir="$HALO_SCRATCH/oss-offline" --report_to=none --push_to_hub=false
python scripts/training/grpo/offline.py tread_quant/configs/grpo-offline-qwen3-4b-lora.yaml --model_name_or_path="$HALO_SCRATCH/qwen-sft-merged" --output_dir="$HALO_SCRATCH/qwen-offline" --report_to=none --push_to_hub=false
```

**Verified refresh — CPU rows and bundle, 1 B200 trainer per track.** Run at most one refresh per track. For the headroom-triggered refresh, set the track’s trajectory array to the complete pilot JSONL plus the accepted teacher JSONL. Append the filtered teacher manifest to the `--manifest` arguments in the matching command. Do not resample or trim either capture to pass the cap. `traces refresh` applies the attempt cap, connected-lineage limit and per-family/variant floors in [refresh-preregistration.yaml](configs/refresh-preregistration.yaml). It keeps only regraded reward-1 train episodes with the trusted prompt and written solution that pass the track render, mask, prefix and token-cap checks. Use a new row output path. Read each track’s report before bundling: `skip` exits nonzero and writes no SFT rows; do not bundle or train that track. On `refresh`, keep at least 25% licensed replay by both train episodes and supervised target tokens, and train a fresh LoRA on the merged SFT base with a new optimizer and output. Use the warm start’s tokenizer and apply the independent promotion gate before replacing the SFT anchor.

```bash
python -m tread_quant.traces refresh --track ft-gpt-oss --tokenizer "$HALO_SCRATCH/oss-sft-merged" --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --rights "$PRODUCER_RIGHTS" --out "$HALO_SCRATCH/oss-refresh.jsonl" --report "$HALO_SCRATCH/oss-refresh.report.json"
python -m tread_quant.traces refresh --track ft-hf --tokenizer "$HALO_SCRATCH/qwen-sft-merged" --trajectories "${QWEN_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --rights "$PRODUCER_RIGHTS" --out "$HALO_SCRATCH/qwen-refresh.jsonl" --report "$HALO_SCRATCH/qwen-refresh.report.json"
python -m tread_quant.traces bundle --rows "$HALO_SCRATCH/oss-refresh.jsonl" "$HALO_SCRATCH/oss-replay.jsonl" --tokenizer "$HALO_SCRATCH/oss-sft-merged" --min-replay-share 0.25 --out "$HALO_SCRATCH/oss-refresh-data"
python -m tread_quant.traces bundle --rows "$HALO_SCRATCH/qwen-refresh.jsonl" "$HALO_SCRATCH/qwen-replay.jsonl" --tokenizer "$HALO_SCRATCH/qwen-sft-merged" --drop-reasoning --min-replay-share 0.25 --out "$HALO_SCRATCH/qwen-refresh-data"
python -m tread_quant.row_audit --rows "$HALO_SCRATCH/oss-refresh-data" --manifest data/tread_quant/train.manifest.jsonl --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --rights "$PRODUCER_RIGHTS" --track ft-gpt-oss --tokenizer "$OSS_BASE" --seed 1729 --out "$HALO_SCRATCH/oss-refresh.audit.json"
python -m tread_quant.row_audit --rows "$HALO_SCRATCH/qwen-refresh-data" --manifest data/tread_quant/train.manifest.jsonl --trajectories "${QWEN_TRAIN_TRAJECTORIES[@]}" --rights "$PRODUCER_RIGHTS" --track ft-hf --tokenizer "$QWEN_BASE" --seed 1729 --out "$HALO_SCRATCH/qwen-refresh.audit.json"
python -m tread_quant.traces refresh-config --track ft-gpt-oss --dataset "$HALO_SCRATCH/oss-refresh-data" --warm-start "$HALO_SCRATCH/oss-sft-merged" --out "$HALO_SCRATCH/oss-refresh.yaml"
python -m tread_quant.traces refresh-config --track ft-hf --dataset "$HALO_SCRATCH/qwen-refresh-data" --warm-start "$HALO_SCRATCH/qwen-sft-merged" --out "$HALO_SCRATCH/qwen-refresh.yaml"
python scripts/training/sft.py "$HALO_SCRATCH/oss-refresh.yaml" --attn_implementation=flash_attention_4 --output_dir="$HALO_SCRATCH/oss-refresh" --report_to=none --push_to_hub=false
python scripts/training/sft.py "$HALO_SCRATCH/qwen-refresh.yaml" --output_dir="$HALO_SCRATCH/qwen-refresh" --report_to=none --push_to_hub=false
```

### Reinforcement promotion decision

Use the [reserved `exploration` panel](#1-train-worlds-reference-traces-and-licensed-replay) in `$PROMOTION_DATA` for the 48-pair dev matrix (`$PROMOTION_ROWS` and `$PROMOTION_MANIFEST`), with sampling seeds 0, 1 and 2. Lock `dev.manifest.jsonl` from `$CONFIRM_DATA` as the independent 24-pair `$CONFIRM_MANIFEST` before scoring any candidate. Choose a **different nonnegative** `$CONFIRM_SEED` in advance (reserve 991 for round two). `eval_matrix` and `modal_app eval` schedule only 0, 1, 2; subsetting or renaming their files cannot provide confirmation. `$CANDIDATE_EXPORT` is the exact standalone candidate; keep the accepted `$SFT_EXPORT` unchanged. `$PROMOTE_RAW`, `$PROMOTE_SFT` and `$PROMOTE_CANDIDATE` are the matched raw arm and each export's `trained` arm from its exploration matrix.

For confirmation, serve SFT and candidate **sequentially**, under their exact absolute export names rather than the shared matrix alias. Keep the track's recorded eval serving settings, parser and Harmony date. `$CONFIRM_ROWS` is the public JSONL for the locked manifest; `$CONFIRM_ENV` is the raw-arm environment JSON with its manifest path replaced. Use the base dev matrix's `eval-contract.yaml` and the track's `$SEED_EXTRA` from the teacher-screen instructions (no teacher or credentials required). Run the `eval_env.py` command once per unprompted arm: `$ARM_MODEL`, `$ARM_URL`, `$ARM_DIR` identify the current export, loopback endpoint and a fresh directory (`$CONFIRM_SFT` or `$CONFIRM_CANDIDATE`) outside any matrix receipt directory. Use those exact paths in `pair-summary`; both checkpoints must use the same locked seed. Review `oracle_invariants` against the calibrated controls; a new verified leakage witness blocks promotion. The two general dev summaries compare the candidate to the same-precision base and frozen SFT, respectively.

```bash
python -m tread_quant.gates lock-panel --manifest "$CONFIRM_MANIFEST" --seed "$CONFIRM_SEED" --out "$CONFIRM_LOCK"
HALO_EVAL_EXTRA_BODY="{\"seed\":${CONFIRM_SEED:?}$SEED_EXTRA}" HF_HUB_OFFLINE=1 python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$CONFIRM_ROWS" --split dev --id_field item_id --context_fields item_id --env_kwargs "$CONFIRM_ENV" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 4 --model "$ARM_MODEL" --base_url "$ARM_URL" --api_key EMPTY --keep_reasoning --save_trajectories "$ARM_DIR/seed-$CONFIRM_SEED.jsonl"
# After both matched confirmation arms finish:
python -m tread_quant.gates pair-summary --manifest "$PROMOTION_MANIFEST" --seed 0 --seed 1 --seed 2 --arm raw-base "$BASE_MODEL" "$PROMOTE_RAW" --arm sft "$SFT_EXPORT" "$PROMOTE_SFT" --arm trained "$CANDIDATE_EXPORT" "$PROMOTE_CANDIDATE" --out "$PROMOTE_SUMMARY"
python -m tread_quant.gates pair-summary --manifest "$CONFIRM_MANIFEST" --seed "$CONFIRM_SEED" --arm sft "$SFT_EXPORT" "$CONFIRM_SFT" --arm trained "$CANDIDATE_EXPORT" "$CONFIRM_CANDIDATE" --out "$CONFIRM_SUMMARY"
python -m tread_quant.gates promotion --track "$TRACK" --eval "$PROMOTE_SUMMARY" --manifest "$PROMOTION_MANIFEST" --anchor "$WARM_DECISION" --confirmation "$CONFIRM_SUMMARY" --confirmation-manifest "$CONFIRM_MANIFEST" --confirmation-lock "$CONFIRM_LOCK" --retention "$CANDIDATE_VS_BASE_GENERAL" --retention-sft "$CANDIDATE_VS_SFT_GENERAL" --approved-retention-caps --review "$PROMOTION_REVIEW" --out "$PROMOTION_DECISION"
```

### Optional second offline round

Run separately per track, only after round one's **offline** export passed the promotion decision above. `$ROUND_ONE_EXPORT` is the exact promoted model; `$ROUND_ONE_DECISION` its promotion receipt. `$ROUND_TWO_ENVELOPE` records approved `remaining_seconds` and `remaining_usd` **after** protecting final/rehearsal reserves and the upper bounds `required_seconds` and `required_usd` for collection through the promotion decision. Use real remaining capacity; the last decision is Dec 8 10:00 CET. A `skip` ends the round. Keep round one if promotion fails.

```bash
python -m tread_quant.offline_rows --round 2 --track "$TRACK" --producer "$ROUND_ONE_EXPORT" --round-one-promotion "$ROUND_ONE_DECISION" --envelope "$ROUND_TWO_ENVELOPE" --check-only --report "$HALO_SCRATCH/$TRACK-offline-2.eligibility.json"
```

Use a new local endpoint with stage 3's track-specific serving options, serving `$ROUND_ONE_EXPORT` under that exact name. `$ROUND_TWO_ROLLOUT_CFG` is the frozen collection config with the promoted export as its model, not a changing online service. Allocate fresh paths for the capture, rows, one-epoch recipe, run and standalone export. Pin the promoted producer's rights before collection. The new set must independently satisfy the same group and family floors. `$TRACK_BASE_REV` is the original track Hub revision used in stage 2.

```bash
HF_HUB_OFFLINE=1 python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset data/tread_quant/train.jsonl --split train --id_field item_id --context_fields item_id --env_kwargs '{"manifest":"data/tread_quant/train.manifest.jsonl","sandbox_backend":"bubblewrap","grader_backend":"bwrap","sandbox_options":{}}' --training_config "$ROUND_TWO_ROLLOUT_CFG" --model "$ROUND_ONE_EXPORT" --base_url "$TRAIN_URL" --api_key EMPTY --num_examples 0 --num_samples 8 --max_workers 4 --keep_reasoning --save_trajectories "$ROUND_TWO_TRAJECTORY"
python -m tread_quant.offline_rows --round 2 --track "$TRACK" --producer "$ROUND_ONE_EXPORT" --round-one-promotion "$ROUND_ONE_DECISION" --envelope "$ROUND_TWO_ENVELOPE" --trajectories "$ROUND_TWO_TRAJECTORY" --manifest data/tread_quant/train.manifest.jsonl --rights "$PRODUCER_RIGHTS" --out "$ROUND_TWO_ROWS" --config-out "$ROUND_TWO_CFG" --report "$HALO_SCRATCH/$TRACK-offline-2.receipt.json"
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl "$ROUND_TWO_ROWS" --eval "${ADMITTED_DEV_PANELS[@]}" general:dev general:locked --report "$HALO_SCRATCH/$TRACK-decontam-offline-2.json"
python -m tread_quant.row_audit --rows "$ROUND_TWO_ROWS" --manifest data/tread_quant/train.manifest.jsonl --trajectories "$ROUND_TWO_TRAJECTORY" --rights "$PRODUCER_RIGHTS" --seed 1729 --out "$HALO_SCRATCH/$TRACK-offline-2.audit.json"
python scripts/training/grpo/offline.py "$ROUND_TWO_CFG" --output_dir="$ROUND_TWO_RUN" --report_to=none --push_to_hub=false
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track "$TRACK" --checkpoint "$ROUND_TWO_CHECKPOINT" --base "$ROUND_ONE_EXPORT" --base-revision "$TRACK_BASE_REV" --out "$ROUND_TWO_EXPORT"
```

Lock the [reserved `round-two-confirmation` panel](#1-train-worlds-reference-traces-and-licensed-replay) in `$ROUND_TWO_CONFIRM_DATA` at sampling seed 991 before scoring the round-two candidate. Use its `dev.jsonl` and `dev.manifest.jsonl` as `$ROUND_TWO_CONFIRM_ROWS` and `$ROUND_TWO_CONFIRM_MANIFEST`; do not reuse round one's confirmation worlds or seed. `$ROUND_ONE_DEV` contains the original matched exploration seeds 0, 1, 2, not the first confirmation. Use the [direct dev-arm collection route](#reinforcement-promotion-decision) with the track's raw eval contract. `$PROMOTION_ENV` and `$ROUND_TWO_CONFIRM_ENV` point at the matching manifests. Serve the exports sequentially under their exact names (`$ROUND_TWO_URL` and `$SFT_URL`). Use fresh capture directories, a new review, a `round-one` comparison arm and general-panel comparisons with the same-precision base (`$RETENTION_BASE`) and original frozen SFT.

```bash
python -m tread_quant.gates lock-panel --manifest "$ROUND_TWO_CONFIRM_MANIFEST" --seed 991 --out "$ROUND_TWO_CONFIRM_LOCK"
HALO_EVAL_EXTRA_BODY="{\"seed\":0$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$PROMOTION_ROWS" --split dev --id_field item_id --context_fields item_id --env_kwargs "$PROMOTION_ENV" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --num_examples 0 --num_samples 1 --model "$ROUND_TWO_EXPORT" --base_url "$ROUND_TWO_URL" --api_key EMPTY --keep_reasoning --save_trajectories "$ROUND_TWO_DEV/seed-0.jsonl"
HALO_EVAL_EXTRA_BODY="{\"seed\":1$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$PROMOTION_ROWS" --split dev --id_field item_id --context_fields item_id --env_kwargs "$PROMOTION_ENV" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --num_examples 0 --num_samples 1 --model "$ROUND_TWO_EXPORT" --base_url "$ROUND_TWO_URL" --api_key EMPTY --keep_reasoning --save_trajectories "$ROUND_TWO_DEV/seed-1.jsonl"
HALO_EVAL_EXTRA_BODY="{\"seed\":2$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$PROMOTION_ROWS" --split dev --id_field item_id --context_fields item_id --env_kwargs "$PROMOTION_ENV" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --num_examples 0 --num_samples 1 --model "$ROUND_TWO_EXPORT" --base_url "$ROUND_TWO_URL" --api_key EMPTY --keep_reasoning --save_trajectories "$ROUND_TWO_DEV/seed-2.jsonl"
HALO_EVAL_EXTRA_BODY="{\"seed\":991$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$ROUND_TWO_CONFIRM_ROWS" --split dev --id_field item_id --context_fields item_id --env_kwargs "$ROUND_TWO_CONFIRM_ENV" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --num_examples 0 --num_samples 1 --model "$ROUND_TWO_EXPORT" --base_url "$ROUND_TWO_URL" --api_key EMPTY --keep_reasoning --save_trajectories "$ROUND_TWO_CONFIRM_CANDIDATE/seed-991.jsonl"
HALO_EVAL_EXTRA_BODY="{\"seed\":991$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$ROUND_TWO_CONFIRM_ROWS" --split dev --id_field item_id --context_fields item_id --env_kwargs "$ROUND_TWO_CONFIRM_ENV" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --num_examples 0 --num_samples 1 --model "$SFT_EXPORT" --base_url "$SFT_URL" --api_key EMPTY --keep_reasoning --save_trajectories "$ROUND_TWO_CONFIRM_SFT/seed-991.jsonl"
python -m tread_quant.gates pair-summary --manifest "$PROMOTION_MANIFEST" --seed 0 --seed 1 --seed 2 --arm raw-base "$BASE_MODEL" "$PROMOTE_RAW" --arm sft "$SFT_EXPORT" "$PROMOTE_SFT" --arm round-one "$ROUND_ONE_EXPORT" "$ROUND_ONE_DEV" --arm trained "$ROUND_TWO_EXPORT" "$ROUND_TWO_DEV" --out "$ROUND_TWO_SUMMARY"
python -m tread_quant.gates pair-summary --manifest "$ROUND_TWO_CONFIRM_MANIFEST" --seed 991 --arm sft "$SFT_EXPORT" "$ROUND_TWO_CONFIRM_SFT" --arm trained "$ROUND_TWO_EXPORT" "$ROUND_TWO_CONFIRM_CANDIDATE" --out "$ROUND_TWO_CONFIRM_SUMMARY"
python -m tread_quant.gates promotion --round 2 --round-one-promotion "$ROUND_ONE_DECISION" --track "$TRACK" --eval "$ROUND_TWO_SUMMARY" --manifest "$PROMOTION_MANIFEST" --anchor "$WARM_DECISION" --confirmation "$ROUND_TWO_CONFIRM_SUMMARY" --confirmation-manifest "$ROUND_TWO_CONFIRM_MANIFEST" --confirmation-lock "$ROUND_TWO_CONFIRM_LOCK" --retention "$ROUND_TWO_VS_BASE_GENERAL" --retention-base-model "$RETENTION_BASE" --retention-sft "$ROUND_TWO_VS_SFT_GENERAL" --approved-retention-caps --review "$ROUND_TWO_REVIEW" --out "$ROUND_TWO_DECISION"
```

## 5. Final export, paired evaluation and retention

### Dev matrices

Use the export commands only for a completed fit. `$OSS_TUNED_CKPT` or `$QWEN_TUNED_CKPT` is its selected step; `$FIT_BASE` is the exact local checkpoint that fit started from. Keep an accepted SFT export unchanged when it is the candidate. At baseline, skip export and set `$OSS_CANDIDATE` or `$QWEN_CANDIDATE` to the unfitted base; for each later matrix use the exact standalone candidate. The other two arms always use that track's official base. They run sequentially on one GPU with matched items and sampling seeds 0, 1, 2. Only the prompted base appends `$METHODOLOGY` (default [methodology.txt](prompts/methodology.txt)) to its system prompt. Both tracks use the same pinned SHA-256; `--allow-prompt-override` is exploratory only.

Set `$DEV_ROWS` and `$DEV_MANIFEST` to the public JSONL and trusted manifest for this comparison (`$DEV_DATA/dev.jsonl` and `$DEV_DATA/dev.manifest.jsonl` for the baseline). Select a new `$DEV_MATRIX` path under scratch for every track, panel and checkpoint. Save that path as `$BASE_DEV_MATRIX`, `$WARM_MATRIX` or the relevant exploration matrix; do not overwrite earlier arms.

Omit `--execute` to inspect the plan without launching. Keep `eval-plan.json` (checkout, serving and generation settings, prompt digest and provenance), `eval_summary.json`, per-arm logs and seed trajectories. The dashboard shows this paired summary as descriptive evidence only. Inspect valid matched cells, trap/twin deltas and `end_reasons` per arm/seed: final answer, token exhaustion, turn cap or invalid/error. Missing cells or unresolved infrastructure errors block selection. Run `dev_budget` only on a completed dev matrix: it reports the [preregistered decision](configs/budget-preregistration.yaml) without changing the contract. Incomplete trajectories cannot establish headroom. An approved cap change needs separate review before opening final; never apply this rule to final or fresh scores.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-gpt-oss --checkpoint "$OSS_TUNED_CKPT" --base "$FIT_BASE" --base-revision "$OSS_REV" --out "$HALO_SCRATCH/oss-export"
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-hf --checkpoint "$QWEN_TUNED_CKPT" --base "$FIT_BASE" --base-revision "$QWEN_REV" --out "$HALO_SCRATCH/qwen-export"
python -m scripts.tread.eval_matrix --family gpt-oss --base-model "$OSS_BASE" --trained-model "$OSS_CANDIDATE" --dataset "$DEV_ROWS" --manifest "$DEV_MANIFEST" --prompt "$METHODOLOGY" --split dev --output "$DEV_MATRIX" --tp 1 --keep-reasoning --execute
python -m scripts.tread.eval_matrix --family qwen --base-model "$QWEN_BASE" --trained-model "$QWEN_CANDIDATE" --dataset "$DEV_ROWS" --manifest "$DEV_MANIFEST" --prompt "$METHODOLOGY" --split dev --output "$DEV_MATRIX" --tp 1 --keep-reasoning --execute
HF_HUB_OFFLINE=1 python -m scripts.tread.dev_budget --matrix "$DEV_MATRIX" --tokenizer "$BASE_MODEL"
```

**Modal dev arms.** Use existing v2 cache and run volumes. To stage a pinned public Hub base on CPU, use `modal_app stage-weights --model <Hub ID>` with its own `modal-stage-weights` pricing record and `--max-usd`. It prints the committed `/hf-cache/hub/models--…/snapshots/<revision>` path. Pass that absolute path as `--model` to `modal_app eval` to serve staged files offline. Use one H100 for the Qwen baseline; the official GPT-OSS MXFP4 base uses Halo's patched vLLM image and Triton MoE serving recipe on H100 or B200. This is not the Blackwell FA4 training path.

For each eval arm, use the same billed `--workspace`, `modal-eval` pricing scope, and explicit `--max-usd`. Grading uses Modal Sandboxes through the evaluator's container identity, not in-container Bubblewrap. `--vllm-secret` holds only `VLLM_API_KEY`; never put local Modal credentials in a remote secret. Use `--hf-secret` only for approved private Hub access. No teacher or White Circle key belongs in these jobs. Run the raw base, the base plus `--prompt tread_quant/prompts/methodology.txt`, and the raw A/A repeat in distinct output directories, with no prompt on the repeat. Keep the same checkout, images, GPU layout and eval settings for all arms.

Download `launch.json` (including monetary admission), completed `arm.json` and **all three** `seed-N.jsonl` files into a separate directory per job, even when the warm-start summary uses just one seed. Give `pair-summary` the local admitted manifest and the exact model argument recorded for each arm, not the shared serving alias. For the baseline, pass the raw repeat as `trained`, then use the paired summary for `gates headroom`. This Modal route does not produce the local matrix's `eval-plan.json`; do not invent one or repair an incomplete download by inventing a receipt. These producer receipts are unsigned.

### Optional publication-clock cross-check

From the checkout root, use the Tread CPU Python environment (NumPy and pandas) and Git with `--no-lazy-fetch`. Point `$VIETQUANT_REPO` at a local repository containing [VietQuant `05a6b344942b9420b848ea2fb87d7182b3b95909`](https://github.com/0xharryriddle/VietQuant/tree/05a6b344942b9420b848ea2fb87d7182b3b95909) (Nguyen Thai Cong, Apache-2.0; see its `LICENSE` and `NOTICE`). The command reads the pinned Git objects, not the working copy or an installed VietQuant package. Nothing is fetched or installed.

```bash
python -m scripts.tread.vietquant_clock --vietquant-repo "$VIETQUANT_REPO"
```

The JSON shows both as-of values at each cutoff on a first-party toy tape. `null` means no filing was visible. A late correction to an older quarter deliberately differs: Tread uses the latest announcement; VietQuant prefers the latest fiscal quarter. Any other departure from the hand-derived values, or an unavailable pin, exits nonzero. This checks one assumption of the shared Qwen/GPT-OSS evaluator. It is not a model score, a selection or reward input, or evidence about market returns, and the judged scorer does not run it.

### General retention

**Retention — same single GPU per served arm, CPU grader and summary.** Run the following on each track, once per arm with that arm's loopback endpoint, set `$PANEL` to `dev` before the freeze and to `locked` only after it, and give each `$PANEL_TRACE` a distinct path. Use the evaluation serving contract (precision, template and parser) for each arm. For GPT-OSS set `$PANEL_EXTRA_BODY` to `{"seed":1729,"stop_token_ids":[200012]}` and for Qwen to `{"seed":1729}`. Use `bubblewrap` isolation. `$PANEL_ENV` is the JSON mapping with `panel_set` equal to `$PANEL` and `seed` 1729. Repeat the summary per track with its base and tuned traces. `general_summary.json` and `general_details.json` are separate from dashboard inputs. A `block` or `incomplete` verdict stops release.

```bash
HALO_EVAL_EXTRA_BODY="$PANEL_EXTRA_BODY" python scripts/environments/inference/eval_env.py --env_type tread_general --dataset "tread_quant/general/data/$PANEL.jsonl" --split "$PANEL" --id_field item_id --context_fields item_id --env_kwargs "$PANEL_ENV" --num_examples 0 --num_samples 1 --max_turns 10 --temperature 0 --top_p 1 --max_tokens 8192 --base_url "$PANEL_URL" --model "$PANEL_SERVED_MODEL" --api_key EMPTY --save_trajectories "$PANEL_TRACE"
python -m tread_quant.general.summary --set "$PANEL" --baseline "$PANEL_BASE_TRACE" --candidate "$PANEL_TUNED_TRACE" --out "$PANEL_SUMMARY"
```

**Modal dev retention (Qwen or GPT-OSS, `dev` only).** `modal_app eval --general` serves one arm on the eval route (same vLLM recipe, `modal-eval` pricing record, `--max-usd` admission) and scores the public general dev panel once, seed 1729, greedy, with Modal Sandbox grading (`grader_backend: halo:modal`). It takes no dataset, manifest, prompt or split, and the staged checkout never contains the sealed `locked` panel; `locked` has no Modal route. The server answers to the checkpoint name itself, so each trajectory's model is exactly the `--model` given (staged base snapshot path or the `/outputs/<run>/model` export). For Qwen the staged BF16 base snapshot is the same-precision baseline. For GPT-OSS the baseline must be the pinned BF16 base on a mounted volume, never the staged MXFP4 `openai/gpt-oss-20b` snapshot. Run it once per arm with the identical GPU and family, same checkout, distinct `--output-name`s, then download `launch.json`, `arm.json` and `general-seed-1729.jsonl` from each run and summarize the pair locally. The summary's baseline model is what `--retention-base-model` (or the raw dev arm's model) must name, and its candidate must be the gate's trained model.

```bash
python -m scripts.tread.modal_app eval --general --gpu H100 --family qwen --model "$PANEL_MODEL" --output-name "$PANEL_RUN" --workspace "$WORKSPACE" --vllm-secret "$VLLM_SECRET" --timeout 3600 --max-usd "$MAX_USD" --pricing "$EVAL_PRICING" --execute
python -m tread_quant.general.summary --set dev --baseline "$PANEL_BASE_DIR/general-seed-1729.jsonl" --candidate "$PANEL_TUNED_DIR/general-seed-1729.jsonl" --out "$PANEL_SUMMARY"
```

### Before opening final: optional BF16 repair

Default to the unblended export (alpha 1). Only an owner-approved *numerical* dev retention breach allows interpolation; never interpolate around a critical sandbox, protocol or format failure, or use locked results to choose alpha. Pin the same-precision BF16 base, not the MXFP4 checkpoint or an adapter. Give the gate the existing `general_summary.json` whose compared model names identify those exact local checkpoints. Prepare scratch space for three blend checkpoints and one temporary endpoint. `run.json` records the source, endpoint and blend file digests; the endpoint checks do not leave duplicate checkpoints behind.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.weight_space_merge materialize --base "$BASE_BF16" --candidate "$CANDIDATE_EXPORT" --source-stage "$SOURCE_STAGE" --retention "$CANDIDATE_VS_BASE_GENERAL" --approved-retention-caps --out "$BLENDS"
```

`$SOURCE_STAGE` is `warm-start` for an SFT export or `reinforcement` for any promoted reinforcement route.

Use the [reserved `merge-screen` and `merge-confirmation` panels](#1-train-worlds-reference-traces-and-licensed-replay) from `$BLEND_DEV_DATA` and `$BLEND_CONFIRM_DATA`. Bind each evaluation to its `dev.jsonl` and `dev.manifest.jsonl`; the manifests are `$BLEND_DEV_MANIFEST` and `$BLEND_CONFIRM_MANIFEST`. Lock both manifests with the dev matrix seeds (0, 1, 2) before scoring any blend.

```bash
python -m tread_quant.gates lock-panel --manifest "$BLEND_DEV_MANIFEST" --seed 0 --seed 1 --seed 2 --out "$BLEND_DEV_LOCK"
python -m tread_quant.gates lock-panel --manifest "$BLEND_CONFIRM_MANIFEST" --seed 0 --seed 1 --seed 2 --out "$BLEND_CONFIRM_LOCK"
```

Score the exact recorded blend paths in order 0.85, 0.7, 0.5 on a prelocked 24-pair dev panel against the matched base arms, and run the general dev panel. Run the following screen for each attempted alpha. If a screen holds, do not try to qualify a smaller alpha against that unresolved result. Confirm the largest passing alpha once on a disjoint prelocked 48-pair dev panel, including the frozen unblended `sft` arm, with the same generic checks. Every blend must beat the stronger matched base. A warm-start blend is not required to beat its own unblended source; a reinforcement blend must: repeat promotion for the exact repaired checkpoint and pass `--promotion "$BLEND_PROMOTION"` on confirmation (and keep the original promotion receipt), which also requires the confirmation to beat the frozen SFT. Give `--screens` only the attempted receipts in descending order through the first pass. On confirmation failure, withhold the blend; do not choose another alpha from confirmation or final data.

```bash
python -m tread_quant.gates merge-screen --track "$TRACK" --eval "$BLEND_DEV_SUMMARY" --manifest "$BLEND_DEV_MANIFEST" --panel-lock "$BLEND_DEV_LOCK" --retention "$BLEND_GENERAL" --approved-retention-caps --review "$BLEND_REVIEW" --out "$BLEND_SCREEN"
python -m tread_quant.gates merge-screen --track "$TRACK" --eval "$BLEND_CONFIRM_SUMMARY" --manifest "$BLEND_CONFIRM_MANIFEST" --panel-lock "$BLEND_CONFIRM_LOCK" --screen-manifest "$BLEND_DEV_MANIFEST" --retention "$BLEND_CONFIRM_GENERAL" --approved-retention-caps --review "$BLEND_REVIEW" --out "$BLEND_CONFIRM_DECISION"
python -m scripts.tread.weight_space_merge select --run "$BLENDS/run.json" --screens "${BLEND_SCREENS[@]}" --confirmation "$BLEND_CONFIRM_DECISION"
```

**Open final.** Keep scored `final` and `fresh` sealed until the recipe, exact selected export, scorer, serving contract, dev retention and any blend are frozen for every track that will use them. Record `$OSS_SELECTED_EXPORT` or `$QWEN_SELECTED_EXPORT` for each qualified track; use those unchanged for final, one-model scoring and release. Do not use either split to select a checkpoint, alpha or token budget.

Generate final once into an empty `$FINAL_DATA` using the [locked composition](configs/final-split.yaml). Retain `final.summary.json` and `final.admission.jsonl` with the attempts, drops and both variants. A missed target at the cap stops generation; never shift the start or raise the cap. After freeze, the auditor chooses a new private `$FRESH_SALT`; the separate empty `$FRESH_DATA` split uses the locked composition (30 pairs in each of the three eval-out families, 9 in each of the seven eval-in families = 306 items); a one-pair run is a pipeline smoke only and is never scored. Never publish the salt. Run the overlap check for each selected training corpus with its actual `$RESEARCH_ROWS`, `$TRACK_REPLAY_JSONL` and `EXTRA_TRAIN_ROWS` (a Bash array of every additional train manifest and offline/refresh row file used). Stop on overlap; a pre-fit check could not cover these sealed bundles.

The fresh generation, admission and overlap checks below do not score a model. Only the [one-model scorer](../scripts/tread/score_model.py) takes `--split fresh`; the matrix and preregistered primary analysis do not. Keep the auditor's bundle separate. Never rename final data or report an admission receipt as a fresh score.

```bash
python -m tread_quant.generate --split final --plan tread_quant/configs/final-split.yaml --out "$FINAL_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split fresh --plan tread_quant/configs/final-split.yaml --salt "${FRESH_SALT:?}" --out "$FRESH_DATA" --admit --jobs 8 --backend bwrap
# The binding bundle must hold 306 admitted items and 153 pairs; any other count is a smoke run and is not scored.
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl "$RESEARCH_ROWS" "$TRACK_REPLAY_JSONL" ${EXTRA_TRAIN_ROWS[@]+"${EXTRA_TRAIN_ROWS[@]}"} --eval "${ADMITTED_DEV_PANELS[@]}" "$FINAL_DATA" "$FRESH_DATA" general:dev general:locked --report "$HALO_SCRATCH/$TRACK-decontam-final.json"
python -m scripts.tread.eval_matrix --family gpt-oss --base-model "$OSS_BASE" --trained-model "$OSS_SELECTED_EXPORT" --dataset "$FINAL_DATA/final.jsonl" --manifest "$FINAL_DATA/final.manifest.jsonl" --prompt "$METHODOLOGY" --split final --output "$HALO_SCRATCH/oss-final-matrix" --tp 1 --execute
python -m scripts.tread.eval_matrix --family qwen --base-model "$QWEN_BASE" --trained-model "$QWEN_SELECTED_EXPORT" --dataset "$FINAL_DATA/final.jsonl" --manifest "$FINAL_DATA/final.manifest.jsonl" --prompt "$METHODOLOGY" --split final --output "$HALO_SCRATCH/qwen-final-matrix" --tp 1 --execute
```

**Held-out primary analysis — CPU.** Run on the frozen final trajectories and manifest, not the pooled summary or dev data. `primary_analysis.json` records the protected trap comparisons, paired intervals, pooled score and clean-twin change. The [preregistration](configs/primary-preregistration.yaml) fixes the bootstrap and sparse-data rules. `incomplete` blocks a superiority claim; clean-twin accuracy alone is not a measure of over-correction.

```bash
python -m tread_quant.primary --matrix "$HALO_SCRATCH/oss-final-matrix" --manifest "$FINAL_DATA/final.manifest.jsonl"
python -m tread_quant.primary --matrix "$HALO_SCRATCH/qwen-final-matrix" --manifest "$FINAL_DATA/final.manifest.jsonl"
```

**One replay exhibit, after selection.** Use one frozen arm/seed trajectory and its manifest. Choose a trap with a witnessed change in a decision, its passing matched twin, and a different unsuccessful `not-witnessed` or `inconclusive` case. If the recorded episodes do not contain all three, report that instead of manufacturing a witness or relabeling a ledger error. Extraction runs the confined oracle and checks the original verdicts. The exhibit embeds the three scripts and final claims, any committed fit state, reconstructible input identities, changed input and unchanged known-prefix digests, first changed decision/asset and values, oracle digest and replay command. The replay needs the same checkout and bubblewrap, not the source manifests or trajectories. Review the executable content and its publication rights before sharing it. A not-witnessed result is not proof of no leakage.

```bash
python -m tread_quant.exhibit extract --trajectory "$EXHIBIT_TRAJECTORY" --manifest "$FINAL_DATA/final.manifest.jsonl" --witness "$WITNESS_ITEM" --miss "$MISS_ITEM" --out "$EXHIBIT_JSON"
python -m tread_quant.exhibit replay --exhibit "$EXHIBIT_JSON" --out "$EXHIBIT_REPLAY_RECEIPT"
```

**Optional secondary report panel — after selection, not part of the judged command.** Run separately per track on the locked candidate's matched raw-base and trained trajectories. Set `$FINAL_MATRIX` to that track's final matrix directory, `$STUDENT_FAMILY` to `gpt-oss` or `qwen`, and `$PANEL_OUT` to a new scratch directory. Without explicit spend approval, skip the panel. For an authorized Nebius run, supply its credential through the approved secret mechanism, `$PANEL_USD` as the total cap, and each judge's approved input/output USD per million tokens. Publish the per-judge outcomes, agreement, missing comparisons and usage separately from executable scores; never feed them back into training or selection.

```bash
python -m tread_quant.report_panel --base "$FINAL_MATRIX/raw-base/seed-"{0,1,2}.jsonl --base_seed 0 1 2 --tuned "$FINAL_MATRIX/trained/seed-"{0,1,2}.jsonl --tuned_seed 0 1 2 --student_family "$STUDENT_FAMILY" --max_usd "$PANEL_USD" --price deepseek-ai/DeepSeek-V4.1-Flash-1017 "$DEEPSEEK_IN" "$DEEPSEEK_OUT" --price nvidia/nemotron-3-super-120b-a12b "$NEMOTRON_IN" "$NEMOTRON_OUT" --price google/gemma-3-27b-it "$GEMMA_IN" "$GEMMA_OUT" --out_dir "$PANEL_OUT"
```

**Offline one-model scoring — one node, 1 H200 or B200, no downloads, installs, telemetry or token.** Stage the public assets and pinned images before disconnecting. Run the two command forms for the official base and selected export per track using `$SEED` 0, 1, 2 and a distinct output per model and seed. `--offline` refuses Hub IDs and image pulls. `--engine auto` (default) uses Docker Compose when a Docker daemon is reachable and falls back to preinstalled Halo vLLM when running inside the public Halo container without a Docker daemon; `--engine docker` requires the installed Halo Compose engine and evaluator images (auto-detecting Hopper `public.ecr.aws/whitecircle/halo:hopper-1.3.0` vs Blackwell `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` from host GPU compute capability, overridable via `TREAD_EVALUATOR_IMAGE` or `--evaluator-image`). Alternatively `--engine vllm` needs a preinstalled compatible Halo vLLM engine and the local evaluator libraries, not a package install during scoring. The scoring process itself has no training reporting; trainer commands use `--report_to=none`. Output is one score JSON on stdout and `seed-N.score.json`, `seed-N.summary.json`, `seed-N.jsonl`, `eval.log`, `vllm.log` and the one-arm `eval-plan.json` receipt on disk. Measure clean offline runtime for both arms on the target node; do not assume the ~30-minute budget is met. Abort on failed sandbox/server preflight, incomplete/invalid evaluations or budget breach. The `score_model.sh` path is Tread code (not in unmodified Halo); do not claim a stock-checkout run of this path.

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "$OSS_BASE" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/oss-base-$SEED" --offline --engine auto
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "$OSS_SELECTED_EXPORT" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/oss-tuned-$SEED" --offline --engine auto
bash scripts/tread/score_model.sh --track ft-hf --model "$QWEN_BASE" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/qwen-base-$SEED" --offline --engine auto
bash scripts/tread/score_model.sh --track ft-hf --model "$QWEN_SELECTED_EXPORT" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/qwen-tuned-$SEED" --offline --engine auto
```

**Auditor-fresh score, after freeze and separate authorization.** Use only the auditor-supplied `fresh.jsonl` and `fresh.manifest.jsonl`. Set `$SCORED_MODEL` to the local frozen checkpoint for `$TRACK` and `$FRESH_OUT` to a new private directory for that checkpoint and seed. The command writes a separate one-line score, `fresh-seed-N.score.json`, `fresh-seed-N.summary.json`, `fresh-seed-N.jsonl` and an `eval-plan.json` receipt labelled `fresh`. Report these separately from the final headline; never use them for development or checkpoint selection.

```bash
bash scripts/tread/score_model.sh --track "$TRACK" --model "$SCORED_MODEL" --split fresh --eval-data "$FRESH_DATA/fresh.jsonl" --seed "$SEED" --out "$FRESH_OUT" --offline --engine auto
```

**Clean-checkout retrain rehearsal — disconnected, one frozen training stage at a time.** Stage and verify the original input hashes, exact trainer image and GPU topology first. `$RETRAIN_SOURCE` is the actual SFT YAML, `refresh-config` output, offline GRPO YAML, or the original Modal training `launch.json`. `$RECIPE_SHA256` is the hash of the input **YAML** frozen at fit time, not the hash of `launch.json`. Restore the original paths (including `/outputs` mounts), and set `HF_HUB_CACHE` to the staged Hub cache. The YAML-only path uses the runbook's single trainer GPU. For a local offline-GRPO fit that used the stock recipe plus a CLI base override, append `--warm-start "$SFT_EXPORT"` to both commands, using the exact export the fit consumed. For a later offline round use its actual starting export. A generated refresh YAML already names its warm start. `tread_export.json` verifies the track and upstream revision; it is **not** a training recipe or a hash of the exported weights.

```bash
python -m scripts.tread.retrain --track "$TRACK" --recipe "$RETRAIN_SOURCE" --recipe-sha256 "$RECIPE_SHA256" --out "$RETRAIN_OUT"
python -m scripts.tread.retrain --track "$TRACK" --recipe "$RETRAIN_SOURCE" --recipe-sha256 "$RECIPE_SHA256" --out "$RETRAIN_OUT" --execute
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track "$TRACK" --checkpoint "$RETRAIN_CHECKPOINT" --base "$RETRAIN_BASE" --base-revision "$BASE_REVISION" --out "$RETRAIN_EXPORT"
```

Preview writes nothing. Execution writes the effective `recipe.yaml` and runs the displayed interpreter command under a new `$RETRAIN_OUT`; use only with GPU approval. `$RETRAIN_CHECKPOINT` is the recorded step under `$RETRAIN_OUT/training`, not whichever save looks best. `$RETRAIN_BASE` is the official model ID for initial SFT or the exact local starting export for the next stage; `$BASE_REVISION` is the original track pin. `$RETRAIN_EXPORT` is a new scratch path. Reproduce any selected repair with its frozen stage-5 blend and alpha, not a new screen. If a subsequent stage wins, package its frozen recipe and update the manifest and one-page description together. An online stage resamples the evolving policy against a live sandbox, so it replays only through the online path below, never through saved rollouts or an offline recipe. Withhold the separate base-commit `run.command` until the organizer resolves T66 and the permitted clean-node runs are observed.

**Online-GRPO stage (v2) — one trainer GPU plus one vLLM rollout GPU (Hopper H200 or Blackwell B200).** The v2 candidate is the H1b online stage, locked at `checkpoint-12` (D-141); its published replay recipe is `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml`, the run's pinned `runtime.yaml` with only the data paths and the launcher's network wiring changed (`packaging_facts.py` checks the equality). The companion 8-step White Circle `view: full` behavioral RL ablation recipe is `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b-wc.yaml` (requires `WHITECIRCLE_API_KEY`, `WHITECIRCLE_ENVIRONMENT_ID`, and `WHITECIRCLE_POLICY_IDS`). `retrain` recognises an online recipe by `environment_type`, checks it against the recorded `grpo-online-gpt-oss-20b-v2-*.yaml` recipes (oracle-only reward, LoRA with folded weight sync, sink-carrying attention with `reset_sinks: false`, a staged standalone checkpoint at its recorded absolute path, local prompt rows and manifest) and pins it to this node: local rollout servers and a trajectory directory under `$RETRAIN_OUT`. The trainer image has no vLLM, so the preview prints each server's command, image and GPU (start those first, from the checkout, in the rollout image) next to the trainer command. `--execute` refuses until every server answers `/health` and, for the recorded Modal sandbox, `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` are exported (the only credential passed through); `--sandbox-backend bubblewrap` replays without them. Stage the pinned `openai/gpt-oss-20b` snapshot (`--revision 6cee5e81ee83917806bbde320786a8fb61efebee`) as `$OSS_SNAPSHOT`, convert and verify the T65 BF16 base at `/outputs/oss-base-bf16` via `scripts.tread.convert_gpt_oss_bf16`, and fetch the rows under `data/tread_quant/hub/rl/h1b/`. Keep `checkpoint-12` and fold it onto the same base with `scripts/after_training/merge_peft_adapters.py --streaming`, as the run did. Online RL samples at temperature 1.0 against a live sandbox: a replay reproduces the recipe, not identical weights.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --source "$OSS_SNAPSHOT" --out /outputs/oss-base-bf16
HF_HUB_OFFLINE=1 python -m scripts.tread.convert_gpt_oss_bf16 --verify /outputs/oss-base-bf16
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "rl/h1b/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "$RETRAIN_OUT"
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml --out "$RETRAIN_OUT" --execute
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$RETRAIN_OUT/training/checkpoint-12" --output_dir "$RETRAIN_EXPORT" --streaming
```

**Upload and dashboard — CPU.** After approval, prepare the model/dataset cards and verify no secrets or grader-only private artifacts are included. `$OSS_REPO`, `$QWEN_REPO` and `$EVAL_REPO` are pre-created Hub repositories with owner-approved visibility. `$FINAL_PUBLIC` holds only the public `final.jsonl`, its matching `final.manifest.jsonl` and dataset card; keep fresh salts, private reference outputs and solutions out. Upload the training data separately to `$OSS_TRAIN_REPO` and `$QWEN_TRAIN_REPO`; `$OSS_TRAIN_PUBLIC` and `$QWEN_TRAIN_PUBLIC` are the reviewed per-track dataset folders and cards, not unrestricted scratch copies. Record the resulting immutable revisions and confirm the files are readable without authentication before relying on them. Push or publish only with owner approval and before the internal Dec 10, 23:59 CET freeze; do not retry after it. The participant submission guide lists Dec 13, 23:59 PT (Dec 14, 07:59 UTC), later than the older competition page and checkout. Pass actual run roots to the dashboard; omit non-existent/non-selected run directories. The dashboard is localhost-only by default and neither uploads nor reads trajectory JSONL as completion parquet.

```bash
hf upload "$OSS_REPO" "$OSS_SELECTED_EXPORT" . --repo-type model
hf upload "$QWEN_REPO" "$QWEN_SELECTED_EXPORT" . --repo-type model
hf upload "$EVAL_REPO" "$FINAL_PUBLIC" . --repo-type dataset
hf upload "$OSS_TRAIN_REPO" "$OSS_TRAIN_PUBLIC" . --repo-type dataset
hf upload "$QWEN_TRAIN_REPO" "$QWEN_TRAIN_PUBLIC" . --repo-type dataset
```

For a local snapshot, pass each track's final matrix directory, with its own `primary_analysis.json`. Select a directory to see its trained checkpoint versus both matched bases. The report must match the checkout's preregistration, scheduled item counts and any co-located matrix receipts. Incomplete observations never establish superiority. The curve baseline never changes this comparison. Omit `--export` to serve on loopback; add training run directories there to inspect their curves and saved completions without including those samples in the matrix-only snapshot.

```bash
python -m tread_quant.dashboard --runs "$HALO_SCRATCH/oss-final-matrix" "$HALO_SCRATCH/qwen-final-matrix" --export "$HALO_SCRATCH/dashboard.html"
```

### Offline manifest check

Run from the checkout that will be submitted, after the named local branch contains this HEAD. The check does not prove that a public branch has been pushed. `incomplete` means required values have not been recorded; fix evidence before the final handoff, not by inventing measurements. Run the general retention summary above on the exact locked candidate; a block or incomplete result withholds release, never triggers another alpha search.

```bash
git show halo/competition:competition/submission.yaml > "$HALO_SCRATCH/submission.template.yaml"
python -m scripts.tread.manifest_lint --template "$HALO_SCRATCH/submission.template.yaml"
```