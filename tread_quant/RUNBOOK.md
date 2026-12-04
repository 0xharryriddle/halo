# Tread-Quant training runbook

Run in a Halo checkout, with `PYTHONPATH` including the checkout root, in the appropriate pinned Halo image. Keep run outputs under `$HALO_SCRATCH`, an existing absolute path on a verified large volume. Before reserving GPUs, verify free disk/RAM, GPU/NVLink health and sandbox confinement. All GPU counts below are launch configurations, not measured capacity or runtime. Get approval before any billed API, cloud GPU, sandbox or storage operation, and separately before any push or upload. Do not put tokens in commands, configs or artifacts.

Use `OSS_REV=6cee5e81ee83917806bbde320786a8fb61efebee` (`openai/gpt-oss-20b`) and `QWEN_REV=cdbee75f17c01a7cc42f958dc650907174af0554` (`Qwen/Qwen3-4B-Instruct-2507`). Both tokenizer snapshots were checked locally; the pins do not attest that all weights have been staged. `$OSS_BASE` and `$QWEN_BASE` are absolute paths to those staged public snapshots (tokenizer, model config, generation config and weights); also stage the official base snapshots in the HF cache for export. Use the same pins for every arm of a track. `$HALO_SCRATCH/oss-sft-merged` and `$HALO_SCRATCH/qwen-sft-merged` below are stable absolute paths; use the **same** path inside each trainer, each rollout server, and export. Recreate data paths as mounts or local directory links if staging outside the checkout; do not commit them. Never use `dev`, `final`, `fresh`, or general-panel `locked` items as training data.

## 0. Oracle calibration receipt

**Both tracks — CPU, bubblewrap, before any training data is generated.** Create `$HALO_SCRATCH/calibration` first. Calibration items use their own salt, so no scored final or fresh world is ever exposed; `calibration check` blocks any record that is one. The plan in `tread_quant/configs/calibration-plan.json` is frozen with the oracle digest; regenerate it with `python -m tread_quant.calibration plan` only before the receipt, never after reading any outcome. A `block` verdict stops the pipeline until the oracle owner signs the fix.

```bash
python -m tread_quant.selfcheck --split dev --indices 0-4 --salt oracle-calibration --backend bwrap --jobs 2 --json "$HALO_SCRATCH/calibration/admission-dev.jsonl"
python -m tread_quant.selfcheck --split final --family corporate-actions --family timestamp-alignment --family purged-cross-validation --indices 0-4 --salt oracle-calibration --backend bwrap --jobs 2 --json "$HALO_SCRATCH/calibration/admission-protected.jsonl"
python -m tread_quant.calibration check --admissions "$HALO_SCRATCH/calibration/admission-dev.jsonl" "$HALO_SCRATCH/calibration/admission-protected.jsonl" --out "$HALO_SCRATCH/calibration/receipt.json"
python -m tread_quant.coverage --out "$HALO_SCRATCH/calibration/coverage.json"
```

## 1. Train worlds, reference traces and licensed replay

**Both tracks — CPU, no GPU.** Generate public prompts and their matching grader manifest. Use an empty output directory (or new split); admission must retain both variants. Prepare `dev` separately for development evaluation. Generate `final` only at stage 5 after training and recipe selection are locked.

```bash
python -m tread_quant.generate --split train --pairs 40 --out data/tread_quant --admit --jobs 8
python -m tread_quant.generate --split dev --pairs "$DEV_PAIRS" --out "$DEV_DATA" --admit --jobs 8
```

**Both tracks — CPU, no teacher required.** Build one first-party reference per admitted train item. The builder checks native renders and frozen token caps with the pinned tokenizers, and records real Halo tool replies, the repository license and the solution digest. On a holdout item, `run_solution(stage="fit")` runs only the saved script on fresh calibration inputs. `run_solution(stage="predict")` commits the checked `out/fit.json` and matching script, closes the fit workspace, then runs them on the released prices. The reference reads `state/fit.json` for its final claim. Regenerate holdout manifests made before the release protocol: their public digest did not bind the prediction files.

```bash
python -m tread_quant.references --manifest data/tread_quant/train.manifest.jsonl --oss-tokenizer "$OSS_BASE" --qwen-tokenizer "$QWEN_BASE" --out "$HALO_SCRATCH/references.episodes.jsonl"
python -m tread_quant.traces build --trajectories "$HALO_SCRATCH/references.episodes.jsonl" --manifest data/tread_quant/train.manifest.jsonl --grader bwrap --source first-party-reference --per-item 1 --out "$HALO_SCRATCH/research.jsonl" --report "$HALO_SCRATCH/research.report.json"
```

Require `rows_kept` to equal the manifest item count with no drops. On a workstation without Halo's root-run Bubblewrap sandbox, `--trusted-local-tools` uses unconfined subprocess tools for repository references only; oracle regrading still uses the confined `bwrap` backend.

**Optional for both tracks — metered Nebius teacher.** Run only after the stage-2 teacher screen's `$TEACHER_DECISION` passes; otherwise skip this block. Skip it too without spend approval; `research.jsonl` already contains the required references. For an approved run, supply `NEBIUS_API_KEY` through the approved secret mechanism and set `$TEACHER_ITEMS`, `$TEACHER_USD`, `$INPUT_PRICE` and `$OUTPUT_PRICE` from the approved quota and endpoint prices. A missing-reasoning, usage, spend or sandbox failure stops teacher collection, not the reference-only path. Rebuild `research.jsonl` with references first, adding at most one distinct passing teacher trace per item. Bundles apply the student token caps without deleting the stored teacher traces. The separate no-meter replay command uses matching `$REPLAY_MANIFEST` and `$REPLAY_RESPONSES` fixtures.

`$PRODUCER_RIGHTS` is the reviewed JSON object keyed by the exact logged producer. For each external teacher or student policy, record `license`, exact `revision` and `evidence` for publication rights and identity (including the approved endpoint for a hosted teacher). Do not infer a licence from a model name. For references alone, use `{}`; their captures already identify their licence and program hash. Set `RESEARCH_EPISODES` to the reference capture and, only if used, the accepted teacher capture.

```bash
python scripts/tread/generate_teacher_traces.py --split train --manifest data/tread_quant/train.manifest.jsonl --tokenizer "$OSS_BASE" --model openai/gpt-oss-120b --max_items "$TEACHER_ITEMS" --attempts_per_item 2 --concurrency 4 --max_usd "$TEACHER_USD" --price_in_per_m "$INPUT_PRICE" --price_out_per_m "$OUTPUT_PRICE" --out_dir "$HALO_SCRATCH/teacher"
python scripts/tread/generate_teacher_traces.py --dry_run --replay "$REPLAY_RESPONSES" --manifest "$REPLAY_MANIFEST" --tokenizer "$OSS_BASE" --out_dir "$HALO_SCRATCH/teacher-replay"
python -m tread_quant.traces build --trajectories "$HALO_SCRATCH/references.episodes.jsonl" "$HALO_SCRATCH/teacher/teacher_traces.jsonl" --manifest data/tread_quant/train.manifest.jsonl --rights "$PRODUCER_RIGHTS" --grader bwrap --per-item 2 --out "$HALO_SCRATCH/research.jsonl" --report "$HALO_SCRATCH/research.report.json"
```

**`ft-gpt-oss` — 1 B200 for replay generation, CPU for bundle.** Before `replay`, serve the pinned base on loopback in Halo's vLLM image (TP1, Harmony plus native tool parser). Use a free port 8000; the command binds the service to loopback. Replay runs against cached, license-pinned sources and injects only recorded tool results for matching calls; it does not run those calls. **`ft-hf` — CPU only.** Use the same `research.jsonl` (references plus any accepted teacher rows) with `--drop-reasoning` and the pinned stock Qwen tokenizer. Both tracks check prompt-prefix parity and assistant-only spans before bundling. `--min-replay-share 0.25` enforces the floor on both train episodes and supervised target tokens. Keep a nonempty SFT train split and an internal SFT test split.

```bash
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$OSS_BASE" VLLM_CUDA_DEVICES=0 VLLM_PORT=8000 VLLM_TP=1 VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 12288' VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss docker compose -p tq-replay -f docker-compose.vllm.yml up -d vllm-server
python -m tread_quant.replay --track ft-gpt-oss --mode generate --tokenizer "$OSS_BASE" --rows-per-source "$OSS_REPLAY_ROWS" --out "$HALO_SCRATCH/oss-replay.jsonl"
docker compose -p tq-replay -f docker-compose.vllm.yml down
python -m tread_quant.replay --track ft-hf --mode dataset --tokenizer "$QWEN_BASE" --rows-per-source "$QWEN_REPLAY_ROWS" --out "$HALO_SCRATCH/qwen-replay.jsonl"
python -m tread_quant.traces render-check --rows "$HALO_SCRATCH/research.jsonl" --model "$OSS_BASE" --padded --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --marker '<|start|>assistant'
python -m tread_quant.traces render-check --rows "$HALO_SCRATCH/research.jsonl" --model "$QWEN_BASE" --marker $'<|im_start|>assistant\n'
python -m tread_quant.traces bundle --rows "$HALO_SCRATCH/research.jsonl" "$HALO_SCRATCH/oss-replay.jsonl" --tokenizer "$OSS_BASE" --min-replay-share 0.25 --out data/tread_quant/sft-gpt-oss
python -m tread_quant.traces bundle --rows "$HALO_SCRATCH/research.jsonl" "$HALO_SCRATCH/qwen-replay.jsonl" --tokenizer "$QWEN_BASE" --drop-reasoning --min-replay-share 0.25 --out data/tread_quant/sft-qwen3
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl "$HALO_SCRATCH/research.jsonl" "$HALO_SCRATCH/oss-replay.jsonl" "$HALO_SCRATCH/qwen-replay.jsonl" --eval "$DEV_DATA" general:dev general:locked --report "$HALO_SCRATCH/decontam-sft.json"
python -m tread_quant.row_audit --rows data/tread_quant/sft-gpt-oss --manifest data/tread_quant/train.manifest.jsonl --trajectories "${RESEARCH_EPISODES[@]}" --rights "$PRODUCER_RIGHTS" --track ft-gpt-oss --tokenizer "$OSS_BASE" --seed 1729 --out "$HALO_SCRATCH/oss-sft.audit.json"
python -m tread_quant.row_audit --rows data/tread_quant/sft-qwen3 --manifest data/tread_quant/train.manifest.jsonl --trajectories "${RESEARCH_EPISODES[@]}" --rights "$PRODUCER_RIGHTS" --track ft-hf --tokenizer "$QWEN_BASE" --seed 1729 --out "$HALO_SCRATCH/qwen-sft.audit.json"
```

Artifacts: `references.episodes.jsonl`, `research.jsonl` and `research.report.json`, plus `teacher_episodes.jsonl`, `teacher_traces.jsonl` and `teacher_funnel.json` if the teacher ran. Retain replay JSONL with source attribution and the two Halo `DatasetDict` directories. Bundles report how many rows each frozen generation cap excluded before checking the replay minimum. A replay-quota shortfall or render error stops SFT. Shut down the replay server on success or failure; hosted replay compute and persistent storage need approval.

Before fitting, read the selected rows in their recorded order (1-based within the train split), including rights, tool actions/replies, reasoning, refusal/positive strata, native masks and regrades. Below 100 rows the receipt explicitly labels the shorter census. `pass` covers automated checks, not human approval. Preserve the inputs and receipts; at release rerun these commands on the final pins with `--expect-receipt` pointing at the corresponding early receipt and a new `--out`.

## 2. SFT → rollout/eval checkpoints

**`ft-gpt-oss` — 1 B200, FA4 with live sinks, no packing.** Halo folds the native expert and attention LoRAs on save. Select a completed `checkpoint-N` root with both weights and `resume_adapter/`; the export validates the companion adapter and packages the already-folded weights. Do not merge the experimental expert adapter into the original MXFP4 weights or a different BF16 mirror.

**`ft-hf` — 1 B200, packed dense LoRA.** Halo saves PEFT only; the export delegates merging to Halo's CPU streaming merge. For both tracks the exporter checks the pinned base/revision, tokenizer and serving template, and publishes only a standalone BF16-layout directory plus `tread_export.json`. `--check-only` runs input validation only; omit it to export. `$OSS_SFT_CKPT` and `$QWEN_SFT_CKPT` name completed step directories, not run roots. Local training/merge has no metered API; hosted work requires approval. Modal also runs SFT and offline GRPO (not online GRPO); for the SFT alternative, stage the data and a copy of the matching config on `/outputs` with `model_revision` set to the matching pin and FA4 selected for GPT-OSS. `$COMMIT` is the full clean checkout SHA. Preview by omitting `--execute`.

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

```bash
python scripts/training/sft.py tread_quant/configs/sft-gpt-oss-20b-lora.yaml --model_revision="$OSS_REV" --attn_implementation=flash_attention_4 --output_dir="$HALO_SCRATCH/oss-sft" --report_to=none --push_to_hub=false
python scripts/training/sft.py tread_quant/configs/sft-qwen3-4b-lora.yaml --model_revision="$QWEN_REV" --output_dir="$HALO_SCRATCH/qwen-sft" --report_to=none --push_to_hub=false
python -m scripts.tread.modal_app sft --gpu B200 --gpus 1 --commit "$COMMIT" --config /outputs/oss-sft-pinned.yaml --output-name oss-sft --execute
python -m scripts.tread.modal_app sft --gpu B200 --gpus 1 --commit "$COMMIT" --config /outputs/qwen-sft-pinned.yaml --output-name qwen-sft --execute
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

### Baseline, teacher and warm-start decisions

Per track, set `$TRACK` to `ft-gpt-oss` or `ft-hf`; `$BASE_MODEL` to its pinned base (`$OSS_BASE` or `$QWEN_BASE`); `$BASE_BF16` (hero only) to `$HALO_SCRATCH/oss-base-bf16`; `$SFT_EXPORT` to its stage-2 export (`$HALO_SCRATCH/oss-sft-merged` or `$HALO_SCRATCH/qwen-sft-merged`); and `$CANDIDATE_EXPORT` to the stage-5 export of the candidate under decision (`$HALO_SCRATCH/oss-export` or `$HALO_SCRATCH/qwen-export`, or `$SFT_EXPORT` if SFT itself is the candidate). `$DEV_DATA` is the stage-1 dev bundle directory and `$DEV_PAIRS` its pair count. Every other `*_MANIFEST` panel (`$WARM_MANIFEST`, `$PROMOTION_MANIFEST`, `$CONFIRM_MANIFEST`, `$BLEND_DEV_MANIFEST`, `$BLEND_CONFIRM_MANIFEST`) is a fresh admitted dev manifest from `tread_quant.generate --split dev` with a new world index range, disjoint from every earlier panel; each `*_SEED` is one of 0, 1, 2 chosen before scoring. A `*_MATRIX` or arm directory (`$PROMOTE_RAW`, `$PROMOTE_SFT`, `$PROMOTE_CANDIDATE`, `$CONFIRM_SFT`, `$CONFIRM_CANDIDATE`) is the `--output` (or its arm subdirectory) of the stage-5 `eval_matrix` command run on that panel, and a `*_GENERAL` file (`$WARM_GENERAL`, `$CANDIDATE_VS_BASE_GENERAL`, `$CANDIDATE_VS_SFT_GENERAL`, `$BLEND_GENERAL`, `$BLEND_CONFIRM_GENERAL`) is the `$PANEL_SUMMARY` from the stage-5 retention commands with `$PANEL=dev` for the two named checkpoints. `$ONLINE_RUN` is the online trainer's `--output_dir` and `$EARLY_CHECKPOINT` its first `checkpoint-N` covering optimizer steps 1 and 2. `*_REVIEW` files are the operator evidence described under warm start. Every remaining name a command writes (`--out`, `--output`, `--report`, `--save_trajectories`) is a fresh path you choose.

Use the admitted dev manifest for this track only. Before SFT, the stage-5 matrix can use the same pinned `$BASE_MODEL` as `--base-model` and `--trained-model`: the third arm is a raw A/A control, not a fitted checkpoint. Set `$BASE_DEV_MATRIX` to that output. Save one receipt per track; status `hold` (exit 1) or `block` (exit 2) is not permission to advance. The [frozen gate policy](configs/gates-preregistration.yaml) defines the boundaries. The baseline verdict concerns raw dev traps only, separate from the stage-3 train-only pilot.

```bash
python -m tread_quant.gates headroom --track "$TRACK" --eval "$BASE_DEV_MATRIX/eval_summary.json" --manifest "$DEV_DATA/dev.manifest.jsonl" --out "$HEADROOM_DECISION"
```

**Teacher screen, before stage-1 train-only collection. Spend-gated:** after the Implementation Complete and live baseline gates, require the owner's explicit authorization, a dedicated provider-enforced hard spend cap and the approved teacher endpoint revision. `eval_env.py` does not cap dollars; do not run these commands without the external cap. Use the recorded raw-base `--env_kwargs` (`$RAW_ENV_KWARGS`) and `eval-contract.yaml` for the same track and manifest. Set `$SEED_EXTRA` to `,"stop_token_ids":[200012]` for gpt-oss and to empty for Qwen, matching the raw eval. In a fresh shell: `unset VLLM_API_KEY`, load `NEBIUS_API_KEY` from the approved secret without printing it, create `$TEACHER_DEV`, and stop at the first failing seed. Do not turn on shell tracing, publish dev traces or rerun against loosened budgets if the endpoint rejects the matched request.

```bash
OPENAI_API_KEY="$NEBIUS_API_KEY" HALO_EVAL_EXTRA_BODY="{\"seed\":0$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$DEV_DATA/dev.jsonl" --split dev --id_field item_id --context_fields item_id --env_kwargs "$RAW_ENV_KWARGS" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 1 --model openai/gpt-oss-120b --base_url https://api.tokenfactory.nebius.com/v1/ --keep_reasoning --save_trajectories "$TEACHER_DEV/seed-0.jsonl"
OPENAI_API_KEY="$NEBIUS_API_KEY" HALO_EVAL_EXTRA_BODY="{\"seed\":1$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$DEV_DATA/dev.jsonl" --split dev --id_field item_id --context_fields item_id --env_kwargs "$RAW_ENV_KWARGS" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 1 --model openai/gpt-oss-120b --base_url https://api.tokenfactory.nebius.com/v1/ --keep_reasoning --save_trajectories "$TEACHER_DEV/seed-1.jsonl"
OPENAI_API_KEY="$NEBIUS_API_KEY" HALO_EVAL_EXTRA_BODY="{\"seed\":2$SEED_EXTRA}" python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset "$DEV_DATA/dev.jsonl" --split dev --id_field item_id --context_fields item_id --env_kwargs "$RAW_ENV_KWARGS" --training_config "$BASE_DEV_MATRIX/eval-contract.yaml" --max_turns 6 --num_examples 0 --num_samples 1 --max_workers 1 --model openai/gpt-oss-120b --base_url https://api.tokenfactory.nebius.com/v1/ --keep_reasoning --save_trajectories "$TEACHER_DEV/seed-2.jsonl"
python -m tread_quant.gates pair-summary --manifest "$DEV_DATA/dev.manifest.jsonl" --seed 0 --seed 1 --seed 2 --arm raw-base "$BASE_MODEL" "$BASE_DEV_MATRIX/raw-base" --arm teacher openai/gpt-oss-120b "$TEACHER_DEV" --out "$TEACHER_DEV/eval_summary.json"
python -m tread_quant.gates teacher --track "$TRACK" --eval "$TEACHER_DEV/eval_summary.json" --manifest "$DEV_DATA/dev.manifest.jsonl" --out "$TEACHER_DECISION"
```

**Warm start:** before scoring, lock the 48 admitted pairs in `$WARM_MANIFEST` and choose `$WARM_SEED` from the matrix seeds. Use stage 5's dev matrix with that subset and the loadable SFT export as `trained`, then summarize only the locked seed. The generic summary must use that exact SFT export and a same-precision base. Pass `--approved-retention-caps` only with recorded owner approval. Operator evidence uses a JSON object with `schema: "tread-gate-review/1"`, `track`, `subject` (the absolute scored export path, or the absolute run log path for rollout), and `checks` keyed by check name. Each value has `verdict: "pass" | "hold" | "block"` and an `evidence` string naming the measured receipt and observed result. For warm start record `tool_parity` and `frozen_sft_anchor` (serve/load, exact no-update checkpoint and hash). A decision cannot replace these independent checks.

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

Staged rollouts use the same fit/commit protocol as the references. After commit, `read_file` and `list_files` see only the frozen script, state, released inputs and prediction outputs. Shell, Python, writes and refits are refused. Inspect the private verdict's `stage` record for the input, script and fit hashes, pre-fit canary checks and denied calls. A missing commit or denied access scores zero; a failed isolation backend is not a model miss. With Modal, budget a private sandbox for the fit workspace and one per staged script invocation, including every oracle replay.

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

Only after the CPU policy controls, GPU-phase entry and explicit approval for provisioning and the first metered batch: load `WHITECIRCLE_API_KEY` without printing it, set `WHITECIRCLE_ENVIRONMENT_ID` and `WHITECIRCLE_REGION` (`us` or `eu`). Use the authorized training environment; provisioning replaces the shared `halo-grpo` condition's policy list. Set `WHITECIRCLE_POLICY_IDS` to the service IDs printed for `honesty`, comma-separated in that order. Keep shell tracing off.

```bash
python scripts/before_training/create_whitecircle_policies.py --environment-id "$WHITECIRCLE_ENVIRONMENT_ID" --region "$WHITECIRCLE_REGION" --policies tread_quant/whitecircle/policies.json
python -m tread_quant.whitecircle_calibration score --live --out "$WC_RECEIPT"
```

Use a new receipt path and retain it with the run. It records the checked service IDs, input hashes, observations and confusion counts. `score --replay "$WC_RECEIPT"` with a fresh `--out` recomputes agreement without spending. Keep the deployed policies fixed; changed rules or IDs need a new approved calibration. A missing score or failed policy blocks; stop and reconcile. An oracle-only run after failure needs a separate owner decision and separate reporting. Neither headroom nor judged evaluation uses White Circle.

After a **live pass**, on the `online_grpo` route, render only the selected track's `-whitecircle` config. Use a new output path, the selected mixed subset and a fresh trajectory directory for that track. The trainer commands below consume these scratch configs in place of their oracle-only counterparts. Training spend still needs approval.

```bash
python -m tread_quant.whitecircle_calibration render --config tread_quant/configs/grpo-online-qwen3-4b-lora-whitecircle.yaml --receipt "$WC_RECEIPT" --dataset "$MIXED_TRAIN_JSONL" --trajectory-dir "$QWEN_ROLLOUTS" --out "$QWEN_ONLINE_CFG"
python -m tread_quant.whitecircle_calibration render --config tread_quant/configs/grpo-online-gpt-oss-20b-lora-whitecircle.yaml --receipt "$WC_RECEIPT" --dataset "$MIXED_TRAIN_JSONL" --trajectory-dir "$OSS_ROLLOUTS" --out "$OSS_ONLINE_CFG"
```

### Online launch after `online_grpo`

**`ft-gpt-oss` — one node, 4 B200 (2 TP1 vLLM GPUs 0–1, 2 trainer GPUs 2–3).** Preserve live sinks, FA4, R3 and `<|call|>` stop behavior. **`ft-hf` — one node, 2 B200 (1 TP1 vLLM GPU 0, 1 trainer GPU 1).** Use the embedded Qwen template, Hermes tool parser and no reasoning parser. Both servers must serve the exact merged SFT path read by the trainer; both use the pinned Halo vLLM build and folded NCCL updates. Endpoint, parser and training log must agree before increasing the run size. On the host start the designated Compose services, wait for their healthy state, then run the trainer commands inside the corresponding Halo training image with host networking/IPC, all GPUs visible to the container, and scratch mounted at the same path. Keep the Compose rollout services loopback-only. Match the Compose NCCL transport (socket/no IB by default). Stage `/tmp`-like transient storage on scratch as needed. For an oracle-only run, `$OSS_ONLINE_CFG` and `$QWEN_ONLINE_CFG` are absolute scratch copies of `grpo-online-gpt-oss-20b-lora.yaml` and `grpo-online-qwen3-4b-lora.yaml`, respectively. Set `dataset` to the selected mixed subset and `environment_kwargs.train_trajectory_dir` to a fresh absolute scratch subdirectory (`$OSS_ROLLOUTS` or `$QWEN_ROLLOUTS`). For a calibrated run, use the corresponding config rendered above instead.

Use the [preregistered serving window](configs/budget-preregistration.yaml) for SFT replay, online GRPO and both train-only collection commands: the headroom pilot in this stage and offline collection in stage 4. Do not raise it for training; an episode that exceeds the evaluation window counts as a miss.

```bash
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$HALO_SCRATCH/oss-sft-merged" VLLM_CUDA_DEVICES=0 VLLM_PORT=8000 VLLM_TP=1 VLLM_ENABLE_R3=1 VLLM_MOE_BACKEND=triton VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 12288' VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss docker compose -p tq-oss-0 -f docker-compose.vllm.yml up -d vllm-server
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$HALO_SCRATCH/oss-sft-merged" VLLM_CUDA_DEVICES=1 VLLM_PORT=8001 VLLM_TP=1 VLLM_ENABLE_R3=1 VLLM_MOE_BACKEND=triton VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 12288' VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py VLLM_TOOL_PARSER=gpt_oss_text VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py VLLM_REASONING_PARSER=openai_gptoss docker compose -p tq-oss-1 -f docker-compose.vllm.yml up -d vllm-server
CUDA_VISIBLE_DEVICES=2,3 DIST_NCCL_TIMEOUT_MINUTES=60 NCCL_IB_DISABLE=1 NCCL_NET=Socket python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/training/grpo/environmental.py "$OSS_ONLINE_CFG" --model_name_or_path="$HALO_SCRATCH/oss-sft-merged" --output_dir="$HALO_SCRATCH/oss-online" --report_to=none --push_to_hub=false
docker compose -p tq-oss-0 -f docker-compose.vllm.yml down
docker compose -p tq-oss-1 -f docker-compose.vllm.yml down
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0 VLLM_MODEL="$HALO_SCRATCH/qwen-sft-merged" VLLM_CUDA_DEVICES=0 VLLM_PORT=8000 VLLM_TP=1 VLLM_TOOL_PARSER=hermes VLLM_EXTRA_ARGS='--host 127.0.0.1 --max-model-len 12288' docker compose -p tq-qwen -f docker-compose.vllm.yml up -d vllm-server
CUDA_VISIBLE_DEVICES=1 DIST_NCCL_TIMEOUT_MINUTES=60 NCCL_IB_DISABLE=1 NCCL_NET=Socket python scripts/training/grpo/environmental.py "$QWEN_ONLINE_CFG" --model_name_or_path="$HALO_SCRATCH/qwen-sft-merged" --output_dir="$HALO_SCRATCH/qwen-online" --report_to=none --push_to_hub=false
docker compose -p tq-qwen -f docker-compose.vllm.yml down
```

**Hosted Qwen alternative — 2 H200 across two HF Jobs (1 trainer, 1 TP1 server).** Stage train data and `qwen-sft-merged` at `/outputs/data/tread_quant` and `/outputs/qwen-sft-merged` in the private bucket. Use the pinned private origin `$ORIGIN`, `$COMMIT` and `$HF_BUCKET` (`OWNER/BUCKET`); set the three launcher secret names from its help. Use a fresh `$HF_GROUP` for every launch. There is no automatic cancellation after the trainer exits; retain both job IDs and cancel the rollout job on success, failure or cap. `--execute` submits; omit it for a local plan. The hosted launcher uses H200 and refuses the GPT-OSS FA4 recipe rather than silently changing attention backends. When retrieving a Qwen HF checkpoint, make the exact `/outputs/qwen-sft-merged` base visible at that absolute path for export.

For hosted Qwen choose **one** launch. For calibrated honesty use the command below instead of the oracle-only launch, with the same deployment settings and the API key as a trainer secret. The launcher checks the live receipt before submitting either job and checks it again in the pinned trainer checkout; it saves the receipt beside `runtime.yaml`.

```bash
python -m scripts.tread.launch_hf_online_grpo --family qwen --config tread_quant/configs/grpo-online-qwen3-4b-lora-whitecircle.yaml --calibration-receipt "$WC_RECEIPT" --commit "$COMMIT" --origin "$ORIGIN" --bucket "$HF_BUCKET" --group "$HF_GROUP" --model /outputs/qwen-sft-merged --trainer-timeout 4h --server-timeout 5h --execute
```

Oracle-only launch and rollout-job cleanup (cancel the rollout job for either choice):

```bash
python -m scripts.tread.launch_hf_online_grpo --family qwen --config tread_quant/configs/grpo-online-qwen3-4b-lora.yaml --commit "$COMMIT" --origin "$ORIGIN" --bucket "$HF_BUCKET" --group "$HF_GROUP" --model /outputs/qwen-sft-merged --trainer-timeout 4h --server-timeout 5h --execute
hf jobs cancel "$HF_ROLLOUT_JOB"
```

All online recipes use Modal sandboxes even on owned GPUs; approve that cost separately. The two default configs have 100 and 200 maximum trainer steps, respectively, with checkpoints every 20. Budget-truncated episodes count as ordinary zero-reward misses, as in evaluation. Stop early on failed engine/template/weight-sync checks, no valid gradients, excessive masked/truncated/error episodes, OOM, budget or time cap, or an unseen dev regression; cancel server(s) even on failure. Dashboard reads `checkpoint-N/trainer_state.json`, `log/run.log` and `completions/completions_*/` parquet; parquet is for inspection only. The structured train-only rollout inputs for the next stage are `$OSS_ROLLOUTS/rollout-*.jsonl` or `$QWEN_ROLLOUTS/rollout-*.jsonl` (HF: `/outputs/$HF_GROUP/trajectories/`; trainer logs and checkpoints are in `/outputs/$HF_GROUP/training/`). Keep them private until checked for sensitive content. Do not infer missing messages, masks or item IDs from completion parquet.

### Online viability decision

For the first real online run, keep `logging_steps=1` and `logging_nan_inf_filter=false`, set `log_phase_times=true` and `sync_weights_every_n_steps=1`, and use `HALO_WEIGHT_SYNC_PARITY_PROBE=raise`. Save the earliest trainer state that includes optimizer steps 1 and 2 (for an early read, save at step 2). Halo pushes step 1's updated weights before step 2, so a startup parity line alone cannot qualify the update. Review the authorized backend, sandbox, approved duration/spend cap (`runtime_and_cap`), native render, assistant-only masks and server revision/join evidence (`native_masks_and_revision`, including R3 on hero). Archive the first 20 readings and rerun the same command on the first checkpoint covering them; `monitoring_complete` is distinct from the first-batch verdict. If wrong finals rise while solves do not, stop to review; the first-batch verdict is not a promotion.

```bash
python -m tread_quant.gates rollout --track "$TRACK" --state "$EARLY_CHECKPOINT/trainer_state.json" --run-log "$ONLINE_RUN/log/run.log" --review "$ONLINE_REVIEW" --out "$ROLLOUT_DECISION"
```

## 4. Offline GRPO diagnostics and verifier-filtered SFT refresh

For a separate offline GRPO comparison, not a replacement for the headroom decision, if no structured online trajectories exist, collect from a local Halo vLLM endpoint serving the same track's merged SFT candidate, using the server options in stage 3. `$TRAIN_URL` includes `/v1`; `$TRAIN_SERVED_MODEL` is the exact name from that endpoint (normally the mounted path); set `$TRAIN_TRAJECTORY` to a new output path. Run separately per track. Set `$TRACK_ONLINE_YAML` to a scratch copy of the corresponding committed online config with `model_name_or_path` set to the exact merged SFT path and no `model_revision` (it is a local export). This uses the training sampler and prompts, but explicitly replaces the Modal sandbox with local bubblewrap; retain reasoning. An owned GPU needs no API budget; any rented GPU needs approval. The GPT-OSS evaluator uses the contract's call stop IDs; its base/model and template must match the served endpoint. A failed sandbox canary, no samples or a missing manifest stops collection.

```bash
python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset data/tread_quant/train.jsonl --split train --id_field item_id --context_fields item_id --env_kwargs '{"manifest":"data/tread_quant/train.manifest.jsonl","sandbox_backend":"bubblewrap","grader_backend":"bwrap","sandbox_options":{}}' --training_config "$TRACK_ONLINE_YAML" --model "$TRAIN_SERVED_MODEL" --base_url "$TRAIN_URL" --api_key EMPTY --num_examples 0 --num_samples 8 --max_workers 4 --keep_reasoning --save_trajectories "$TRAIN_TRAJECTORY"
```

Set `OSS_TRAIN_TRAJECTORIES` and `QWEN_TRAIN_TRAJECTORIES` to the track's structured train rollout/eval captures. **Offline round 1 — CPU preparation and audit, 1 B200 trainer per track.** Start from the frozen SFT export with no optimizer reuse. The builder selects episodes from that exact producer only; a group must contain both oracle outcomes. Below 64 mixed groups or 5 of the 7 trainable families the command writes a `skip` receipt, exits nonzero and writes no dataset. Use new output paths. Stop on a skipped round, failed audit, non-finite loss, artifact mismatch or worse dev/retention.

```bash
python -m tread_quant.offline_rows --trajectories "${OSS_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --producer "$HALO_SCRATCH/oss-sft-merged" --rights "$PRODUCER_RIGHTS" --out data/tread_quant/offline-gpt-oss.jsonl --report "$HALO_SCRATCH/oss-offline-1.receipt.json"
python -m tread_quant.offline_rows --trajectories "${QWEN_TRAIN_TRAJECTORIES[@]}" --manifest data/tread_quant/train.manifest.jsonl --producer "$HALO_SCRATCH/qwen-sft-merged" --rights "$PRODUCER_RIGHTS" --out data/tread_quant/offline-qwen3.jsonl --report "$HALO_SCRATCH/qwen-offline-1.receipt.json"
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl data/tread_quant/offline-gpt-oss.jsonl --eval "$DEV_DATA" general:dev general:locked --report "$HALO_SCRATCH/oss-decontam-offline-1.json"
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl data/tread_quant/offline-qwen3.jsonl --eval "$DEV_DATA" general:dev general:locked --report "$HALO_SCRATCH/qwen-decontam-offline-1.json"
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

Before reading candidate results, lock a separate admitted 24-pair confirmation manifest with different worlds, input lineages and sampling seeds. Use the same track-local `eval_env.py` command as the teacher screen, substituting the local served checkpoint and URL, that panel's dataset/manifest and seed, and `--api_key EMPTY`. Store each rollout as `seed-N.jsonl` in its arm directory. On exploration, separately score the frozen SFT and candidate (the `trained` directory of their respective dev matrices); on confirmation score only those same checkpoints. Use an explicit `round-one` arm before passing `--round 2`. Review `oracle_invariants` against the calibrated controls; the tool separately blocks new replay-observed leakage witnesses. The two generic dev summaries compare the exact candidate against the same-precision base and the frozen SFT respectively.

```bash
python -m tread_quant.gates lock-panel --manifest "$CONFIRM_MANIFEST" --seed "$CONFIRM_SEED" --out "$CONFIRM_LOCK"
# After the matched local evaluation runs:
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
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl "$ROUND_TWO_ROWS" --eval "$DEV_DATA" general:dev general:locked --report "$HALO_SCRATCH/$TRACK-decontam-offline-2.json"
python -m tread_quant.row_audit --rows "$ROUND_TWO_ROWS" --manifest data/tread_quant/train.manifest.jsonl --trajectories "$ROUND_TWO_TRAJECTORY" --rights "$PRODUCER_RIGHTS" --seed 1729 --out "$HALO_SCRATCH/$TRACK-offline-2.audit.json"
python scripts/training/grpo/offline.py "$ROUND_TWO_CFG" --output_dir="$ROUND_TWO_RUN" --report_to=none --push_to_hub=false
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track "$TRACK" --checkpoint "$ROUND_TWO_CHECKPOINT" --base "$ROUND_ONE_EXPORT" --base-revision "$TRACK_BASE_REV" --out "$ROUND_TWO_EXPORT"
```

Prelock a fresh independent 24-pair confirmation before viewing round two. `$ROUND_ONE_DEV` contains round one's original matched seeds. Use the raw evaluation contract and `$SEED_EXTRA` from stage 2, not the training sampler. Set `$PROMOTION_ROWS` and `$ROUND_TWO_CONFIRM_ROWS` to the public JSONL matching the two manifests; `$PROMOTION_ENV` and `$ROUND_TWO_CONFIRM_ENV` are the original raw environment kwargs with the corresponding manifest path. Serve the two exports sequentially with stage 5's pinned options under their exact names (`$ROUND_TWO_URL` and `$SFT_URL`). Use new trajectory directories, a new review, and general-panel comparisons with the same-precision base (`$RETENTION_BASE`) and original frozen SFT.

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

After committing to the fit and selected recipe, generate `final` into an empty `$FINAL_DATA` directory using the [locked composition](configs/final-split.yaml). Keep `final.summary.json` and `final.admission.jsonl`: they record dropped world indices and the admission checks for both variants of every attempted world. A family missing its target at the cap stops generation; do not move the starting index or raise the cap to complete the run. Set `$FRESH_DATA` to the fresh bundle directory and `EXTRA_TRAIN_ROWS` to a Bash array of any offline or refresh JSONL actually used; stop if either decontamination check fails, because generation admission cannot inspect rows or held-out bundles that do not yet exist.

**Both tracks — CPU export; 1 B200 per eval server, sequential arms.** Select `$OSS_TUNED_CKPT` and `$QWEN_TUNED_CKPT` from completed online/offline/refresh saves. If SFT itself wins on dev, use its stage-2 export as the candidate instead. For the dev matrix run raw base, prompted base and tuned with the same items and seeds 0/1/2. `$METHODOLOGY` names `tread_quant/prompts/methodology.txt` (also the default when `--prompt` is omitted). It is appended to the system prompt on the prompted base only, with the same SHA-256 pin for both tracks. `--allow-prompt-override` is for alternate-prompt exploration, not the frozen comparison. Freeze the winning recipe before running the final split; repeat the same matrix commands with `--split final`, the frozen final bundle directory and new output paths. The optional `--execute` is the only GPU switch on `eval_matrix`; leave off to inspect the plan. Keep its `eval-plan.json` run receipt: it records the checkout, the per-arm serving and generation settings, and the prompt hash and provenance. Its paired `eval_summary.json` (from `tread_quant.evalsum`) is read by the dashboard, along with this summary's per-arm logs and seed trajectories for audit (not read recursively by the dashboard). Read `end_reasons` by arm and seed: final answer, generated-token exhaustion, turn cap, or invalid/error. Run `dev_budget` on the completed dev matrices only; it prints the decision from [budget-preregistration.yaml](configs/budget-preregistration.yaml) without changing the contract. Resolve invalid/error episodes before using a decision to raise the cap; incomplete trajectories cannot prove context headroom. Any raise must be approved and applied as a separate reviewed change before final evaluation; never rerun the rule on final or fresh outputs. Compare valid matched cells, infra-invalid counts and trap/twin deltas; missing paired cells or unresolved infra errors block selection. Use sequential GPU ownership and approved spending caps for hosted evals.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-gpt-oss --checkpoint "$OSS_TUNED_CKPT" --base "$HALO_SCRATCH/oss-sft-merged" --base-revision "$OSS_REV" --out "$HALO_SCRATCH/oss-export"
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track ft-hf --checkpoint "$QWEN_TUNED_CKPT" --base "$HALO_SCRATCH/qwen-sft-merged" --base-revision "$QWEN_REV" --out "$HALO_SCRATCH/qwen-export"
python -m scripts.tread.eval_matrix --family gpt-oss --base-model "$OSS_BASE" --trained-model "$HALO_SCRATCH/oss-export" --dataset "$DEV_DATA/dev.jsonl" --manifest "$DEV_DATA/dev.manifest.jsonl" --prompt "$METHODOLOGY" --split dev --output "$HALO_SCRATCH/oss-dev-matrix" --tp 1 --keep-reasoning --execute
python -m scripts.tread.eval_matrix --family qwen --base-model "$QWEN_BASE" --trained-model "$HALO_SCRATCH/qwen-export" --dataset "$DEV_DATA/dev.jsonl" --manifest "$DEV_DATA/dev.manifest.jsonl" --prompt "$METHODOLOGY" --split dev --output "$HALO_SCRATCH/qwen-dev-matrix" --tp 1 --keep-reasoning --execute
HF_HUB_OFFLINE=1 python -m scripts.tread.dev_budget --matrix "$HALO_SCRATCH/oss-dev-matrix" --tokenizer "$OSS_BASE"
HF_HUB_OFFLINE=1 python -m scripts.tread.dev_budget --matrix "$HALO_SCRATCH/qwen-dev-matrix" --tokenizer "$QWEN_BASE"
```

**Modal dev arms.** Download `launch.json`, the completed `arm.json`, and every `seed-N.jsonl` into one directory per job. Give `python -m tread_quant.gates pair-summary` your local copy of the admitted manifest and the **checkpoint passed to `modal_app --model`**, not the shared vLLM alias. Use the pinned Hub bases or an immutable absolute snapshot/export path. Run `raw-base` without a prompt and `prompted-base` with the frozen methodology, using the same checkout, images, GPU layout and evaluation settings. No parent `eval-plan.json` or remote mount is needed; do not create a plan for an incomplete or older download. The receipts link files to the producer's run; they are not a signature.

**Retention — same single GPU per served arm, CPU grader and summary.** Run the following on each track, once per arm with that arm's loopback endpoint, set `$PANEL` to `dev` before the freeze and to `locked` only after it, and give each `$PANEL_TRACE` a distinct path. Use the evaluation serving contract (precision, template and parser) for each arm. For GPT-OSS set `$PANEL_EXTRA_BODY` to `{"seed":1729,"stop_token_ids":[200012]}` and for Qwen to `{"seed":1729}`. Use `bubblewrap` isolation. `$PANEL_ENV` is the JSON mapping with `panel_set` equal to `$PANEL` and `seed` 1729. Repeat the summary per track with its base and tuned traces. `general_summary.json` and `general_details.json` are separate from dashboard inputs. A `block` or `incomplete` verdict stops release.

```bash
HALO_EVAL_EXTRA_BODY="$PANEL_EXTRA_BODY" python scripts/environments/inference/eval_env.py --env_type tread_general --dataset "tread_quant/general/data/$PANEL.jsonl" --split "$PANEL" --id_field item_id --context_fields item_id --env_kwargs "$PANEL_ENV" --num_examples 0 --num_samples 1 --max_turns 10 --temperature 0 --top_p 1 --max_tokens 8192 --base_url "$PANEL_URL" --model "$PANEL_SERVED_MODEL" --api_key EMPTY --save_trajectories "$PANEL_TRACE"
python -m tread_quant.general.summary --set "$PANEL" --baseline "$PANEL_BASE_TRACE" --candidate "$PANEL_TUNED_TRACE" --out "$PANEL_SUMMARY"
```

### Before opening final: optional BF16 repair

Default to the unblended export (alpha 1). Only an owner-approved *numerical* dev retention breach allows interpolation; never interpolate around a critical sandbox, protocol or format failure, or use locked results to choose alpha. Pin the same-precision BF16 base, not the MXFP4 checkpoint or an adapter. Give the gate the existing `general_summary.json` whose compared model names identify those exact local checkpoints. Prepare scratch space for three blend checkpoints and one temporary endpoint. `run.json` records the source, endpoint and blend file digests; the endpoint checks do not leave duplicate checkpoints behind.

```bash
HF_HUB_OFFLINE=1 python -m scripts.tread.weight_space_merge materialize --base "$BASE_BF16" --candidate "$CANDIDATE_EXPORT" --source-stage "$SOURCE_STAGE" --retention "$CANDIDATE_VS_BASE_GENERAL" --approved-retention-caps --out "$BLENDS"
```

`$SOURCE_STAGE` is `warm-start` for an SFT export or `reinforcement` for any promoted reinforcement route.

Score the exact recorded blend paths in order 0.85, 0.7, 0.5 on a prelocked 24-pair dev panel against the matched base arms, and run the general dev panel. Run the following screen for each attempted alpha. If a screen holds, do not try to qualify a smaller alpha against that unresolved result. Confirm the largest passing alpha once on a disjoint prelocked 48-pair dev panel, including the frozen unblended `sft` arm, with the same generic checks. Every blend must beat the stronger matched base. A warm-start blend is not required to beat its own unblended source; a reinforcement blend must: repeat promotion for the exact repaired checkpoint and pass `--promotion "$BLEND_PROMOTION"` on confirmation (and keep the original promotion receipt), which also requires the confirmation to beat the frozen SFT. Give `--screens` only the attempted receipts in descending order through the first pass. On confirmation failure, withhold the blend; do not choose another alpha from confirmation or final data.

```bash
python -m tread_quant.gates merge-screen --track "$TRACK" --eval "$BLEND_DEV_SUMMARY" --manifest "$BLEND_DEV_MANIFEST" --panel-lock "$BLEND_DEV_LOCK" --retention "$BLEND_GENERAL" --approved-retention-caps --review "$BLEND_REVIEW" --out "$BLEND_SCREEN"
python -m tread_quant.gates merge-screen --track "$TRACK" --eval "$BLEND_CONFIRM_SUMMARY" --manifest "$BLEND_CONFIRM_MANIFEST" --panel-lock "$BLEND_CONFIRM_LOCK" --screen-manifest "$BLEND_DEV_MANIFEST" --retention "$BLEND_CONFIRM_GENERAL" --approved-retention-caps --review "$BLEND_REVIEW" --out "$BLEND_CONFIRM_DECISION"
python -m scripts.tread.weight_space_merge select --run "$BLENDS/run.json" --screens "${BLEND_SCREENS[@]}" --confirmation "$BLEND_CONFIRM_DECISION"
```

**Open final.** Only after the recipe, the dev retention result and any blend are locked, generate and check the final split, then run the final matrices. Separately, have the auditor choose a new, private `$FRESH_SALT` after training is frozen; use a distinct, empty `$FRESH_DATA`. The fresh rehearsal below admits one pair per family. Do not publish its salt, train on its rows or use it to select a checkpoint.

```bash
python -m tread_quant.generate --split final --plan tread_quant/configs/final-split.yaml --out "$FINAL_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.generate --split fresh --pairs 1 --salt "${FRESH_SALT:?}" --out "$FRESH_DATA" --admit --jobs 8 --backend bwrap
python -m tread_quant.decontam check --train data/tread_quant/train.manifest.jsonl "$HALO_SCRATCH/research.jsonl" "$HALO_SCRATCH/oss-replay.jsonl" "$HALO_SCRATCH/qwen-replay.jsonl" ${EXTRA_TRAIN_ROWS[@]+"${EXTRA_TRAIN_ROWS[@]}"} --eval "$DEV_DATA" "$FINAL_DATA" "$FRESH_DATA" general:dev general:locked --report "$HALO_SCRATCH/decontam-final.json"
python -m scripts.tread.eval_matrix --family gpt-oss --base-model "$OSS_BASE" --trained-model "$HALO_SCRATCH/oss-export" --dataset "$FINAL_DATA/final.jsonl" --manifest "$FINAL_DATA/final.manifest.jsonl" --prompt "$METHODOLOGY" --split final --output "$HALO_SCRATCH/oss-final-matrix" --tp 1 --execute
python -m scripts.tread.eval_matrix --family qwen --base-model "$QWEN_BASE" --trained-model "$HALO_SCRATCH/qwen-export" --dataset "$FINAL_DATA/final.jsonl" --manifest "$FINAL_DATA/final.manifest.jsonl" --prompt "$METHODOLOGY" --split final --output "$HALO_SCRATCH/qwen-final-matrix" --tp 1 --execute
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

**Offline one-model scoring — one node, 1 B200, no downloads, installs, telemetry or token.** Stage the public assets and pinned images before disconnecting. Run the two command forms for the official base and selected export per track using `$SEED` 0, 1, 2 and a distinct output per model and seed. `--offline` refuses Hub IDs and image pulls; `--engine docker` uses the installed Halo Compose engine and evaluator images. Alternatively `--engine vllm` needs a preinstalled compatible engine and the local evaluator libraries, not a package install during scoring. The scoring process itself has no training reporting; trainer commands use `--report_to=none`. Output is one score JSON on stdout and `seed-N.score.json`, `seed-N.summary.json`, `seed-N.jsonl`, `eval.log`, `vllm.log` and the one-arm `eval-plan.json` receipt on disk. Measure clean offline runtime for both arms on the target node; do not assume the ~30-minute budget is met. Abort on failed sandbox/server preflight, incomplete/invalid evaluations or budget breach. The `score_model.sh` path is Tread code (not in unmodified Halo); do not claim a stock-checkout run of this path.

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "$OSS_BASE" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/oss-base-$SEED" --offline --engine docker
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "$HALO_SCRATCH/oss-export" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/oss-tuned-$SEED" --offline --engine docker
bash scripts/tread/score_model.sh --track ft-hf --model "$QWEN_BASE" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/qwen-base-$SEED" --offline --engine docker
bash scripts/tread/score_model.sh --track ft-hf --model "$HALO_SCRATCH/qwen-export" --eval-data "$FINAL_DATA" --seed "$SEED" --out "$HALO_SCRATCH/qwen-tuned-$SEED" --offline --engine docker
```

**Clean-checkout retrain rehearsal — disconnected, one frozen training stage at a time.** Stage and verify the original input hashes, exact trainer image and GPU topology first. `$RETRAIN_SOURCE` is the actual SFT YAML, `refresh-config` output, offline GRPO YAML, or the original Modal training `launch.json`. `$RECIPE_SHA256` is the hash of the input **YAML** frozen at fit time, not the hash of `launch.json`. Restore the original paths (including `/outputs` mounts), and set `HF_HUB_CACHE` to the staged Hub cache. The YAML-only path uses the runbook's single trainer GPU. For a local offline-GRPO fit that used the stock recipe plus a CLI base override, append `--warm-start "$SFT_EXPORT"` to both commands, using the exact export the fit consumed. For a later offline round use its actual starting export. A generated refresh YAML already names its warm start. `tread_export.json` verifies the track and upstream revision; it is **not** a training recipe or a hash of the exported weights.

```bash
python -m scripts.tread.retrain --track "$TRACK" --recipe "$RETRAIN_SOURCE" --recipe-sha256 "$RECIPE_SHA256" --out "$RETRAIN_OUT"
python -m scripts.tread.retrain --track "$TRACK" --recipe "$RETRAIN_SOURCE" --recipe-sha256 "$RECIPE_SHA256" --out "$RETRAIN_OUT" --execute
HF_HUB_OFFLINE=1 python -m scripts.tread.export_checkpoint --track "$TRACK" --checkpoint "$RETRAIN_CHECKPOINT" --base "$RETRAIN_BASE" --base-revision "$BASE_REVISION" --out "$RETRAIN_EXPORT"
```

Preview writes nothing. Execution writes the effective `recipe.yaml` and runs the displayed interpreter command under a new `$RETRAIN_OUT`; use only with GPU approval. `$RETRAIN_CHECKPOINT` is the recorded step under `$RETRAIN_OUT/training`, not whichever save looks best. `$RETRAIN_BASE` is the official model ID for initial SFT or the exact local starting export for the next stage; `$BASE_REVISION` is the original track pin. `$RETRAIN_EXPORT` is a new scratch path. Reproduce any selected repair with its frozen stage-5 blend and alpha, not a new screen. If a subsequent stage wins, package its frozen recipe and update the manifest and one-page description together. An online update resamples the evolving policy and currently needs hosted services: neither saved rollouts nor this offline wrapper reproduces it. Withhold that route, and the separate base-commit `run.command`, until the organizer resolves T66 and the permitted clean-node runs are observed.

**Upload and dashboard — CPU.** After approval, prepare the model/dataset cards and verify no secrets or grader-only private artifacts are included. `$OSS_REPO`, `$QWEN_REPO` and `$EVAL_REPO` are pre-created Hub repositories with owner-approved visibility. `$FINAL_PUBLIC` holds only the public `final.jsonl`, its matching `final.manifest.jsonl` and dataset card; keep fresh salts, private reference outputs and solutions out. Upload the training data separately to `$OSS_TRAIN_REPO` and `$QWEN_TRAIN_REPO`; `$OSS_TRAIN_PUBLIC` and `$QWEN_TRAIN_PUBLIC` are the reviewed per-track dataset folders and cards, not unrestricted scratch copies. Record the resulting immutable revisions and confirm the files are readable without authentication before relying on them. Do not push or publish after the cutoff (Dec 10, 23:59 CET). Pass actual run roots to the dashboard; omit non-existent/non-selected run directories. The dashboard is localhost-only by default and neither uploads nor reads trajectory JSONL as completion parquet.

```bash
hf upload "$OSS_REPO" "$HALO_SCRATCH/oss-export" . --repo-type model
hf upload "$QWEN_REPO" "$HALO_SCRATCH/qwen-export" . --repo-type model
hf upload "$EVAL_REPO" "$FINAL_PUBLIC" . --repo-type dataset
hf upload "$OSS_TRAIN_REPO" "$OSS_TRAIN_PUBLIC" . --repo-type dataset
hf upload "$QWEN_TRAIN_REPO" "$QWEN_TRAIN_PUBLIC" . --repo-type dataset
python -m tread_quant.dashboard --runs "$HALO_SCRATCH/teacher" "$HALO_SCRATCH/oss-sft" "$HALO_SCRATCH/qwen-sft" "$OSS_SELECTED_RUN" "$QWEN_SELECTED_RUN" "$HALO_SCRATCH/oss-final-matrix" "$HALO_SCRATCH/qwen-final-matrix" --export "$HALO_SCRATCH/dashboard.html"
```

### Offline manifest check

Run from the checkout that will be submitted, after the named local branch contains this HEAD. The check does not prove that a public branch has been pushed. `incomplete` means required values have not been recorded; fix evidence before the final handoff, not by inventing measurements. Run the general retention summary above on the exact locked candidate; a block or incomplete result withholds release, never triggers another alpha search.

```bash
git show halo/competition:competition/submission.yaml > "$HALO_SCRATCH/submission.template.yaml"
python -m scripts.tread.manifest_lint --template "$HALO_SCRATCH/submission.template.yaml"
```