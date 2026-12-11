# Submission

**Diagnostic entry, no final evaluation (D-100).** This track stopped at v4 before a final run; on the leave-family-out development panel every Qwen arm, the base included, scored 0 of 84 trap episodes (D-111). It is submitted to document the recipe, the data and the negative result, not as a scored model.


## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius (white-circle is not declared, D-091)
- Team lead: @0xharryriddle
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

Same task set, oracle and SFT pipeline as the gpt-oss track, applied to Qwen3-4B-Instruct-2507 with LoRA SFT on oracle-verified trajectories plus licensed replay.

## Result

**No final evaluation was run for this track (D-100).** No held-out claim is made. Development only: warm-start dev panel trained 96/96 vs raw 0/96 and prompted 0/96; general-capability retention on `general:dev` was blocked (macro −13.54 pp [−21.88, −5.21], tools −16.67 pp [−33.33, −4.17]). Source: `evidence/qwen-v4/phase3-decision.json` (local, not the binding gate output).

## How to reproduce

The pinned base download is required: `retrain.py` resolves `Qwen/Qwen3-4B-Instruct-2507` at `models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f…` and refuses to launch without its full safetensors, not just the tokenizer and config.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "sft/*" --local-dir data/tread_quant/hub
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
python -m scripts.tread.retrain --track ft-hf --recipe tread_quant/configs/release/sft-qwen3-4b-v4.yaml --out "${HALO_SCRATCH:?}/qwen-retrain" --execute
```

## What it builds on

Halo, `OpenAssistant/oasst1` and `NousResearch/hermes-function-calling-v1` (Apache-2.0), hosted `openai/gpt-oss-120b` teacher outputs via Nebius Token Factory (Nebius terms).

## Limits

No final evaluation; retention blocked; dev data only; same T66 `run.command` limit as the other track.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
