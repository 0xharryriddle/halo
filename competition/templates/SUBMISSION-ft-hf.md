# Submission

**Diagnostic entry, no final evaluation (D-100).** This track stopped at v4 before a final run; on the leave-family-out development panel every Qwen arm, the base included, scored 0 of 84 trap episodes (D-111). It is submitted to document the recipe, the data and the negative result, not as a scored model.

<!-- DRAFT in competition/drafts/. Goes on the ft-hf branch. One page at most. -->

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

**No final evaluation was run for this track (D-100).** No held-out claim is made. Development only: warm-start dev panel trained {{fact:qwen.dev.trained}} vs raw {{fact:qwen.dev.raw}} and prompted {{fact:qwen.dev.prompted}}; general-capability retention on `general:dev` was blocked (macro {{fact:qwen.general.macro}}, tools {{fact:qwen.general.tools}}). Source: `evidence/qwen-v4/phase3-decision.json` (local, not the binding gate output).

## How to reproduce

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "sft/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-hf --recipe tread_quant/configs/release/sft-qwen3-4b-v4.yaml --out "${HALO_SCRATCH:?}/qwen-retrain" --execute
```

## What it builds on

Halo, `OpenAssistant/oasst1` and `NousResearch/hermes-function-calling-v1` (Apache-2.0), hosted `openai/gpt-oss-120b` teacher outputs via Nebius Token Factory (Nebius terms).

## Limits

No final evaluation; retention blocked; dev data only; same T66 `run.command` limit as the other track.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
