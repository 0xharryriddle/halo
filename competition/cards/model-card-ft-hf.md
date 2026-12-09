---
license: apache-2.0   # weights and adapter; Halo code under the Halo License (LICENSE-HALO.md)
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
tags: [tread-quant, halo-competition, ft-hf, quant-research, lora, development-only]
---

# Tread-Quant (Qwen3-4B-Instruct-2507): SFT checkpoint, development results only

![Tread-Quant Qwen3-4B](figures/hero.png)

Supervised fine-tune of `Qwen/Qwen3-4B-Instruct-2507` with the Halo toolkit for the White Circle Halo Competition, track `ft-hf`.

**There is no final evaluation for this track (D-100).** The remaining budget went to the gpt-oss hero track, so no held-out claim is made. Only development results exist, and general-capability retention was blocked.

Hub repo: [`0xharryriddle/tread-quant-qwen3-4b-sft-v4`](https://huggingface.co/0xharryriddle/tread-quant-qwen3-4b-sft-v4): the folded BF16 export of the v4 diagnostic candidate (no final evaluation, D-100) at the repository root, with the LoRA adapter under `resume_adapter/`. Trained with Halo (https://github.com/whitecircle/halo); Halo code is under the Halo License (`LICENSE-HALO.md`).

## Intended use and non-use

Research use only. Do not use it to claim held-out research-integrity ability: it was never scored on the sealed final. Not for trading or investment advice.

## Training

- Base: `Qwen/Qwen3-4B-Instruct-2507`; the checkpoint's own chat template; reasoning dropped from SFT targets.
- SFT only: LoRA r=32, α=64, LR 3e-05, `tread_quant/configs/release/sft-qwen3-4b-v4.yaml` (the pinned v4 recipe with the dataset path pointing at the published bundle; the build checks that nothing else differs); candidate v4 (the folded checkpoint in this repository): 1 epoch (570 optimizer steps), doubled plain and tool-abstention replay (D-100). LR, rank and α were read from that recipe and checked against the pinned v4 recipe (sha256 `07bf5a96…`) and the run's `trainer_state.json` (peak LR, epoch). No online GRPO ran for it.
- Reward/gate: oracle pass/fail only; White Circle is not used (D-091).

### Training data

SFT bundle `sft-qwen3-v4` (local copy), 2408 rows = train 2278 + test 130, counted from the bundle's attribution fields. The fit used the train split: one epoch at batch 1 × 4 accumulation steps is 570 optimizer steps.

| Source | Rows | License / terms |
|---|---|---|
| First-party reference trajectories | 790 | Released with the repository |
| `openai/gpt-oss-120b` accepted teacher rows via Nebius Token Factory | 178 | Nebius Token Factory Supplemental Terms (D-051); published with the owner's confirmation that the Nebius terms allow it (D-114) |
| Replay: `OpenAssistant/oasst1` @ `fdf72ae0` | 720 | Apache-2.0 (`tread_quant/replay_sources.json`) |
| Replay: `NousResearch/hermes-function-calling-v1` @ `dae3e1d2` | 720 | Apache-2.0 (`tread_quant/replay_sources.json`) |

## Evaluation (development data only)

Source: `evidence/qwen-v4/phase3-decision.json` (local, not the binding gate output: tread_quant.gates pair-summary/warm-start NOT run: the v4 trained arm ran at commit edcd5733 while the reused v3 raw/prompted base arms ran at 35381856, and the pair-summary requires identical Modal execution contexts (gate_panels.py:208)).

| Dev warm-start panel (1 locked seed, seed 1; 48 pairs = 96 episodes per arm) | Passes |
|---|---|
| Trained v4 | 96/96 |
| Raw base | 0/96 |
| Prompted base | 0/96 |

General-capability retention on `general:dev` (not `general:locked`): **blocked**. Tools −16.67 pp [−33.33, −4.17], math −41.67 pp [−66.67, −16.67], macro −13.54 pp [−21.88, −5.21]; breached caps: python, math_knowledge, tools, macro; 4 candidate protocol failures.

| Held-out final | Result |
|---|---|
| Eval-out trap cohort | Not run (D-100) |

## Limitations

- No final evaluation; the dev task gain is on development data that the recipe was tuned against. The gpt-oss track's final showed an adverse held-out result for the same recipe family, so a dev gain should not be read as generalisation.
- Retention caps breached with candidate protocol failures.
- Synthetic worlds only; dev panels are partly affected by overlap in 8 dev items found for the gpt-oss track's bundle (D-102); the Qwen bundle was not separately checked.
- Hosted-teacher rows carry Nebius terms.

## Reproduce

`tread_quant/RUNBOOK.md`, D-089, D-090, D-100.
