---
license: apache-2.0   # PENDING: effective license of the combined bundle after the teacher-rights review (PACKAGING-TODO.md)
task_categories: [text-generation]
tags: [tread-quant, halo-competition, agentic, tool-use, quant-research]
---

# Tread-Quant SFT trajectories

Training corpus for the two Tread-Quant fine-tunes (`ft-gpt-oss`, `ft-hf`): agent trajectories that write and run `solution.py` in a sandbox for synthetic market-data research tasks, filtered to oracle-verified episodes, plus licensed general replay. Built by `tread_quant/traces.py` (`build`, `bundle`); the generators are `tread_quant/generate.py` and `tread_quant/families/`.

Hub repo: PENDING `<HF_USER>/tread-quant-sft` (public by the submission cutoff).

## Composition

Counts are PENDING and are read from `data/tread_quant/<bundle>/` after the final bundle is frozen (`python -m tread_quant.row_audit` output, RUNBOOK §1). Nothing here is estimated.

| Part | Origin | License / terms |
|---|---|---|
| Reference trajectories | First-party scripted solutions rendered through the real tools | Released with the repository |
| Self-generated verified trajectories | The student models' own train-split samples with oracle reward 1 | Released with the repository; subject to the base models' licenses |
| Teacher trajectories | `openai/gpt-oss-120b` via Nebius Token Factory; accepted rows only, scrubbed | Nebius Token Factory Supplemental Terms (customer owns Output; no use to develop a competing service), D-051. Admission requires the rights review of D-093: PENDING |
| Replay: `OpenAssistant/oasst1` @ `fdf72ae0`, English reviewed train rows | Apache-2.0 | `tread_quant/replay_sources.json` |
| Replay: `NousResearch/hermes-function-calling-v1` @ `dae3e1d2` (`func-calling.json`) | Apache-2.0 | `tread_quant/replay_sources.json` |

OpenAI API outputs are excluded (D-033). Replay sources and all derivatives are excluded from the general-capability panel.

## Structure

One JSON row per episode: `messages` (system, user, assistant turns with tool calls, tool replies) and `tools`. Only assistant channels train; prompts and tool replies are context (D-048). The `ft-hf` bundle drops reasoning, the `ft-gpt-oss` bundle keeps it on the analysis channel.

## Held-out data

Dev, final, fresh and general-locked worlds are not part of this dataset. The `final` worlds are sealed until candidate selection is frozen.

## Limitations

Synthetic data from one task generator family set (7 train leakage families); no real market data. Verified means the oracle passed, not that the code is ideal. Teacher-derived rows inherit the provider terms above. The dataset is not a benchmark.
