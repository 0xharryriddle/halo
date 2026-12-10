---
license: other
license_name: mixed
license_link: LICENSES.md
task_categories: [text-generation]
tags: [tread-quant, halo-competition, agentic, tool-use, quant-research]
---

# Tread-Quant SFT trajectories

Training corpora for the two Tread-Quant fine-tunes: agent trajectories that write and run `solution.py` in a sandbox for synthetic market-data research tasks, oracle-verified, plus licensed replay. Built by `tread_quant/traces.py` (`build`, `bundle`); task generators in `tread_quant/generate.py` and `tread_quant/families/`.

Hub repo: [`0xharryriddle/tread-quant-data`](https://huggingface.co/datasets/0xharryriddle/tread-quant-data). Licenses per component are in `LICENSES.md`; the full Halo License is in `LICENSE-HALO.md`.

## Composition (counted from the bundle rows)

| Bundle | Rows | First-party | gpt-oss-120b teacher (Nebius) | Replay oasst1 | Replay hermes |
|---|---|---|---|---|---|
| `sft-gpt-oss` (candidate bundle of the gpt-oss final) | {{fact:oss.bundle.rows}} (train {{fact:oss.bundle.train}} + test {{fact:oss.bundle.test}}) | {{fact:oss.bundle.first_party}} | {{fact:oss.bundle.teacher}} | {{fact:oss.bundle.replay.oasst1}} | {{fact:oss.bundle.replay.hermes}} |
| `sft-qwen3-v4` | {{fact:qwen.bundle.rows}} (train {{fact:qwen.bundle.train}} + test {{fact:qwen.bundle.test}}) | {{fact:qwen.bundle.first_party}} | {{fact:qwen.bundle.teacher}} | {{fact:qwen.bundle.replay.oasst1}} | {{fact:qwen.bundle.replay.hermes}} |

Sources: the `attribution` and `source` fields of the `sft/gpt-oss-v3b` and `sft/qwen-v4` bundles in this repository.

| Origin | License / terms |
|---|---|
| First-party references | Released with the repository (`LicenseRef-Halo`) |
| Teacher rows (`openai/gpt-oss-120b` via Nebius Token Factory, oracle-accepted, scrubbed) | Nebius Token Factory Supplemental Terms: customer owns Output; no use to develop a competing service (D-051). Admission needed the rights review of D-093; published with the owner's confirmation that the Nebius terms allow it (D-114) |
| `OpenAssistant/oasst1` @ `fdf72ae0` | Apache-2.0 |
| `NousResearch/hermes-function-calling-v1` @ `dae3e1d2` | Apache-2.0 |

OpenAI API outputs are excluded (D-033). Replay sources and derivatives are excluded from the general-capability panels.

## Structure

One row per episode: `messages` (system, user, assistant with tool calls, tool replies), `tools`, `item_id`, `source`, `attribution`, `replay_mode`, `provenance`. Only assistant channels train (D-048). The Qwen bundle drops reasoning; the gpt-oss bundle keeps it on the analysis channel.

## Overlap with the evaluation data (disclosed)

For the gpt-oss final (D-102), the overlap check against this bundle found **8 flagged final items**; excluding their **5 whole worlds** removes **10 items** (two holdout-selection twins were not flagged). All are in the seven trained (eval-in) families; none in the held-out families, `general:dev` or `general:locked`. The check covered 216 of 790 trained research items at item level; the rest was checked on row text only, and 320 Dec-5 train items could not be regenerated, so overlap with them is unchecked. Dev panels have 8 affected items in 6 worlds. Verdict: `{{fact:oss.decontam.verdict}}`. The final split, dev, `fresh` and `general:locked` worlds are not part of this dataset.

## Limitations

Synthetic data from seven train leakage families; no real market data. "Verified" means the oracle passed. A model trained on it improved in-distribution and was adverse on held-out families in the gpt-oss final: do not describe it as a generalisation dataset. Teacher rows inherit provider terms.
