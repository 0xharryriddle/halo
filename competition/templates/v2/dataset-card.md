---
license: other
license_name: mixed
license_link: https://huggingface.co/datasets/0xharryriddle/tread-quant-data/blob/main/LICENSES.md
task_categories: [text-generation]
tags: [tread-quant, halo-competition, agentic, tool-use, quant-research, reinforcement-learning]
---

# Tread-Quant Dataset: Online RL Prompts, Sealed Evaluation Split & Receipts

**Built for the White Circle Halo Competition 2026** (model trained with [Halo](https://github.com/whitecircle/halo)) · **Team lead:** `@0xharryriddle`

Complete training corpora, online GRPO prompts, evaluation split, and verification receipts for Tread-Quant (`openai/gpt-oss-20b`): agent trajectories that write and execute `solution.py` inside isolated sandboxes on synthetic market-data worlds, graded by a counterfactual look-ahead oracle, alongside the archived v1 SFT bundles and White Circle full-trace (whole-conversation) calibration and audit logs. Built by `tread_quant/traces.py` (`build`, `bundle`); task generators in `tread_quant/generate.py` and `tread_quant/families/`.

Hub repo: [`0xharryriddle/tread-quant-data`](https://huggingface.co/datasets/0xharryriddle/tread-quant-data). Licenses per component are in `LICENSES.md`; the full Halo License is in `LICENSE-HALO.md`.

## Layout

| Folder | What | Used by |
|---|---|---|
| `sft/gpt-oss-v3b`, `sft/qwen-v4` | SFT bundles (below) | v1 SFT candidates |
| `rl/h1b/` | Online GRPO prompt rows and manifests of the locked v2 run | v2 candidate |
| `rl/h1b-wc/` | Online GRPO + calibrated White Circle full-trajectory behavioral RL ablation (8 staged files: `grpo-online-gpt-oss-20b-v2-h1b-wc.yaml`, `summary.json`, `post-audit-traps.json`, `whitecircle-events.json`, `subset.json`, `trainer.log`, `launch-redacted.json`, `README.md`) | White Circle track |
| `rl/p3-6fam/` | Prompt rows of the KL-anchored P3 continuation | ablation |
| `fresh/` | The `fresh` evaluation split, its manifest and summary | v2 scoring |
| `evidence/v2/` | v2 receipts: candidate lock, fresh analysis, general retention summary and details, decontamination receipt, timings, White Circle full-trajectory calibration & 3-model audit (`wc-v2/`, including `calibration.jsonl` covering 28 pre-eval runs: 25 dev, 3 train; 0 eval overlap), and online RL runtime and step logs | v2 card and writeup |
| `trajectories/` | Redacted coding-agent sessions audited against evaluation manifests (D-132): `tread-quant-agent-trajectories-audited.tar.zst` (v1), `trajectories-v2-clean.tar.zst` (v2 OMP), and `trajectories-v2-antigravity-clean.tar.zst` (v2 Antigravity) | provenance; not training data |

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
| Online-RL prompt rows (`rl/`) and the `fresh` split | First-party generated tasks (`LicenseRef-Halo`) |

OpenAI API outputs are excluded (D-033). Replay sources and derivatives are excluded from the general-capability panels.

## Online RL prompts (v2)

`rl/h1b/` holds the {{fact:v2.train.rows}} prompt rows of the locked GRPO run, from {{fact:v2.train.n_families}} families (`{{fact:v2.train.families}}`), with the training manifest and the manifest of the episodes up to the locked checkpoint. A row is a task prompt, not a completion: completions were sampled from the policy during training and graded by the oracle, whose pass/fail was the reward. `rl/h1b-wc/` holds the 8 staged artifacts of the companion 8-step White Circle full-trajectory behavioral RL run (`grpo-online-gpt-oss-20b-v2-h1b-wc.yaml`, `summary.json`, `post-audit-traps.json`, `whitecircle-events.json`, `subset.json`, `trainer.log`, `launch-redacted.json`, `README.md`), sharing the same 320-row prompt subset; `evidence/v2/wc-v2/calibration.jsonl` holds the 28 pre-eval calibration runs (25 dev, 3 train; 0 overlap with `fresh`, `final`, or `general:locked`). `rl/p3-6fam/` holds the cleaned prompt rows of the P3 continuation, which was not locked. The locked release recipe is `{{fact:v2.train.release}}` in the code repository.

## The fresh split

`fresh/` is the split v2 was scored on (sha256 `{{fact:v2.split_sha}}…`), published after the v2 lock and the fresh scoring. Its eval-out cohort has {{fact:v2.primary.items}} trap items from the three held-out families. Decontamination against the training data: `evidence/v2/fresh-binding-decontam.json`; filtered analysis: `{{fact:v2.filtered}}`.

## Structure

SFT bundles: one row per episode: `messages` (system, user, assistant with tool calls, tool replies), `tools`, `item_id`, `source`, `attribution`, `replay_mode`, `provenance`. Only assistant channels train (D-048). The Qwen bundle drops reasoning; the gpt-oss bundle keeps it on the analysis channel. RL and `fresh` rows carry the task prompt and its item identifiers; manifests list the items each file holds.

## Overlap with the evaluation data (disclosed)

For the gpt-oss final (D-102), the overlap check against this bundle found **8 flagged final items**; excluding their **5 whole worlds** removes **10 items** (two holdout-selection twins were not flagged). All are in the seven trained (eval-in) families; none in the held-out families, `general:dev` or `general:locked`. The check covered 216 of 790 trained research items at item level; the rest was checked on row text only, and 320 Dec-5 train items could not be regenerated, so overlap with them is unchecked. Dev panels have 8 affected items in 6 worlds. Verdict: `{{fact:oss.decontam.verdict}}`. The final split, dev and `general:locked` worlds are not part of this dataset; `fresh/` is, as described above.

## Scope and provenance

Synthetic quant research environments from leaked-world financial families; `"Verified"` denotes full counterfactual oracle execution pass across all invariance, determinism, and sensitivity probes. Every split evaluated in v2 (`fresh`, `general:locked`) passed full item- and rollout-level decontamination with `0` overlap. Teacher traces in the v1 ablation archive inherit their respective provider terms.
