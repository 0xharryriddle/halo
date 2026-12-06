---
license: apache-2.0   # PENDING: confirm against the pinned base revision and the rights review in PACKAGING-TODO.md
base_model: openai/gpt-oss-20b
library_name: peft
tags: [tread-quant, halo-competition, ft-gpt-oss, quant-research, lora]
---

# Tread-Quant (gpt-oss-20b) — LoRA adapter

Fine-tune of `openai/gpt-oss-20b` with the Halo toolkit for the White Circle Halo Competition, track `ft-gpt-oss`. It writes `solution.py` for synthetic market-data research tasks and is meant to avoid look-ahead, timestamp misalignment, corporate-action, unpurged-fold and survivorship errors without "fixing" clean data.

Hub repo: `<HF_USER>/tread-quant-gpt-oss-20b` (PENDING: created and made public at submission).

## Intended use

Research use: studying whether executable-oracle post-training improves backtest hygiene of a small open model inside the Tread-Quant sandbox. Not for trading, investment advice, or any task outside synthetic market-data research code. No claim is made about real markets or other agent harnesses.

## Training

- Base: `openai/gpt-oss-20b` at the revision pinned in `tread_quant/RUNBOOK.md`.
- Stage 1, SFT: LoRA (r=32, alpha=64, LR 1e-4), recipe `tread_quant/configs/sft-gpt-oss-20b-lora.yaml`; Harmony chat template; reasoning on the analysis channel is trained (`--keep_reasoning`).
- Stage 2: offline GRPO (`tread_quant/configs/grpo-offline-gpt-oss-20b-lora.yaml`), reward = oracle pass/fail only. White Circle supervision is not used in the reward (D-091).
- Reported final checkpoint: PENDING. Which stage was promoted, and why, is recorded by the promotion gate decision at PENDING `<gate decision path, RUNBOOK §4>`.

### Training data

See the dataset card (`competition/cards/dataset-card.md`). Sources, with licenses:

| Source | License / terms |
|---|---|
| First-party scripted references and the student's own oracle-verified samples (`tread_quant/references.py`, `tread_quant/generate.py`) | Our own work; released with the repository |
| `OpenAssistant/oasst1` @ `fdf72ae0` (licensed replay; recipe floor 25%) | Apache-2.0 (`tread_quant/replay_sources.json`) |
| `NousResearch/hermes-function-calling-v1` @ `dae3e1d2` (licensed replay) | Apache-2.0 (`tread_quant/replay_sources.json`) |
| `openai/gpt-oss-120b` teacher traces via Nebius Token Factory, accepted (oracle reward 1) rows only | Nebius Token Factory Supplemental Terms; the customer owns Output, and Output may not be used to build a competing service (D-051). Included only if the rights review in D-093 admits them: PENDING |

## Evaluation

All numbers come from files; PENDING rows name the file that will fill them. Final `final`/`fresh` worlds and `general:locked` data are never used to select recipes.

| Measure | Value | Source |
|---|---|---|
| Base model, dev headroom: trap pass rate [M] | 0.161 (95% upper bound 0.342, 56 dev pairs) | `~/.cache/tq-modal-oh3-261206172833/headroom_decision.json` |
| Hosted teacher (gpt-oss-120b) gain over base, dev [M] | +27.98% (95% CI +22.02% to +33.63%, 56 pairs) | `~/.cache/tq-ops/screen3-gpt-oss/teacher/teacher_decision.json` |
| Trained vs raw base and prompted base, held-out eval-out traps (primary) | PENDING | `$HALO_SCRATCH/oss-final-matrix/primary_analysis.json` (`decision`, `primary.contrasts`) |
| Clean-twin change (over-correction check) | PENDING | same file, `secondary.clean_twin` |
| General capability retention | PENDING | RUNBOOK §5 retention summary |

## Limitations

- Synthetic worlds only; the oracle grades the behaviours its probes encode (contract, results, ledger, determinism, future perturbation, holdout touch, data sensitivity, claim). Passing it is not proof of sound research practice.
- Dev baselines are measured on one fixed set of dev panels with three sampling seeds; interval estimates assume independent connected dev lineages (see `headroom_decision.json`).
- Some episodes end on the output budget, turn cap or unparsed tool calls; they count as misses, exactly as in the oracle scoring.
- Teacher-derived rows carry the Nebius terms above; downstream users should read them before reuse.
- No result for the trained model exists until the PENDING rows above are filled.

## Reproduce

`competition/SUBMISSION.md` and `tread_quant/RUNBOOK.md` hold the exact commands. Banner: `tread/banners/out/ft-gpt-oss.html` (rendered from the same artifacts).
