# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @0xharryriddle
- Branch of the public fork that holds the final code: work

## What changed and why

Tread-Quant trains on research-code trajectories checked against a local executable grader. `tread_quant/generate.py` builds the research tasks; `tread_quant/traces.py` filters the trajectories and bundles the supervised corpus with replay data.

## Result

No training result or selected checkpoint is recorded.

## How to reproduce

The manifest's training command is prepared for the supervised warm start, not a claim that it won. Stage its frozen corpus and pinned base in the Halo training image. `HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit.

```bash
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/sft-gpt-oss-20b-lora.yaml --out "${HALO_SCRATCH:?}/oss-retrain" --execute
```

On the submitted checkout, set `MODEL` to the staged official base or selected standalone model, `FINAL_DATA` to the frozen final bundle, `SEED` to the sampling seed and `SCORE_OUT` to a new scratch directory. Stage the engine and evaluator images before disconnecting.

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "${MODEL:?}" --eval-data "${FINAL_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine docker
```

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

`run.command` is withheld: the unmodified base commit has neither this scoring script nor the Tread environment. Scoring both models from submitted code does not establish that the same command runs on both code refs. No organizer-approved alternative or clean-node rehearsal is recorded.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @0xharryriddle, 2026-12-02
