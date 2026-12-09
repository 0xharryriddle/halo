# Submission

<!-- DRAFT in competition/drafts/. The owner copies it over competition/SUBMISSION.md. One page at most; state no number the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius, openrouter (approved in D-104; white-circle is not declared, D-091)
- Team lead: @0xharryriddle
- Branch of the public fork that holds the final code: work

## What changed and why

Tread-Quant post-trains on research-code trajectories checked by a confined executable oracle. `tread_quant/generate.py` builds trap-and-clean-twin research tasks; `tread_quant/traces.py` filters oracle-verified trajectories and bundles them with licensed replay for LoRA SFT.

## Result (adverse held-out result first)

The preregistered superiority claim is **not shown**: on the eval-out trap cohort the trained model passed {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}) against {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}) for the raw base and {{fact:oss.primary.prompted}} ({{fact:oss.primary.prompted.pct}}) for the prompted base (trained − raw {{fact:oss.primary.vs_raw}}). On the seven trained families the model improved ({{fact:oss.all.eval_in.trained}} vs {{fact:oss.all.eval_in.raw}} over all items; {{fact:oss.x.eval_in.trained}} excluding detected overlap), which is in-distribution, not generalisation. General retention on `general:locked` is blocked (tools {{fact:oss.general.tools}}, macro {{fact:oss.general.macro}}). Source: `primary_analysis.json` of the final matrix and decisions D-100 to D-103.

Seed disclosure (D-112): each eval request used the run's constant sampling seed for every item and turn (`eval_matrix.py` `eval_extra_body`); within a seed, many items of a family open with an identical first assistant turn (303–473 of 918 episodes per arm on the final, comparing text and tool calls with arguments), so items are not independent samples and the paired interval understates seed uncertainty. Per seed, eval-out trap passes were trained {{fact:oss.seed.trained}} vs raw {{fact:oss.seed.raw}} and prompted {{fact:oss.seed.prompted}} (of {{fact:oss.primary.items}}). See D-112. A same-precision BF16 base, run afterwards as a secondary control on the eval-out traps only (D-113), scored 26/270 (per seed 7 / 6 / 13), close to the MXFP4 raw base, so the precision change does not explain the result.

## How to reproduce

The manifest's training command is the SFT recipe; the candidate is the final-epoch export locked before the final (D-101). `HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "sft/*" --local-dir data/tread_quant/hub
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/sft-gpt-oss-20b-v3b.yaml --out "${HALO_SCRATCH:?}/oss-retrain" --execute
```

Scoring on the submitted checkout:

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "${MODEL:?}" --eval-data "${FINAL_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine docker
```

## What it builds on

Halo, `OpenAssistant/oasst1` (Apache-2.0), hosted `openai/gpt-oss-120b` teacher outputs via Nebius Token Factory (Nebius terms).

## Limits

Held-out result adverse; retention blocked; the final's overlap check against the training bundle was partial (D-102) and "excluding detected overlap" is not "uncontaminated". `run.command` is withheld: the unmodified base commit has neither this scoring script nor the Tread environment (T66); no organizer-approved alternative or clean-node rehearsal is recorded.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
