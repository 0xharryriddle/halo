# Submission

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

The preregistered superiority claim is **not shown**: on the eval-out trap cohort the trained model passed 9/270 (3.3%) against 28/270 (10.4%) for the raw base and 25/270 (9.3%) for the prompted base (trained − raw −7.04 pp [−11.11, −2.96]). On the seven trained families the model improved (352/378 vs 85/378 over all items; 325/348 excluding detected overlap), which is in-distribution, not generalisation. General retention on `general:locked` is blocked (tools −18.75 pp [−31.25, −8.33], macro −3.65 pp [−7.29, 0.00]). Source: `primary_analysis.json` of the final matrix and decisions D-100 to D-103.

Seed disclosure (D-112): each eval request used the run's constant sampling seed for every item and turn (`eval_matrix.py` `eval_extra_body`); within a seed, many items of a family open with an identical first assistant turn (303–473 of 918 episodes per arm on the final, comparing text and tool calls with arguments), so items are not independent samples and the paired interval understates seed uncertainty. Per seed, eval-out trap passes were trained 9/0/0 vs raw 9/5/14 and prompted 7/6/12 (of 90). See D-112. A same-precision BF16 base, run afterwards as a secondary control on the eval-out traps only (D-113), scored 26/270 (per seed 7 / 6 / 13), close to the MXFP4 raw base, so the precision change does not explain the result.

## How to reproduce

The manifest's training command is the SFT recipe; the candidate is the final-epoch export locked before the final (D-101). The retrain requires B200/Blackwell: the release recipe pins `flash_attention_4`, and H100/H200 support no FA4; the H100 label in the manifest is the scoring hardware. The pinned base download is required: `retrain.py` resolves `openai/gpt-oss-20b` at `models--openai--gpt-oss-20b/snapshots/6cee5e81…` and refuses to launch without its full safetensors, not just the tokenizer and config. `HALO_SCRATCH` must be an existing directory outside the checkout; use a new output for every fit.

```bash
hf download 0xharryriddle/tread-quant-data --repo-type dataset --include "sft/*" --local-dir data/tread_quant/hub
hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee
python -m scripts.tread.retrain --track ft-gpt-oss --recipe tread_quant/configs/release/sft-gpt-oss-20b-v3b.yaml --out "${HALO_SCRATCH:?}/oss-retrain" --execute
```

Scoring on the submitted checkout:

```bash
bash scripts/tread/score_model.sh --track ft-gpt-oss --model "${MODEL:?}" --eval-data "${FINAL_DATA:?}" --seed "${SEED:?}" --out "${SCORE_OUT:?}" --offline --engine docker
```

The scorer accepts either a self-contained model directory or a Hugging Face cache snapshot; for a cache snapshot it mounts the selected `models--…` directory, so the snapshot's `../../blobs` links resolve without exposing other cached models.

## What it builds on

Halo, `OpenAssistant/oasst1` (Apache-2.0), hosted `openai/gpt-oss-120b` teacher outputs via Nebius Token Factory (Nebius terms).

## Limits

Held-out result adverse; retention blocked; the final's overlap check against the training bundle was partial (D-102) and "excluding detected overlap" is not "uncontaminated". `run.command` is the offline Docker scoring command shown above; it has not been rehearsed on a clean node, so `run.minutes` is empty (T66). The unmodified base commit has neither this scoring script nor the Tread environment, so the command runs on the submitted commit only; no organizer-approved alternative is recorded.

## Acknowledgment

- Rules read and accepted by: @0xharryriddle, 2026-12-02
