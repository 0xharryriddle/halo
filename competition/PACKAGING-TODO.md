# Packaging TODO (fill after training; no value below is a result)

Owner of `submission.yaml` / `SUBMISSION.md`: parent. This file lists what to fill and from which artifact. Keep both files in step (SUBMISSION.md states no number the manifest lacks).

## partner_tracks

Declare `["modal", "nebius"]`. Both were used and are disclosable in "Platforms used": Modal (dev headroom evals, SFT fit, offline GRPO for gpt-oss) and Nebius Token Factory (gpt-oss-120b teacher screen and collection, D-051/D-093). Spend per platform comes from `~/.cache/tq-ops/receipts/` and the launch spend ledgers.
- `openrouter`: add only if its credits land and are actually used; otherwise omit.
- `white-circle`: do NOT declare (D-091: reward stays oracle-only; calibration returned `block`).
- `baseten`, `firecrawl`, `lovable`: omit unless used and written up under "Platforms used" (an undisclosed platform does not count).

## submission.yaml fields (per track; `ft-hf` is a separate file on its branch with `track: "ft-hf"`, `extra.model: "Qwen/Qwen3-4B-Instruct-2507"`)

| Field | Fill with |
|---|---|
| `partner_tracks` | see above |
| `title`, `description` | one line + short summary, from the final decision-log entry |
| `run.command` / `run.config` / `run.hardware` / `run.minutes` | blocked on T66 (no organizer-approved run command for the base commit); leave `command` empty until answered |
| `result.metric` / `unit` | `research_correct`, pass rate on locked eval-out traps (`primary_analysis.json: endpoint, primary`) |
| `result.baseline` / `value` / `repeats` / `seed` / `points` | raw-base and trained arms from `$HALO_SCRATCH/{oss,qwen}-final-matrix/primary_analysis.json`; `repeats: 3` (seeds in the report) |
| `result.conditions` | sampling/eval contract from the matrix `eval-contract.yaml` |
| `finetune.checkpoint` | Hub repo of the adapter/merged model (`competition/cards/model-card-<track>.md`), public before cutoff |
| `finetune.recipe` | the promoted recipe (SFT or the GRPO config), not just the warm start |
| `finetune.command` | the command that produced the promoted checkpoint |
| `finetune.dataset` | Hub repo of the full dataset (`competition/cards/dataset-card.md`), public |
| `finetune.generated_with` | `["nebius: openai/gpt-oss-120b"]` only if teacher rows are in the final bundle (D-093 rights review); `[]` otherwise |
| `finetune.eval_data` | location of the frozen final bundle |
| `finetune.post` | X post URL (owner posts; never automated) |
| `partner.used` / `url` / `video` | what ran on Modal/Nebius; Space URL; demo video if any |
| `trajectories` | HF repo or `trajectories.tar.gz` (<10 MB). Scan first: `bash scripts/tread/scan_trajectories.sh trajectories/` (requires `trufflehog`, not installed on this host) |
| `builds_on` | Halo; replay datasets; nothing else unless reused |
| `writeup` | public Space URL (`competition/spaces/<track>/`), required with `final_review: true` |
| `artifacts`, `agents` | logs/receipts paths; coding agents used |
| `notes`, `limitations` | mirror the model card limitations; disclose D-085 custody items and operating deviations |
| `final_review` | `true` only in the last pushed commit |

## SUBMISSION.md fields
`Best-use tracks` (same as partner_tracks), `What changed and why`, `Result` (replace "No training result..." only from `primary_analysis.json`), `What it builds on`, and `Limits` (keep the T66 note until resolved).

## HF artifacts (public before the cutoff; push nothing after)
1. Model repos from `competition/cards/model-card-*.md` (replace `<HF_USER>`, license front matter after the rights review).
2. Dataset repo from `competition/cards/dataset-card.md`: fill composition counts from `row_audit` output; confirm the Nebius-terms decision (D-051/D-093) before publishing teacher rows.
3. Spaces: `competition/spaces/<track>/` (static). Build the banner into each Space, linking sources to the public repo:
   `python3 tread/banners/render_banner.py <track> --link-base <public-repo-blob-url> --output-dir /tmp/b && cp /tmp/b/<track>.html halo-private/competition/spaces/<track>/index.html`
   Render with `halo-private/.venv/bin/python` once the final matrix exists so `primary_analysis.json` is validated by the dashboard collector. Optional dashboard snapshot: `python -m tread_quant.dashboard --config competition/dashboards/<track>.json --export <path>.html` (config skips run directories that do not exist yet; set `HALO_SCRATCH`).
4. Fill every PENDING in the Space README, then check "Platforms used" matches `partner_tracks`.

## Checks before push
`bash tread/verify.sh`, `python3 tread/verify_vi.py --require-all` (tread docs), `ruff format --check . && ruff check .` in halo-private, scan trajectories, confirm HF repos public and `final_review: true` commit is the branch tip named in SUBMISSION.md.
