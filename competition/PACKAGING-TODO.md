# Packaging TODO (local drafts only: nothing is pushed, published, uploaded or posted)

Generated files come from templates plus final-run artifacts, so no number is typed by hand:

```bash
halo-private/.venv/bin/python scripts/tread/packaging_facts.py --ladder ~/.cache/tq-ops/drive/ladder/summary.json
```

It renders `competition/templates/*` into `competition/cards/`, `competition/spaces/<track>/README.md` and `competition/drafts/` (`SUBMISSION.<track>.md`, `submission.<track>.yaml`, a comment-preserving copy of the track's manifest). Re-run it when `ladder/summary.json` gains rows: `{{LADDER:<model>}}` rows are filled only from that file. `--facts` prints the fact table. Banners: `python3 tread/banners/render_banner.py` (reads the same artifacts) then screenshot `tread/banners/out/<track>.html`.

Reporting order, fixed by D-103: the adverse held-out result comes first (eval-out traps: trained 9/270 vs raw 28/270, prompted 25/270, `not_shown`), eval-in gains are labelled in-distribution, D-102 numbers are labelled "excluding detected overlap", the `general:locked` retention block is disclosed, and the Qwen track states "no final evaluation (D-100)".

## Placeholders still open

| Placeholder | Where | Fills from |
|---|---|---|
| Ladder rows | gpt-oss model card, gpt-oss Space | All six hosted rows and the three final arms are in the ladder `summary.json`; OpenRouter rows cover eval-out traps only, so eval-in and pooled cells print an em dash. Our arms print a 3-seed pooled row (primary basis) and a seed 0 row |
| `{{PENDING:HF repo id ...}}` (3 cards), `{{PENDING:effective license ...}}` and license front-matter comments | cards | Owner: HF repo names; license after the teacher-rights decision below |
| `{{PENDING:owner decision}}` (teacher rows publication) | cards | Owner decision on Nebius terms (D-051, D-093) |
| `{{PENDING:public repository link}}`, `{{PENDING:Nebius teacher-collection total ...}}` (Platforms used) | Spaces | Owner; Nebius teacher-collection spend has no settled ledger in the receipts. Modal, Nebius-ladder and OpenRouter figures render from `receipts/billing-by-app-2026-12-07.tsv`, `drive/oss-final/spend-by-app.txt` and the ladder summary |
| (none) | SUBMISSION drafts | `ft-hf` branch checked to hold the work (111 `tread_quant/` files, the Qwen recipe and `score_model.sh` at `b8b4e556`); `openrouter` declared per D-104 |

## partner_tracks recommendation

`["modal", "nebius", "openrouter"]` for ft-gpt-oss and `["modal", "nebius"]` for ft-hf (D-104: modal, nebius and openrouter approved; OpenRouter was used for two ladder rows and is stated in "Platforms used"). Do not declare `white-circle` (D-091: reward stays oracle-only) or `baseten`/`firecrawl`/`lovable` (not used in the final).

## Manifest fields the drafts leave empty (owner / later)

`run.command|config|hardware|minutes` (blocked on T66, no approved command for the base commit), `result.seed` (three seeds 0-2 are in `conditions`), `finetune.checkpoint|dataset|eval_data|post`, `partner.used|url|video`, `trajectories`, `builds_on`, `writeup`, `artifacts`, `agents`, `final_review` (`true` only in the last pushed commit). `finetune.recipe` still names the SFT recipe: the submitted candidate is the epoch-2 export locked in `oss-final/candidate-lock.json` (recipe sha256 recorded there); the manifest recipe is a path, so say so in `notes` if you keep it.

**Engine note (2026-12-10, T66).** `--engine docker` hard-fails on a host without a working Docker daemon; `--engine auto` on `gpt-oss` falls back to the image's Halo vLLM instead (`score_model.resolve_engine`, pinned by `test_gpt_oss_auto_falls_back_to_the_halo_vllm_when_the_daemon_is_dead`). Rehearse the exact submitted form on the judge image before freeze; if Docker is not guaranteed there, submit `--engine auto`.

The `ft-hf` draft is built from the `ft-hf` branch's manifest (`git show ft-hf:competition/submission.yaml`); the `ft-hf` branch must contain the work before a public push (earlier finding: the named branch can hold only the track-selection commit).

## Secret scan (trufflehog 3.100.1 at `~/.local/bin/trufflehog`)

`bash scripts/tread/scan_trajectories.sh DIR` (verified secrets only, exit 183 on a hit, exit 2 if the scanner is missing). Scanned with 0 verified secrets: `competition/`, `scripts/tread/`, `tread/banners/`, `tread/papers/`, and the evidence dirs `oss-final/{matrix,diag,general-locked,decontam}` and `tq-data/oss-final-data`. With unverified results included, the only hits are 3 `Circle` detector matches on a 40-hex git commit in `matrix/*/launch.json` (false positive). No agent-session `trajectories/` directory is staged anywhere, so none was scanned: scan it with the same script before it is archived or uploaded.

## Owner approvals needed

1. Push of `packaging-final` (and anything to the public fork); the `ft-hf` branch contents check.
2. Creating and publishing HF model repos (two adapters), the dataset repo, and two static Spaces; making them public.
3. Publishing teacher-derived rows (173 in the gpt-oss bundle, 178 in the Qwen bundle) under the Nebius terms, and the resulting license front matter.
4. X posts (`finetune.post`), demo video, and the writeup URL.
5. Declaring `openrouter` (if used) and confirming the partner list.
6. Replacing `competition/SUBMISSION.md` and `submission.yaml` with the drafts (parent owns them), and setting `final_review: true`.
7. Any trajectories upload (after scanning).

## Checks before any push

`bash tread/verify.sh`, `python3 tread/verify_vi.py --require-all`, `ruff format --check . && ruff check .` and the scoped tests (`tests/cpu/tread_quant/test_dashboard.py`, `test_packaging_facts.py`, `python3 -B tread/banners/test_render_banner.py`) in halo-private, the secret scan above, and a re-render so every number still matches the artifacts.

**Retrain note (2026-12-11, v2; supersedes the 2026-12-10 retrain and replay-producer notes).** `retrain.py` now replays an online-GRPO stage itself (detected by `environment_type`), so no offline-GRPO replay recipe or single-producer rollout corpus is needed. The v2 candidate ships `tread_quant/configs/release/grpo-online-gpt-oss-20b-v2-h1b.yaml`; `packaging_facts.py --v2` asserts it equals the run's pinned `runtime.yaml` outside the data paths and the launcher's network fields. The preview prints the vLLM server command and image to start first and the trainer command; `--execute` needs live servers and the Modal token, or `--sandbox-backend bubblewrap` without credentials (RUNBOOK, "Online-GRPO stage (v2)"). The earlier `trufflehog git file://$PWD --branch v2-rl --since-commit f4f0d4d0 --results=verified` result (0 verified, 0 unverified over 30 chunks) predates this note; rescan the merged branch before any push.

**v2 rendering (2026-12-11).** `python scripts/tread/packaging_facts.py --v2` adds the `v2.*` facts (from `<drive>/v2/fresh-binding/`, `candidate-lock-v2.json`, the locked stage's run directory, the dev gate the lock names and the P3 ablation scores) and renders the gpt-oss card, dataset card, Space and SUBMISSION draft from `competition/templates/v2/`; `submission_draft` writes the v2 manifest (fresh `run.command`, `run.hardware: "H200"`, fresh result and points, the v2 `finetune.*`, `generated_with: []`) and keeps `final_review: false` and `finetune.post: ""` for the owner. `run.minutes` stays empty: Phase 4 times the HF Jobs clients, not `run.command`.
