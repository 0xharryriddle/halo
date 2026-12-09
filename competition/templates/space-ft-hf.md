---
title: Tread-Quant (Qwen3-4B)
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# Tread-Quant on Qwen3-4B-Instruct-2507: a development result; no held-out final was run

*Oracle-verified SFT passes {{fact:qwen.dev.trained}} attempts on the development panel (base {{fact:qwen.dev.raw}}), blocks on retention (macro {{fact:qwen.general.macro.pp}}), and was stopped at v4 before any sealed evaluation (D-100).*

Team lead: @0xharryriddle

<video src="release.mp4" poster="hero.png" controls playsinline width="100%"></video>

*Status cut, 20 s, no music; captions in `release.srt`.*

**Diagnostic entry, no final evaluation (D-100).** We fine-tuned `Qwen/Qwen3-4B-Instruct-2507` with LoRA on a {{fact:qwen.bundle.rows}}-row bundle ({{fact:qwen.bundle.train}} train + {{fact:qwen.bundle.test}} test rows; the fit used the train split) that holds {{fact:qwen.bundle.first_party}} first-party reference trajectories that an executable oracle accepted, {{fact:qwen.bundle.teacher}} accepted teacher rows from `gpt-oss-120b`, and {{fact:qwen.bundle.replay}} licensed replay rows. The track stopped at v4 because retention on `general:dev` was blocked; the sealed final split was never opened for it. On the leave-family-out development proxy every Qwen arm, the base included, passed 0 trap episodes (D-111). We submit it to document the recipe, the data and the negative result, not as a scored model.

## Result in three lines

- **Final.** Not run (D-100). No held-out claim is made.
- **Development panel.** Trained {{fact:qwen.dev.trained}}, raw base {{fact:qwen.dev.raw}}, prompted base {{fact:qwen.dev.prompted}}. Development data, not held-out.
- **Retention.** `{{fact:qwen.general.verdict}}` on `general:dev`: macro {{fact:qwen.general.macro}}; breached caps: {{fact:qwen.general.breached}}.

## What the oracle checks

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded.

## The development panel

![{{fact:fig.F6.title}}](figures/F6-dev-panel.png)

*{{fact:fig.F6.title}}* {{fact:fig.F6.body}}

The development panel was used to choose the candidate, so it cannot measure generalisation. The base arms on it were reused from an earlier run at a different commit: {{fact:qwen.evidence_gap}}

## Retention

![{{fact:fig.F5.title}}](figures/F5-retention.png)

*{{fact:fig.F5.title}}* {{fact:fig.F5.body}}

| Stratum | Items | Δ pp | 95% interval | Cap | Verdict |
|---|---|---|---|---|---|
{{fact:qwen.general.row.python}}
{{fact:qwen.general.row.instruction}}
{{fact:qwen.general.row.math_knowledge}}
{{fact:qwen.general.row.tools}}
{{fact:qwen.general.row.macro}}

Intervals marked "Hoeffding fallback" are the conservative bound used when no item differs between the arms; a row marked with a few discordant items rests on a bootstrap over very few items.

Candidate minus base on `general:dev`, not `general:locked`.

## How it was trained

| | |
|---|---|
| Base | `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f` |
| Method | LoRA SFT only, stopped at v4 (D-100) |
| LoRA | r={{fact:qwen.train.rank}}, α={{fact:qwen.train.alpha}} |
| Optimiser | LR {{fact:qwen.train.lr}}, {{fact:qwen.train.epochs}} epoch, {{fact:qwen.train.steps}} steps |
| Data | {{fact:qwen.bundle.first_party}} first-party references (`LicenseRef-Halo`), {{fact:qwen.bundle.teacher}} teacher rows (Nebius Token Factory terms), {{fact:qwen.bundle.replay.oasst1}} `oasst1` and {{fact:qwen.bundle.replay.hermes}} `hermes-function-calling-v1` replay rows (Apache-2.0) |
| Reward and gate | oracle pass/fail only; White Circle not used (D-091) |

## Limitations

1. No final evaluation was run. Nothing here is a held-out result.
2. Development-panel gains are not generalisation evidence; the panel chose the candidate.
3. Retention on `general:dev` is blocked on {{fact:qwen.general.breached}}.
4. On the leave-family-out proxy, all Qwen arms passed 0 trap episodes (D-111).
5. Synthetic worlds only.

## How to reproduce

Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/ft-hf>. Checkpoint: <https://huggingface.co/0xharryriddle/tread-quant-qwen3-4b-sft-v4>. Data and receipts: <https://huggingface.co/datasets/0xharryriddle/tread-quant-data>.

## Third-party materials

Base model `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0); `oasst1` and `hermes-function-calling-v1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms). Halo code is under the Halo License.

## Platforms used

Only platforms declared in `partner_tracks` (`modal`, `nebius`) are counted. White Circle is not used (D-091). OpenRouter was not used for this track.

- **Modal** (what ran: SFT, export, development scoring and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). The workspace's per-app billing report covers both tracks and is not split by track (apps from the first receipt through the {{fact:modal.bill.through}} UTC hour): {{fact:modal.bill.total}} across {{fact:modal.bill.apps}} apps: evaluation {{fact:modal.bill.eval}}, grading sandboxes {{fact:modal.bill.sandbox}}, replay {{fact:modal.bill.replay}}, SFT {{fact:modal.bill.sft}}, everything else {{fact:modal.bill.rest}}.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, {{fact:qwen.bundle.teacher}} in the Qwen bundle, are in the SFT data (D-093); why: an open teacher for verified trajectories). Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.
