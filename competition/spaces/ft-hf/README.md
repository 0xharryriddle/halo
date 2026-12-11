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

*Oracle-verified SFT passes 96/96 attempts on the development panel (base 0/96), blocks on retention (macro −13.54 pp), and was stopped at v4 before any sealed evaluation (D-100).*

Team lead: @0xharryriddle

<video src="release.mp4" poster="hero.png" controls playsinline width="100%"></video>

*Status cut, 20 s, no music; captions in `release.srt`.*

**Diagnostic entry, no final evaluation (D-100).** We fine-tuned `Qwen/Qwen3-4B-Instruct-2507` with LoRA on a 2408-row bundle (2278 train + 130 test rows; the fit used the train split) that holds 790 first-party reference trajectories that an executable oracle accepted, 178 accepted teacher rows from `gpt-oss-120b`, and 1440 licensed replay rows. The track stopped at v4 because retention on `general:dev` was blocked; the sealed final split was never opened for it. On the leave-family-out development proxy every Qwen arm, the base included, passed 0 trap episodes (D-111). We submit it to document the recipe, the data and the negative result, not as a scored model.

## Result in three lines

- **Final.** Not run (D-100). No held-out claim is made.
- **Development panel.** Trained 96/96, raw base 0/96, prompted base 0/96. Development data, not held-out.
- **Retention.** `block` on `general:dev`: macro −13.54 pp [−21.88, −5.21]; breached caps: python, math_knowledge, tools, macro.

## What the oracle checks

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded.

## The development panel

![On the development panel only: trained 96/96, bases 0/96; no held-out final was run.](figures/F6-dev-panel.png)

*On the development panel only: trained 96/96, bases 0/96; no held-out final was run.* Development warm-start panel, 1 locked seed (seed 1; 48 pairs = 96 attempts per arm; seeds 0 and 2 gave the same counts); hatched bars mark development data, not held-out data. The trained candidate is v4; the bases are the v3 raw and prompted runs. Source: the warm-start arm receipts (`qwen-warm-raw-base-v3`, `qwen-warm-prompted-base-v3`, `qwen-warm-trained-v4`, seed-0..2 results; 96/96 for each of the three seeds); the retention verdict is `phase3-decision.json`.

The development panel was used to choose the candidate, so it cannot measure generalisation. The base arms on it were reused from an earlier run at a different commit: tread_quant.gates pair-summary/warm-start NOT run: the v4 trained arm ran at commit edcd5733 while the reused v3 raw/prompted base arms ran at 35381856, and the pair-summary requires identical Modal execution contexts (gate_panels.py:208)

**The v2 pivot probe.** The rescue campaign did not train this track: it measured headroom first. `Qwen/Qwen3-14B` with thinking disabled scored **1/256 (0.4%)** pass@1 and **1/32** pass@8 on a 32-item mixed-family probe (100% tool use, 13% length-capped); with thinking enabled it scored **0.78%** pass@1 and **2/32** pass@8, with only **2/32 items mixed** across 8 samples. That is far below the preregistered 15% floor — too little pass/fail variation for a usable training signal — so no Qwen checkpoint was trained for v2 and this development result stands as the ft-hf submission (D-100, D-111). The 0/84 learnt-family probe belongs to the earlier Qwen3-4B arms (raw, prompted, v3b, v5), not to the submitted v4 candidate, which was never scored on it.

## Retention

![On general:dev, retention is blocked: macro fell 13.54 points and tools 16.67.](figures/F5-retention.png)

*On general:dev, retention is blocked: macro fell 13.54 points and tools 16.67.* Development data only. Change in pass rate on general:dev, candidate v4 minus base, in percentage points, per stratum, with 95% intervals. Breached caps: python, math_knowledge, tools, macro. Caps: no stratum loses more than 5.0 points; macro no more than 3.0. Source: evidence/qwen-v4/phase3-decision.json.

| Stratum | Items | Δ pp | 95% interval | Cap | Verdict |
|---|---|---|---|---|---|
| python | 24 | −8.33 pp | [−29.17, +12.50] | −5.00 pp | **breached** |
| instruction | 24 | −4.17 pp | [−16.67, +8.33] (bootstrap on only 3 discordant items) | −5.00 pp | within cap |
| math_knowledge | 24 | −25.00 pp | [−41.67, −8.33] | −5.00 pp | **breached** |
| tools | 24 | −16.67 pp | [−33.33, −4.17] (bootstrap on only 4 discordant items) | −5.00 pp | **breached** |
| macro | 96 | −13.54 pp | [−21.88, −5.21] | −3.00 pp | **breached** |

Intervals marked "Hoeffding fallback" are the conservative bound used when no item differs between the arms; a row marked with a few discordant items rests on a bootstrap over very few items.

Candidate minus base on `general:dev`, not `general:locked`.

## How it was trained

| | |
|---|---|
| Base | `Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f` |
| Method | LoRA SFT only, stopped at v4 (D-100) |
| LoRA | r=32, α=64 |
| Optimiser | LR 3e-05, 1 epoch, 570 steps |
| Data | 790 first-party references (`LicenseRef-Halo`), 178 teacher rows (Nebius Token Factory terms), 720 `oasst1` and 720 `hermes-function-calling-v1` replay rows (Apache-2.0) |
| Reward and gate | oracle pass/fail only; White Circle not used (D-091) |

## Limitations

1. No final evaluation was run. Nothing here is a held-out result.
2. Development-panel gains are not generalisation evidence; the panel chose the candidate.
3. Retention on `general:dev` is blocked on python, math_knowledge, tools, macro.
4. On the leave-family-out proxy, all Qwen arms passed 0 trap episodes (D-111).
5. Synthetic worlds only.

## How to reproduce

Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/ft-hf>. Checkpoint: <https://huggingface.co/0xharryriddle/tread-quant-qwen3-4b-sft-v4>. Data and receipts: <https://huggingface.co/datasets/0xharryriddle/tread-quant-data>.

## Third-party materials

Base model `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0); `oasst1` and `hermes-function-calling-v1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms). Halo code is under the Halo License.

## Platforms used

Only platforms declared in `partner_tracks` (`modal`, `nebius`) are counted. White Circle is not used (D-091). OpenRouter was not used for this track.

- **Modal** (what ran: SFT, export, development scoring and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). The workspace's per-app billing report covers both tracks and is not split by track (apps from the first receipt through the 2026-12-07T13:00:00 UTC hour): $123.14 across 98 apps: evaluation $57.12, grading sandboxes $37.79, replay $13.42, SFT $5.43, everything else $9.38.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, 178 in the Qwen bundle, are in the SFT data (D-093); why: an open teacher for verified trajectories). Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.
