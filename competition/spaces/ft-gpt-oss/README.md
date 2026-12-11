---
title: Tread-Quant (gpt-oss-20b)
emoji: 📈
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
---

# Tread-Quant on gpt-oss-20b: strong on the families it trained on, worse on the three it had not seen

*Oracle-verified SFT raised in-distribution passes from 24.1% to 93.4%, and lowered held-out trap passes from 10.4% to 3.3% (preregistered; −7.04 pp [−11.11, −2.96]).*

Team lead: @0xharryriddle

<video src="release.mp4" poster="hero.png" controls playsinline width="100%"></video>

*Release film, 75 s, no music; captions in `release.srt`. Every number on screen is read from the published receipts.*

We fine-tuned `openai/gpt-oss-20b` with LoRA on 1602 rows: 790 first-party reference trajectories that an executable oracle accepted, 173 accepted teacher rows from `gpt-oss-120b`, and 639 licensed replay rows (replay rows are not oracle-verified). On the preregistered held-out cohort the trained model passed 9/270 trap episodes; the raw base passed 28/270 and the methodology-prompted base 25/270. The preregistered decision is `not_shown`. General-capability retention on `general:locked` is blocked.

![On families it had not seen, the trained model passed 3.3% of trap episodes; the raw base passed 10.4%.](figures/F1-heldout.png)

*On families it had not seen, the trained model passed 3.3% of trap episodes; the raw base passed 10.4%.* Held-out eval-out traps (three families the model was not trained on), n = 270 episodes per arm (90 items x 3 seeds). Dots are pass rates; bars are Wilson 95% intervals that treat episodes as independent, so they understate uncertainty. The bracket is the preregistered stratified cluster percentile interval for trained minus raw base (−7.04 pp [−11.11, −2.96]; decision: not shown). The BF16 base row is the precision control. Sources: evidence/matrix/primary_analysis.json, evidence/bf16-control.json.

## Result in four lines

- **Held-out.** Trained 9/270 (3.3%) against raw base 28/270 (10.4%) and prompted base 25/270 (9.3%). Trained minus raw −7.04 pp [−11.11, −2.96]; trained minus prompted −5.93 pp [−9.63, −2.59].
- **In-distribution.** On the seven families it trained on, excluding detected overlap, trained 325/348 (93.4%) against 84/348 raw. These families were in the training data; this is not generalisation.
- **Retention.** `block`: tools −18.75 pp [−31.25, −8.33], macro −3.65 pp [−7.29, 0.00] against caps of −5.00 pp and −3.00 pp.
- **Overlap.** 8 final items are flagged as overlapping the training bundle; excluding their 5 whole worlds removes 10 items from the secondary numbers (D-102). "Excluding detected overlap" is not "uncontaminated".

## What the oracle checks

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded. The three held-out families are purged cross-validation, corporate actions and timestamp alignment; no row from them was trained on.

## The held-out result

| Eval-out trap passes, of 90 per family | Trained | Raw base | Prompted base |
|---|---|---|---|
| All three families | **9/270** | 28/270 | 25/270 |
| purged-cross-validation | 8 | 24 | 18 |
| corporate-actions | 1 | 4 | 7 |
| timestamp-alignment | 0 | 0 | 0 |

The trained model lost on two families and tied at zero on the third. Over item-seed pairs against the raw base: 7 wins, 26 losses.

## In-distribution is not the story

![The same model passes 93.4% of items from families it trained on and 3.3% of items from families it did not.](figures/F2-in-vs-held-out.png)

*The same model passes 93.4% of items from families it trained on and 3.3% of items from families it did not.* In-distribution: 348 episodes from the seven trained families, excluding 10 items with detected train/eval overlap (D-102). Held-out: 270 eval-out trap episodes (90 items x 3 seeds). Dots are pass rates; no interval is drawn here (see F1). Sources: evidence/secondary_excluding_detected_overlap.json, evidence/matrix/primary_analysis.json.

The overlap check covered 216 of 790 trained research items at item level; the rest were checked by row text only, and 320 train items could not be regenerated. The in-distribution gain therefore mixes learned skill with possible memorisation, and we do not claim it as a result.

## Is it noise or precision?

![BF16 precision does not explain the drop (26/270 for the BF16 base vs 28/270 for the raw base), but the trained passes per seed are 9, 0, 0 of 90.](figures/F3-seeds-precision.png)

*BF16 precision does not explain the drop (26/270 for the BF16 base vs 28/270 for the raw base), but the trained passes per seed are 9, 0, 0 of 90.* Pass counts of the 90 held-out eval-out traps for each of seeds 0, 1 and 2; pooled counts are the sum over seeds (n = 270 episodes). The BF16 base is the unquantised base model, run as a precision control. Seeds are not independent draws of the items: items within a seed share the sampling seed (D-112). Sources: evidence/bf16-control.json, evidence/seed-check.json.

**Precision.** The trained export is BF16 while the base arms serve the official MXFP4 checkpoint. A same-precision BF16 base, run afterwards as a secondary control on the eval-out traps only (D-113), passed 26/270 (9.6%; per seed 7/6/13). Precision does not explain the drop.

**Seeds (D-112).** Each eval request used the run's constant sampling seed for every item and turn. Within a seed, many items of a family open with an identical whole first assistant turn (303–473 of 918 episodes per arm, comparing text and tool calls with arguments), so items are not independent samples and the paired interval understates seed uncertainty. Per seed the trained model passed 9/0/0, the raw base 9/5/14 and the prompted base 7/6/12 (of 90).

## Can the oracle be passed?

![The oracle is passable: two hosted frontier models pass 90 and 79 of the same 90 traps.](figures/F4-ladder.png)

*The oracle is passable: two hosted frontier models pass 90 and 79 of the same 90 traps.* Pass rate on the 90 held-out eval-out traps. Hosted rows ran seed 0 only with their own chat template; our rows pool 3 seeds (270 episodes). Not a controlled comparison. Whiskers are Wilson 95% intervals. Sources: evidence/ladder/summary.json, evidence/bf16-control.json.

| Model | Eval-out traps<br><sub>90 items; our arms 3 seeds pooled</sub> | Eval-in, excl. overlap | Pooled, excl. overlap | Setting |
|---|---|---|---|---|
| openai/gpt-6.2-sol | **100.0% (90/90)**<br><sub>Wilson 95.9–100.0</sub> | — | **100.0% (90/90)**¹<br><sub>Wilson 95.9–100.0</sub> | hosted, seed 0 |
| anthropic/claude-sonnet-5.5 | <u>87.8% (79/90)</u><br><sub>Wilson 79.4–93.0</sub> | — | <u>87.8% (79/90)</u>¹<br><sub>Wilson 79.4–93.0</sub> | hosted, seed 0 |
| openai/gpt-oss-120b | 25.6% (23/90)<br><sub>Wilson 17.7–35.4</sub> | **54.3% (63/116)**<br><sub>Wilson 45.3–63.1</sub> | 36.5% (108/296)<br><sub>Wilson 31.2–42.1</sub> | hosted, seed 0 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 17.8% (16/90)<br><sub>Wilson 11.2–26.9</sub> | 19.0% (22/116)<br><sub>Wilson 12.9–27.0</sub> | 16.2% (48/296)<br><sub>Wilson 12.5–20.8</sub> | hosted, seed 0 |
| gpt-oss-20b raw base | 10.4% (28/270)<br><sub>Wilson 7.3–14.6</sub> | <u>24.1% (84/348)</u><br><sub>Wilson 19.9–28.9</sub> | 17.3% (154/888)<br><sub>Wilson 15.0–20.0</sub> | MXFP4, 3 seeds |
| gpt-oss-20b BF16 base (control) | 9.6% (26/270)<br><sub>Wilson 6.7–13.7</sub> | — | — | BF16, 3 seeds, eval-out traps only |
| gpt-oss-20b prompted base | 9.3% (25/270)<br><sub>Wilson 6.4–13.3</sub> | 19.8% (69/348)<br><sub>Wilson 16.0–24.3</sub> | 14.1% (125/888)<br><sub>Wilson 11.9–16.5</sub> | MXFP4 + methodology prompt, 3 seeds |
| ■ **gpt-oss-20b trained (SFT)** | 3.3% (9/270)<br><sub>Wilson 1.8–6.2</sub> | 93.4% (325/348)²<br><sub>Wilson 90.3–95.6</sub> | 40.3% (358/888)²<br><sub>Wilson 37.1–43.6</sub> | final-epoch LoRA export, 3 seeds |

¹ Hosted rows ran only the 90 eval-out traps, so "pooled" equals eval-out for them. ² Trained on these families; shown but not ranked. Bold marks the best value in a column over all rows and underline the second; ■ marks our candidate. Hosted endpoints use their own chat templates and tool-call parsing, so rows are not a controlled comparison. Sampling: temperature 1, top_p 1, at most 2560 tokens per turn. Source: `evidence/ladder/summary.json` (sha256 `216fcea7…`).

## General-capability retention

![Retention is blocked: tool use fell 18.75 points and the macro average 3.65.](figures/F5-retention.png)

*Retention is blocked: tool use fell 18.75 points and the macro average 3.65.* Change in pass rate on general:locked, candidate minus BF16 base, in percentage points, per stratum (n = 48 items each, macro n = 192); 95% intervals from the paired comparison. Breached caps: tools, macro. Two caps: no stratum may lose more than 5.0 points and the macro average no more than 3.0. Source: evidence/general-locked/general_summary.json.

| Stratum | Items | Δ pp | 95% interval | Cap | Verdict |
|---|---|---|---|---|---|
| python | 48 | +0.00 pp | [−6.25, +6.25] (bootstrap on only 2 discordant items) | −5.00 pp | within cap |
| instruction | 48 | +4.17 pp | [−4.17, +12.50] (bootstrap on only 4 discordant items) | −5.00 pp | within cap |
| math_knowledge | 48 | +0.00 pp | [−39.21, +39.21] (Hoeffding fallback: no item differs, so the percentile bootstrap degenerates) | −5.00 pp | within cap |
| tools | 48 | −18.75 pp | [−31.25, −8.33] | −5.00 pp | **breached** |
| macro | 192 | −3.65 pp | [−7.29, 0.00] | −3.00 pp | **breached** |

Intervals marked "Hoeffding fallback" are the conservative Hoeffding bound used when no item differs between the arms (the percentile bootstrap degenerates): that stratum shows no measured change, and its width is not evidence of safety. Rows marked with a few discordant items rest on a bootstrap over very few items.

Candidate minus the BF16 base on `general:locked`. The candidate also had 2 protocol failures (`repair-129`, `ifeval-3081`).

## v2: the preregistered online-RL attempt, and why it was not shipped

After the final was sealed we ran a preregistered v2 campaign from the **BF16 base**, not from this SFT export, with the gate fixed before any spend. H1b trained on the mixed-prompt curriculum on `data/tread_quant/train.jsonl`; the 285-item / 60-mixed clean scope (D-126) was prepared for a Phase 3 that the gate did not reach. Dev-warm was scored with three samples per item at one run seed (0), so the 48 registered items give 144 episodes per arm; LFO-28 used eight samples per item at the same run seed. The first run trained 22 of 25 steps (train reward 0.355 in steps 1–8, about 0.45 in 17–22; importance-sampling ratio about 1.0) and its checkpoints were lost to a storage-quota I/O fault (C-124); the run was repeated adapter-only and checkpoint 12 was scored.

| Condition | Panel | Result | Gate |
|---|---|---|---|
| Dev-warm traps | 48 registered items × 3 samples (run seed 0) = 144 episodes per arm | 46/144 vs 31/144, **+10.42 pp [0.69, 20.83]** | pass |
| Same condition, clean scope | 46 items after the four colliding rows (D-126) | +10.14 pp [0.00, 20.29] | lower bound not above zero |
| Learnt-family out-of-sample (LFO-28) | 224 scheduled episodes per arm (184 completed, 25/28 items); 40 timeout slots counted as failures | 28/224 vs 31/224, **−1.34 pp** | fail |
| General:dev retention | 96 items | +3.12 pp | pass |

The gate is conjunctive by construction, so the campaign stopped at PIVOT rather than buying a fourth measurement (D-125, D-130). No v2 checkpoint is submitted; the sealed v1 candidate stands as the final. The dev-warm condition passes on the registered panel (+10.4 pp), but the clean-scope sensitivity (+10.14 pp [0.00, 20.29]) does not clear a positive lower bound. **Transfer is not demonstrated either way**: on the items both arms completed, the LFO difference is +2.0 pp [−3.0, +7.5]; counting the 40 candidate timeout slots as failures gives the binding −1.34 pp and PIVOT. The registered 48-item panel is reported, with the 46-item clean scope alongside it.

A rehearsal fresh split (throwaway salt, never scored) produced the registered 153 pairs / 306 items, and the binding check stopped on 12 exact duplicates (6 reference-exact, 6 varying-prompt-exact, all survivorship) instead of filtering them silently (D-128/D-129). The submission therefore reports no fresh number; the sealed final matrix remains the only held-out result.

## How it was trained

| | |
|---|---|
| Base | `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Method | LoRA SFT only; no GRPO stage in this candidate |
| LoRA | r=32, α=64 |
| Optimiser | LR 3e-05, 2 epochs, 758 steps |
| Hardware | SFT retrain needs B200/Blackwell: the recipe pins `flash_attention_4`, and H100/H200 have no FA4; scoring was measured on H100 |
| Data | 790 first-party references (`LicenseRef-Halo`), 173 teacher rows (Nebius Token Factory terms), 639 `oasst1` replay rows (Apache-2.0) |
| Candidate | final-epoch export, adapter sha256 `f09f8c49…`, locked before the final was opened (D-101) |
| Reward and gate | oracle pass/fail only; White Circle not used (D-091) |

## Evaluation settings

| | |
|---|---|
| Split | final, sha256 `16ae667a…`; preregistration `bc61f2d0…` |
| Cohort | 90 eval-out trap items × 3 seeds |
| Sampling | temperature 1, top_p 1, top_k -1 |
| Budgets | 2560 tokens per turn, 9216 per episode |
| Interval | stratified cluster percentile bootstrap, 10,000 draws |
| End reasons, final answer per seed | trained 232/221/220, raw 91/93/121, prompted 86/86/93 (of 306) |

![The trained model ends 73.3% of episodes with a final answer; the raw base ends 33.2% and runs into the turn cap or the output budget in the rest.](figures/F7-end-reasons.png)

*The trained model ends 73.3% of episodes with a final answer; the raw base ends 33.2% and runs into the turn cap or the output budget in the rest.* End reason of every episode on all 306 final items, one bar per arm and seed; counts are printed in the segments. Final answer: trained (sft) 673/918, raw base 305/918, prompted base 265/918 episodes across 3 seeds. A final answer does not show the data was read (see evidence/diag/funnels.md). Source: evidence/matrix/primary_analysis.json.

## Limitations

1. Held-out generalisation is negative. Do not extrapolate the in-distribution numbers.
2. The overlap check was partial: 216 of 790 trained research items at item level.
3. Retention caps were breached (tools, macro), with 2 candidate protocol failures.
4. All seeds of a run shared one sampling seed per request, so the paired interval understates seed uncertainty (D-112).
5. Hosted ladder rows are seed 0 only and not a controlled comparison.
6. Synthetic worlds only. The oracle grades the encoded behaviours, not research quality in general.

## Open questions

- Why does the trained model submit without reading the data? On the eval-out traps, 257 of 270 trained episodes read no data file (mean read or list calls 0.05, against 2.43 for the raw base).
- Is the leak rate zero? The dashboard's leak rate counts witnessed look-ahead only among numeric-pass episodes: 0/403 trained, 0/163 raw, 0/130 prompted. Over every episode whose script the oracle reran, it witnessed look-ahead in 6 of 647 trained episodes (0.93%), 1 of 221 raw-base and 1 of 182 prompted-base episodes (counted from the final matrix's per-episode verdicts).
- Would an RL stage that rewards reading the data fix it? A later GRPO round on a leave-family-out proxy did not pass its rule (D-111); it is not part of this candidate.

## How to reproduce

Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/work>. Checkpoint: <https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-sft-v3b>. Data, evaluation prompts, receipts: <https://huggingface.co/datasets/0xharryriddle/tread-quant-data>.

## Third-party materials

Base model `openai/gpt-oss-20b` (Apache-2.0); `oasst1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card). Reference-ladder models (Nebius, OpenRouter) were scored only; their outputs are not training data. Halo code is under the Halo License.

## Platforms used

Only platforms declared in `partner_tracks` (`modal`, `nebius`, `openrouter`; D-104) are counted. White Circle is not used (D-091).

- **Modal** (what ran: SFT, export, scoring of every arm, general-capability scoring, replay, and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). Per-app billing report of the workspace (both tracks; apps from the first receipt through the 2026-12-07T13:00:00 UTC hour): $123.14 across 98 apps: evaluation $57.12, grading sandboxes $37.79, replay $13.42, SFT $5.43, everything else $9.38. The final matrix and `general:locked` came afterwards: $15.61 by app; workspace metered total at that point $161.07. Grading sandboxes of the ladder rows added $2.86 of metered spend.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, 173 in this bundle, are in the SFT data (D-093); two reference-ladder rows, `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`, seed 0; why: an open teacher and an open-model reference). Ladder spend is the proxy estimate (tokens × list price): $1.82 and $3.92. Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.
- **OpenRouter** (what ran: two frontier reference-ladder rows, `openai/gpt-6.2-sol` and `anthropic/claude-sonnet-5.5`, 90 eval-out traps, seed 0; why: a frontier ceiling for the same oracle). Actual key usage for these rows: $4.74 (key total $5.456 minus $0.713 before the final rows); the per-row proxy estimates, $3.31 and $3.22, overestimate it.
