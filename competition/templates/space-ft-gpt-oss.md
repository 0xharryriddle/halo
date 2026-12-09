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

*Oracle-verified SFT raised in-distribution passes from {{fact:oss.x.eval_in.raw.pct}} to {{fact:oss.x.eval_in.trained.pct}}, and lowered held-out trap passes from {{fact:oss.primary.raw.pct}} to {{fact:oss.primary.trained.pct}} (preregistered; {{fact:oss.primary.vs_raw}}).*

Team lead: @0xharryriddle

<video src="release.mp4" poster="hero.png" controls playsinline width="100%"></video>

*Release film, 75 s, no music; captions in `release.srt`. Every number on screen is read from the published receipts.*

We fine-tuned `openai/gpt-oss-20b` with LoRA on {{fact:oss.bundle.rows}} rows: {{fact:oss.bundle.first_party}} first-party reference trajectories that an executable oracle accepted, {{fact:oss.bundle.teacher}} accepted teacher rows from `gpt-oss-120b`, and {{fact:oss.bundle.replay}} licensed replay rows (replay rows are not oracle-verified). On the preregistered held-out cohort the trained model passed {{fact:oss.primary.trained}} trap episodes; the raw base passed {{fact:oss.primary.raw}} and the methodology-prompted base {{fact:oss.primary.prompted}}. The preregistered decision is `{{fact:oss.decision}}`. General-capability retention on `general:locked` is blocked.

![{{fact:fig.F1.title}}](figures/F1-heldout.png)

*{{fact:fig.F1.title}}* {{fact:fig.F1.body}}

## Result in four lines

- **Held-out.** Trained {{fact:oss.primary.trained}} ({{fact:oss.primary.trained.pct}}) against raw base {{fact:oss.primary.raw}} ({{fact:oss.primary.raw.pct}}) and prompted base {{fact:oss.primary.prompted}} ({{fact:oss.primary.prompted.pct}}). Trained minus raw {{fact:oss.primary.vs_raw}}; trained minus prompted {{fact:oss.primary.vs_prompted}}.
- **In-distribution.** On the seven families it trained on, excluding detected overlap, trained {{fact:oss.x.eval_in.trained}} ({{fact:oss.x.eval_in.trained.pct}}) against {{fact:oss.x.eval_in.raw}} raw. These families were in the training data; this is not generalisation.
- **Retention.** `{{fact:oss.general.verdict}}`: tools {{fact:oss.general.tools}}, macro {{fact:oss.general.macro}} against caps of {{fact:oss.general.cap.stratum}} and {{fact:oss.general.cap.macro}}.
- **Overlap.** {{fact:oss.x.excluded_items}} final items in {{fact:oss.x.worlds}} worlds overlap the training bundle and are excluded from the secondary numbers (D-102). "Excluding detected overlap" is not "uncontaminated".

## What the oracle checks

Each task is a synthetic market-data world. The model writes `solution.py`; a confined oracle replays it in fresh sandboxes and grades probes for point-in-time access, accounting and holdout discipline. Every task comes as a *trap*, where a careless backtest leaks or mis-accounts, and a *clean twin*, where the same "fix" is wrong. The oracle returns 1 for pass and 0 for fail; nothing else is rewarded. The three held-out families are purged cross-validation, corporate actions and timestamp alignment; no row from them was trained on.

## The held-out result

| Eval-out trap passes, of {{fact:oss.family.n}} per family | Trained | Raw base | Prompted base |
|---|---|---|---|
| All three families | **{{fact:oss.primary.trained}}** | {{fact:oss.primary.raw}} | {{fact:oss.primary.prompted}} |
| purged-cross-validation | {{fact:oss.family.purged-cross-validation.trained}} | {{fact:oss.family.purged-cross-validation.raw}} | {{fact:oss.family.purged-cross-validation.prompted}} |
| corporate-actions | {{fact:oss.family.corporate-actions.trained}} | {{fact:oss.family.corporate-actions.raw}} | {{fact:oss.family.corporate-actions.prompted}} |
| timestamp-alignment | {{fact:oss.family.timestamp-alignment.trained}} | {{fact:oss.family.timestamp-alignment.raw}} | {{fact:oss.family.timestamp-alignment.prompted}} |

The trained model lost on two families and tied at zero on the third. Over item-seed pairs against the raw base: {{fact:oss.primary.vs_raw.wl}}.

## In-distribution is not the story

![{{fact:fig.F2.title}}](figures/F2-in-vs-held-out.png)

*{{fact:fig.F2.title}}* {{fact:fig.F2.body}}

The overlap check covered {{fact:oss.x.cov.checked}} of {{fact:oss.x.cov.total}} trained research items at item level; the rest were checked by row text only, and {{fact:oss.x.cov.unregenerated}} train items could not be regenerated. The in-distribution gain therefore mixes learned skill with possible memorisation, and we do not claim it as a result.

## Is it noise or precision?

![{{fact:fig.F3.title}}](figures/F3-seeds-precision.png)

*{{fact:fig.F3.title}}* {{fact:fig.F3.body}}

**Precision.** The trained export is BF16 while the base arms serve the official MXFP4 checkpoint. A same-precision BF16 base, run afterwards as a secondary control on the eval-out traps only (D-113), passed {{fact:oss.bf16.count}} ({{fact:oss.bf16.pct}}; per seed {{fact:oss.bf16.per_seed}}). Precision does not explain the drop.

**Seeds (D-112).** Each eval request used the run's constant sampling seed for every item and turn. Within a seed, many items of a family open with an identical whole first assistant turn ({{fact:oss.seed.first_turn.range}} of {{fact:oss.seed.first_turn.n}} episodes per arm, comparing text and tool calls with arguments), so items are not independent samples and the paired interval understates seed uncertainty. Per seed the trained model passed {{fact:oss.seed.trained}}, the raw base {{fact:oss.seed.raw}} and the prompted base {{fact:oss.seed.prompted}} (of {{fact:oss.primary.items}}).

## Can the oracle be passed?

![{{fact:fig.F4.title}}](figures/F4-ladder.png)

*{{fact:fig.F4.title}}* {{fact:fig.F4.body}}

{{LADDER:table}}

¹ Hosted rows ran only the {{fact:oss.primary.items}} eval-out traps, so "pooled" equals eval-out for them. ² Trained on these families; shown but not ranked. Bold marks the best value in a column over all rows and underline the second; ■ marks our candidate. Hosted endpoints use their own chat templates and tool-call parsing, so rows are not a controlled comparison. Sampling: temperature {{fact:oss.eval.temperature}}, top_p {{fact:oss.eval.top_p}}, at most {{fact:oss.eval.max_tokens}} tokens per turn. Source: `evidence/ladder/summary.json` (sha256 `{{fact:ladder.sha}}…`).

## General-capability retention

![{{fact:fig.F5.title}}](figures/F5-retention.png)

*{{fact:fig.F5.title}}* {{fact:fig.F5.body}}

| Stratum | Items | Δ pp | 95% interval | Cap | Verdict |
|---|---|---|---|---|---|
{{fact:oss.general.row.python}}
{{fact:oss.general.row.instruction}}
{{fact:oss.general.row.math_knowledge}}
{{fact:oss.general.row.tools}}
{{fact:oss.general.row.macro}}

Intervals marked "Hoeffding fallback" are the conservative Hoeffding bound used when no item differs between the arms (the percentile bootstrap degenerates): that stratum shows no measured change, and its width is not evidence of safety. Rows marked with a few discordant items rest on a bootstrap over very few items.

Candidate minus the BF16 base on `general:locked`. The candidate also had {{fact:oss.general.n_critical}} protocol failures ({{fact:oss.general.critical}}).

## How it was trained

| | |
|---|---|
| Base | `openai/gpt-oss-20b` @ `{{fact:oss.lock.base_revision}}` |
| Method | LoRA SFT only; no GRPO stage in this candidate |
| LoRA | r={{fact:oss.train.rank}}, α={{fact:oss.train.alpha}} |
| Optimiser | LR {{fact:oss.train.lr}}, {{fact:oss.train.epochs}} epochs, {{fact:oss.train.steps}} steps |
| Data | {{fact:oss.bundle.first_party}} first-party references (`LicenseRef-Halo`), {{fact:oss.bundle.teacher}} teacher rows (Nebius Token Factory terms), {{fact:oss.bundle.replay.oasst1}} `oasst1` replay rows (Apache-2.0) |
| Candidate | final-epoch export, adapter sha256 `{{fact:oss.lock.adapter_sha}}…`, locked before the final was opened (D-101) |
| Reward and gate | oracle pass/fail only; White Circle not used (D-091) |

## Evaluation settings

| | |
|---|---|
| Split | final, sha256 `{{fact:oss.final_split_sha}}…`; preregistration `{{fact:oss.prereg_sha}}…` |
| Cohort | {{fact:oss.primary.items}} eval-out trap items × {{fact:oss.seeds}} seeds |
| Sampling | temperature {{fact:oss.eval.temperature}}, top_p {{fact:oss.eval.top_p}}, top_k {{fact:oss.eval.top_k}} |
| Budgets | {{fact:oss.eval.max_tokens}} tokens per turn, {{fact:oss.eval.max_episode_tokens}} per episode |
| Interval | stratified cluster percentile bootstrap, {{fact:oss.eval.draws}} draws |
| End reasons, final answer per seed | trained {{fact:oss.end.trained.final_answer}}, raw {{fact:oss.end.raw.final_answer}}, prompted {{fact:oss.end.prompted.final_answer}} (of {{fact:oss.end.per_seed}}) |

![{{fact:fig.F7.title}}](figures/F7-end-reasons.png)

*{{fact:fig.F7.title}}* {{fact:fig.F7.body}}

## Limitations

1. Held-out generalisation is negative. Do not extrapolate the in-distribution numbers.
2. The overlap check was partial: {{fact:oss.x.cov.checked}} of {{fact:oss.x.cov.total}} trained research items at item level.
3. Retention caps were breached (tools, macro), with {{fact:oss.general.n_critical}} candidate protocol failures.
4. All seeds of a run shared one sampling seed per request, so the paired interval understates seed uncertainty (D-112).
5. Hosted ladder rows are seed 0 only and not a controlled comparison.
6. Synthetic worlds only. The oracle grades the encoded behaviours, not research quality in general.

## Open questions

- Why does the trained model submit without reading the data? On the eval-out traps, {{fact:oss.funnel.trained.no_read_or_list_at_all}} of {{fact:oss.funnel.trained.n}} trained episodes read no data file (mean read or list calls {{fact:oss.funnel.trained.read_mean}}, against {{fact:oss.funnel.raw.read_mean}} for the raw base).
- Is the leak rate zero? The dashboard's leak rate counts witnessed look-ahead only among numeric-pass episodes: {{fact:oss.witness.trained.leak}} trained, {{fact:oss.witness.raw.leak}} raw, {{fact:oss.witness.prompted.leak}} prompted. Over every episode whose script the oracle reran, it witnessed look-ahead in {{fact:oss.witness.trained.witnessed}} of {{fact:oss.witness.trained.graded}} trained episodes ({{fact:oss.witness.trained.rate}}), {{fact:oss.witness.raw.witnessed}} of {{fact:oss.witness.raw.graded}} raw-base and {{fact:oss.witness.prompted.witnessed}} of {{fact:oss.witness.prompted.graded}} prompted-base episodes (counted from the final matrix's per-episode verdicts).
- Would an RL stage that rewards reading the data fix it? A later GRPO round on a leave-family-out proxy did not pass its rule (D-111); it is not part of this candidate.

## How to reproduce

Commands in `competition/SUBMISSION.md`. Code: <https://github.com/0xharryriddle/halo/tree/work>. Checkpoint: <https://huggingface.co/0xharryriddle/tread-quant-gpt-oss-20b-sft-v3b>. Data, evaluation prompts, receipts: <https://huggingface.co/datasets/0xharryriddle/tread-quant-data>.

## Third-party materials

Base model `openai/gpt-oss-20b` (Apache-2.0); `oasst1` (Apache-2.0); Nebius-hosted `gpt-oss-120b` teacher rows (Nebius terms, see the dataset card). Reference-ladder models (Nebius, OpenRouter) were scored only; their outputs are not training data. Halo code is under the Halo License.

## Platforms used

Only platforms declared in `partner_tracks` (`modal`, `nebius`, `openrouter`; D-104) are counted. White Circle is not used (D-091).

- **Modal** (what ran: SFT, export, scoring of every arm, general-capability scoring, replay, and the confined oracle's grading sandboxes; why: GPU jobs and the sandbox-based oracle run there). Per-app billing report of the workspace (both tracks; apps from the first receipt through the {{fact:modal.bill.through}} UTC hour): {{fact:modal.bill.total}} across {{fact:modal.bill.apps}} apps: evaluation {{fact:modal.bill.eval}}, grading sandboxes {{fact:modal.bill.sandbox}}, replay {{fact:modal.bill.replay}}, SFT {{fact:modal.bill.sft}}, everything else {{fact:modal.bill.rest}}. The final matrix and `general:locked` came afterwards: {{fact:modal.final.total}} by app; workspace metered total at that point {{fact:modal.final.metered}}. Grading sandboxes of the ladder rows added {{fact:modal.ladder.delta}} of metered spend.
- **Nebius Token Factory** (what ran: the `openai/gpt-oss-120b` teacher whose accepted rows, {{fact:oss.bundle.teacher}} in this bundle, are in the SFT data (D-093); two reference-ladder rows, `openai/gpt-oss-120b` and `deepseek-ai/DeepSeek-V4.1-Flash-1017`, seed 0; why: an open teacher and an open-model reference). Ladder spend is the proxy estimate (tokens × list price): {{fact:nebius.ladder.gpt_oss_120b}} and {{fact:nebius.ladder.deepseek}}. Teacher-collection spend: not itemised; the owner-reported Token Factory balance on 2026-12-09 was $81.47 remaining of the base $100 Token Factory grant (whether the conditional $25 was added is not recorded), covering teacher collection and the ladder rows together.
- **OpenRouter** (what ran: two frontier reference-ladder rows, `openai/gpt-6.2-sol` and `anthropic/claude-sonnet-5.5`, {{fact:oss.primary.items}} eval-out traps, seed 0; why: a frontier ceiling for the same oracle). Actual key usage for these rows: {{fact:or.key.delta}} (key total {{fact:or.key.total}} minus {{fact:or.key.before}} before the final rows); the per-row proxy estimates, {{fact:or.proxy.sol}} and {{fact:or.proxy.sonnet}}, overestimate it.
