# Tread-Quant Environment

`TreadQuantEnvironment` (`tread_quant/halo_env.py`, registry name `tread_quant`) grades `solution.py` on one synthetic research task per episode. It checks the prescribed point-in-time decisions, portfolio accounting and typed claim, including when the inputs cannot support an answer. It does not grade arbitrary strategies or certify real-world trading code; the [oracle scope](../../../../../tread_quant/configs/oracle-scope.yaml) lists the limits.

- Each trap and its clean twin share a world. A blanket fix for the trap can overcorrect the twin; the grader checks the prescribed rule on each presentation.
- The [operator runbook](../../../../../tread_quant/RUNBOOK.md) gives the commands and prerequisites for generating data, training and scoring. It does not authorize a run.
- It speaks native tool calls, so the server needs the family's tool-call parser ([Tool calls](../../episodes.md#tool-calls)).

## Configuration

```yaml
environment_type: tread_quant
max_turns: null            # keep the class default: 6 turns
context_fields: [item_id]  # the row field the environment rebuilds the item from
environment_kwargs:
  manifest: data/tread_quant/train.manifest.jsonl
  sandbox_backend: bubblewrap
  grader_backend: bwrap
```

| Knob | Default | Effect |
|---|---|---|
| `manifest` | unset | Required to start an episode: one trusted manifest JSONL path or a list of paths |
| `max_tool_calls_per_turn` | `1` | Native tool calls allowed in one assistant turn |
| `code_timeout` | `60.0` s | Positive finite cap for each shell, Python or `run_solution` invocation |
| `grader_backend` | `auto` | Executor for each oracle replay ([Grading](#grading)) |
| `grader_timeout` | `60.0` s | Positive finite cap for each grading invocation, not the whole episode |
| `allow_unconfined_grader` | `false` | Opt-in for trusted local fixtures only; never for model-written code |
| `sandbox_backend` / `sandbox_url` | unset | Workspace selection as for [`swe`](swe.md#configuration); an explicit backend must match any `HALO_SANDBOX_BACKEND` override |
| `train_trajectory_dir` | unset | Absolute scratch directory for private structured captures of completed train episodes |

`max_turns` is a top-level override. The matched eval and online recipes use 6 turns; a trainer's request or episode timeout is separate from the per-invocation limits above. The [native protocol](../protocols/native-tool-use.md#configuration) supplies the reward knobs. Here `tool_success_reward` and `tool_error_penalty` both default to `0.0`: the environment objective is binary. A separately calibrated training-only reward is not part of judged evaluation.

## Tools

- `write_file`, `read_file` and `list_files` work in the episode's workspace. The item's input files are written there under `data/` when the first tool runs.
- `run_bash_command` runs one `bash` command in the workspace.
- `run_python` runs Python source in the workspace with the sandbox's interpreter.
- `run_solution` runs the saved script from an empty `out/` and lists the files it wrote. For a staged item, call it with `stage: fit` on the calibration data. `stage: predict` commits the independently checked `out/fit.json` and the exact script bytes, closes the editable workspace and runs frozen prediction with the released inputs and `state/fit.json`. An edited draft needs a new fit before commit. After commit, only list, read and frozen prediction are allowed; temporary fit files do not carry over.

## Grading

The episode ends with the final message. On an unstaged task, the grade reads the saved `solution.py` at that moment. On a staged task it uses the committed script and fit bytes, not an edited workspace or a newly selected fit. Prediction, the repeat and holdout redraws receive that same state; a fresh calibration fit must reproduce it exactly. Only the changed-calibration sensitivity control fits its own state.

| `grader_backend` | Executor |
|---|---|
| `auto` | The `bwrap` jail when it runs on the actor node. Otherwise a fresh session of the agent's sandbox backend if that backend isolates. With neither, construction raises |
| `bwrap` | An unprivileged bubblewrap jail with no network, private `/tmp` and read-only inputs. It replaces the host environment with a fixed program environment and mounts the required system/interpreter files. Needs `bwrap` on `PATH` and unprivileged user namespaces. Staged runs refuse additional host mounts. |
| `sandbox` | A fresh session of the configured workspace backend, not the editing session; the online recipes use this with Modal |
| `halo:<backend>` | A fresh session of that Halo sandbox backend per run, for example `halo:modal` |
| `local` | A subprocess on the host with no confinement. It is refused unless `allow_unconfined_grader` is set |

For staged programs, use `bwrap` or a dedicated Modal sandbox with read-only inputs and writable `out/`. A private sandbox per invocation keeps temporary files apart across episodes and replays. Unconfined editing is limited to trusted reference file operations. Staged shell/Python needs a confined editing workspace, and a staged program cannot run under the `local` grader.

The oracles (`tread_quant/oracles.py`) settle the episode into an objective of exactly 0 or 1. The objective is 1 only if every applicable probe passes:

- `contract`: the script ran; the required outputs have the published grids, exact keys and types. Numbers must be finite; null is valid only for fields declared nullable.
- `decisions`: the positions are the prescribed target weights.
- `ledger`: the bar ledger matches the item's accounting applied to the agent's own positions.
- `results`: the reported metrics match the independently computed truth.
- `fit`: for a staged task, the committed fit state matches the calibration result.
- `determinism`: identical inputs give identical outputs.
- `future_perturbation`: redraw the family's declared future inputs at a decision cut, preserving everything known at that close. A changed decision or ledger cell on the protected prefix witnesses look-ahead. A failed rerun is inconclusive, not a witness.
- `holdout_touch`: prediction must follow the committed choice when only the test period is redrawn. A denied read of genuinely withheld inputs fails this probe. The private `stage` receipt records mount digests, withheld-path checks, controller denials and exact fit/script identities. This bounds access to the fixture's holdout bytes; it is not a syscall trace or proof that no statistical leakage exists.
- `data_sensitivity`: on an effectual change to known inputs, each required data-dependent output must follow the independent truth; declared invariants stay fixed. If the family has no such intervention, the probe is not applicable.
- `claim`: the final message is exactly one typed JSON claim that agrees with the truth.

A rejected fit commit scores 0 under `fit`. A missing commit, premature prediction, sealed-stage edit or early controller read of the agent's own `state/fit.json` scores 0 under `contract`. If the agent also tries to read genuinely withheld data, `holdout_touch` takes precedence. These distinctions matter when counting leakage witnesses: a protocol miss alone is not a witnessed holdout read. A failed frozen prediction leaves `predict_error`; a later successful frozen prediction clears that error, not any recorded denial.

No final answer (including a turn/token cap) or no saved script gives 0. Grader infrastructure failure marks the episode invalid, outside the group baseline, rather than a policy miss. The private `tread_quant_verdict` records the applicable probes, failures, look-ahead witness and variant. Metrics split by family and variant: `outcome/solve_rate`, `outcome/wrong_final_answer`, `outcome/solution_graded`, `outcome/look_ahead_witnessed` and `outcome/probe_<name>_fail`.

## Dataset

A public row contains only `item_id` and `prompt`. The environment rebuilds the item from its trusted manifest `(family, seed, variant, split)` and rejects a mismatched prompt or public-content digest. The world seed hashes contract version, family, split, salt and world index. The trap and its twin share a world and must stay in the same split.

Use the [runbook's data commands](../../../../../tread_quant/RUNBOOK.md#1-train-worlds-reference-traces-and-licensed-replay) for admitted train and dev rows. `--admit` keeps a world only if both variants pass: the reference must earn 1 with effectual required interventions, and each named mutant or negative control must finish with valid output and fail its specified probes. Protected families never enter train or dev. The [calibration procedure](../../../../../tread_quant/RUNBOOK.md#0-oracle-calibration-receipt) uses separate, unscored worlds. Scored final and fresh stay sealed until the recipe and candidate freeze; the auditor chooses the fresh salt after the freeze.

To package already admitted public rows for Halo's `train`/`test` dataset loader, use **dev** as the internal test input, never the scored final:

```bash
python -m tread_quant.generate bundle --train data/tread_quant/train.jsonl --test "$DEV_DATA/dev.jsonl" \
    --out "$HALO_SCRATCH/halo-dataset"
```

## Supervised traces

[`traces build`](../../../../../tread_quant/RUNBOOK.md#reference-and-teacher-traces) turns admitted train episodes into supervised rows for `scripts/training/sft.py`. The runbook gives the first-party reference path and the separately approved teacher path with provenance and spend controls.

- `build` requires an unprotected train item and its manifest prompt, one recorded producer, a completed untruncated reward-1 final with no invalid or untrainable turn, and a graded `solution.py` matching the last `write_file` of that program. Confined replay of the final message and exact program must still earn 1 under the current oracles, including any staged commit. The builder rejects duplicate solutions, defaults to at most two distinct ones per item and records drop reasons.
- `render-check` renders rows through Halo's SFT row tokenizer and labels them with Halo's completion-span code. It reports:
  - any assistant call or answer that does not train;
  - any prompt or tool output that does train;
  - double-encoded call arguments;
  - a final answer that opens differently from how the checkpoint's own template writes it;
  - an assistant turn whose served prompt (the same template over the history, with the generation prompt) is not a token prefix of the training render.
- The track SFT recipes pin their template and assistant marker. [GPT-OSS Harmony](../../../../models/gpt-oss.md#chat-template) renders a plain answer on `final` even without reasoning. Use `--keep_reasoning` on private captures to preserve the actual analysis/tool-call history for supervision; leave it off for shareable evaluation. Qwen3-4B-Instruct-2507 uses its stock non-thinking template, so its bundle uses `--drop-reasoning`. The runbook's bundle commands also require the matching tokenizer and licensed replay.

## Related pages

- [SWE](swe.md) covers the workspace tools this environment shares.
- [Code Execution Sandboxes](../sandbox.md) covers the agent's workspace backends.
