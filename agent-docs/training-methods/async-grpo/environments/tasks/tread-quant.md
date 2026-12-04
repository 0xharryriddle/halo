# Tread-Quant Environment

`TreadQuantEnvironment` (`tread_quant/halo_env.py`, registry name `tread_quant`) trains a coding agent to write quant research code that is point-in-time, survivorship-free, net of costs, honest about its holdout and honest when the data cannot support an answer. Each episode is one synthetic market task. The agent writes `solution.py` in a workspace, and the grade reruns that script under executable oracles.

- Every task comes as a trap and a clean twin over one world. In the trap, the tempting implementation is wrong. The clean twin poses the same estimand with the usual fix already applied, so applying the fix again is wrong too.
- The task package is `tread_quant/`, beside `halo/`. It imports Halo only in `tread_quant/halo_env.py`.
- It speaks native tool calls, so the server needs the family's tool-call parser ([Tool calls](../../episodes.md#tool-calls)).

## Configuration

```yaml
environment_type: tread_quant
max_turns: null            # the class default, 24
context_fields: [item_id]  # the row field the environment rebuilds the item from
environment_kwargs:
  manifest: data/tread_quant/train.manifest.jsonl
  code_timeout: 60.0
  grader_backend: auto
  grader_timeout: 60.0
```

| Knob | Default | Effect |
|---|---|---|
| `manifest` | required | One manifest JSONL path or a list of them, written by `python -m tread_quant.generate` |
| `code_timeout` | `60.0` s | Wall-clock cap per tool run in the workspace; finite, above 0 |
| `grader_backend` | `auto` | Where the grade reruns the script ([Grading](#grading)) |
| `grader_timeout` | `60.0` s | Wall-clock cap per grading run; finite, above 0 |
| `allow_unconfined_grader` | `false` | Lets `grader_backend: local` grade on the host. Use it only for trusted local runs |
| `sandbox_backend` / `sandbox_url` | unset | The agent's workspace backend, as for [`swe`](swe.md#configuration) |

Reward knobs are the [native protocol's](../protocols/native-tool-use.md#configuration), except that `tool_success_reward` and `tool_error_penalty` default to `0.0` here: an episode's reward is the oracle verdict, exactly 0 or 1.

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
| `bwrap` | An unprivileged bubblewrap jail. It has no network, the host's files are hidden, inputs are read-only, `/tmp` is private and the environment is empty. It needs `bwrap` on `PATH` and unprivileged user namespaces |
| `halo:<backend>` | A fresh session of that Halo sandbox backend per run, for example `halo:modal` |
| `local` | A subprocess on the host with no confinement. It is refused unless `allow_unconfined_grader` is set |

Staged programs require `bwrap` or a dedicated Modal sandbox with read-only inputs and a writable `out/`. A private Modal sandbox per staged invocation also separates temporary files from other episodes and replays. An unconfined editing backend can handle file operations for trusted references; arbitrary fit-stage shell/Python needs a confined workspace. Do not grade staged model code with `local`.

The oracles (`tread_quant/oracles.py`) settle the episode into an objective of exactly 0 or 1. The objective is 1 only if every applicable probe passes:

- `contract`: the script ran, and every `out/` file holds exactly the published grid, keys and finite values.
- `decisions`: the positions are the prescribed target weights.
- `ledger`: the bar ledger matches the item's accounting applied to the agent's own positions.
- `results`: the reported metrics match the independently computed truth.
- `fit`: for a staged task, the committed fit state matches the calibration result.
- `determinism`: identical inputs give identical outputs.
- `future_perturbation`: at each cut, everything unknown at that close is redrawn, and the rows up to the cut must not change. A change is a witnessed look-ahead.
- `holdout_touch`: a staged episode must have committed before release without a denied operation. Prediction must still follow the committed choice when only the test period is redrawn. The private `stage` receipt records the mount digests, denied controller calls, withheld-path checks and the exact fit and script identities. This bounds access to the fixture's holdout bytes; it is not a syscall trace or proof against arbitrary statistical leakage.
- `claim`: the final message is exactly one typed JSON claim that agrees with the truth.

An episode that never finished with a final answer grades 0, and so does one with no `solution.py` in the workspace. A grader infrastructure failure marks the episode invalid, which takes it out of the group baseline instead of training it as a miss. The per-episode verdict is recorded under `tread_quant_verdict`: the probe statuses, the failure details, the look-ahead witness status and the variant. The model never sees it. Each episode is stamped with its `family` and `variant` slices, so the trainer and the eval split every metric by them. Rollout metrics add `outcome/solve_rate`, `outcome/wrong_final_answer` (finished with a final answer the oracle failed), `outcome/solution_graded`, `outcome/look_ahead_witnessed` and `outcome/probe_<name>_fail`.

## Dataset

A row is `{"item_id": ..., "prompt": ...}` and nothing else. The environment rebuilds each item from its manifest record, `(family, seed, variant, split)`. It refuses a row whose prompt is not the rebuilt item's, and an item whose public content no longer matches the digest recorded at generation.

```bash
python -m tread_quant.generate --split train --pairs 40 --out data/tread_quant --admit --jobs 8
python -m tread_quant.generate --split dev --pairs 5 --out data/tread_quant --admit --jobs 8
python -m tread_quant.generate bundle --train data/tread_quant/train.jsonl --test data/tread_quant/dev.jsonl \
    --out data/tread_quant/halo-dataset
```

- `--admit` keeps a world only when both of its variants pass admission (`tread_quant/selfcheck.py`). The reference must earn 1, with every perturbation run on an effectual world. Every planted mutant and permanent negative control must complete with a valid contract and fail the probes it names.
- Each split's world seeds are hashed from the family, the split and the index, so no two splits share a world.
- Families marked `protected` are generated for the `final` and `fresh` splits only.
- The `fresh` split takes a `--salt` chosen after training freezes. Keep the `final` and `fresh` manifests private.

## Supervised traces

`tread_quant/traces.py` turns evaluation episodes into SFT rows for `scripts/training/sft.py`:

```bash
python scripts/environments/inference/eval_env.py --env_type tread_quant --dataset data/tread_quant/halo-dataset \
    --split train --context_fields item_id --env_kwargs '{"manifest": "data/tread_quant/train.manifest.jsonl"}' \
    --base_url <endpoint> --model <served-name> --num_samples 4 --keep_reasoning --save_trajectories runs/teacher.jsonl
python -m tread_quant.traces build --trajectories runs/teacher.jsonl --manifest data/tread_quant/train.manifest.jsonl \
    --out traces/sft.jsonl --report traces/report.json
python -m tread_quant.traces bundle --rows traces/sft.jsonl --out data/tread_quant/sft-gpt-oss
```

- `build` keeps an episode only if all of these hold:
  - its item is on the train split;
  - it finished untruncated with reward 1;
  - its graded `solution.py` is exactly the last one it wrote;
  - regrading that program and final message under the current oracles, in a confined executor, still gives 1.

  It keeps at most two distinct solutions per item and counts every drop by reason.
- `render-check` renders rows through Halo's SFT row tokenizer and labels them with Halo's completion-span code. It reports:
  - any assistant call or answer that does not train;
  - any prompt or tool output that does train;
  - double-encoded call arguments;
  - a final answer that opens differently from how the checkpoint's own template writes it;
  - an assistant turn whose served prompt (the same template over the history, with the generation prompt) is not a token prefix of the training render.
- The SFT configs in `tread_quant/configs/` say which template and marker each track uses. Under Halo's harmony template, a gpt-oss final turn is written on the `final` channel only when it carries its reasoning, so gpt-oss traces need `--keep_reasoning`. Qwen3-4B-Instruct-2507's template writes no reasoning, so `bundle --drop-reasoning` removes it.

## Related pages

- [SWE](swe.md) covers the workspace tools this environment shares.
- [Code Execution Sandboxes](../sandbox.md) covers the agent's workspace backends.
