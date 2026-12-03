"""Collect observed Halo metrics and optional dashboard summaries from one run directory."""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

_CHECKPOINT = re.compile(r"checkpoint-([0-9]+)")
_COMPLETION_SET = re.compile(r"completions_([0-9]+)(_eval)?")
_RANK = re.compile(r"rank[0-9]+\.parquet")
_METHOD = re.compile(r"Starting ([^\r\n]+?) training \(mode: [^\r\n]+\)\.\.\.")
_RUNTIME = re.compile(r"['\"]train_runtime['\"]:\s*([0-9.eE+-]+)\s*[,}]")
_LOG_WINDOW = 2**20
_COMPLETION_LIMIT = 100
_COMPLETION_COLUMNS = ("completion", "environment_reward", "advantage", "reward_components", "reward_details")

_EVAL_SCHEMA = {
    "schema": str,
    "created_utc": str,
    "split": str,
    "seeds": [int],
    "arms": [{"name": str, "model": str, "prompt_sha256": (str, None)}],
    "families": [str],
    "cells": [
        {
            "arm": str,
            "family": str,
            "variant": ("trap", "twin"),
            "seed": (int, None),
            "n_valid": int,
            "n_pass": int,
            "n_infra_invalid": int,
            "rate": (float, None),
        }
    ],
    "paired": [
        {
            "arm": str,
            "baseline": str,
            "family": str,
            "diff": (float, None),
            "ci_lo": (float, None),
            "ci_hi": (float, None),
            "n_pairs": int,
        }
    ],
}
_TEACHER_SCHEMA = {
    "schema": str,
    "model": str,
    "base_url_host": str,
    "attempted": int,
    "api_errors": int,
    "missing_reasoning": int,
    "graded": int,
    "passed": int,
    "accepted": int,
    "input_tokens": int,
    "output_tokens": int,
    "est_usd": float,
    "by_family": {str: {"attempted": int, "passed": int, "accepted": int}},
}


def _number(value):
    if type(value) in (float, int):
        try:
            if math.isfinite(value):
                return value
        except OverflowError:
            return None
    return None


def _clean_json(value):
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_json(item) for item in value]
    if type(value) in (float, int):
        return _number(value)
    return value


def _matches(value, schema):
    if isinstance(schema, tuple):
        return any(_matches(value, item) for item in schema)
    if isinstance(schema, list):
        return isinstance(value, list) and all(_matches(item, schema[0]) for item in value)
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            return False
        if str in schema:
            return all(_matches(item, schema[str]) for item in value.values())
        return value.keys() == schema.keys() and all(_matches(value[key], shape) for key, shape in schema.items())
    if schema is float:
        return type(value) in (float, int)
    if isinstance(schema, type):
        return type(value) is schema
    return value == schema


def _within(root, path):
    try:
        return path.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def _read_json(root, path, notices):
    if not _within(root, path) or not path.is_file():
        return None
    label = path.relative_to(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, RecursionError):
        notices.append(f"{label}: could not read JSON; the file may still be writing.")
        return None
    if not isinstance(data, dict):
        notices.append(f"{label}: expected a JSON object.")
        return None
    return data


def _read_summary(root, filename, version, schema, notices):
    data = _read_json(root, root / filename, notices)
    if data is None:
        return None
    if data.get("schema") != version:
        notices.append(f"{filename}: Unsupported schema {data.get('schema')!r}; expected {version}. File refused.")
        return None
    if not _matches(data, schema):
        notices.append(f"{filename}: fields do not match {version}. File refused.")
        return None
    return _clean_json(data)


def _read_states(root, notices):
    candidates = [(-1, root / "trainer_state.json")]
    for folder in root.glob("checkpoint-*"):
        if match := _CHECKPOINT.fullmatch(folder.name):
            candidates.append((int(match[1]), folder / "trainer_state.json"))
    states = []
    for checkpoint, path in candidates:
        if not _within(root, path) or not path.is_file():
            continue
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            continue  # Checkpoint rotation can remove a file between listing and stat.
        if (state := _read_json(root, path, notices)) is not None:
            states.append((modified, checkpoint, path.parent, state))
    # Ties on coarse filesystems favor the largest checkpoint, then the final root snapshot.
    states.sort(key=lambda entry: (entry[0], entry[1] == -1, entry[1], entry[2].name))
    return [(folder, state) for _, _, folder, state in states]


def _step(value):
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _read_training(states, notices):
    by_step = {}
    steps_seen = []
    max_steps = None
    for folder, state in states:
        if (step := _step(state.get("global_step"))) is not None:
            steps_seen.append(step)
        if (target := _step(state.get("max_steps"))) is not None and target > 0:
            max_steps = target
        history = state.get("log_history", [])
        if not isinstance(history, list):
            notices.append(f"{folder.name}/trainer_state.json: log_history is not a list.")
            continue
        snapshot = defaultdict(dict)
        for row in history:
            if not isinstance(row, dict) or (step := _step(row.get("step"))) is None:
                continue
            # Training, evaluation and end-of-run rows can all share a step.
            snapshot[step].update(
                (key, _number(value))
                for key, value in row.items()
                if key not in ("step", "epoch") and (type(value) in (int, float) or value is None)
            )
        by_step.update(snapshot)
    metrics = defaultdict(lambda: defaultdict(list))
    last = {}
    for step, row in sorted(by_step.items()):
        for key, value in row.items():
            namespace = (
                "eval" if key.startswith(("eval_", "eval/")) else key.split("/", 1)[0] if "/" in key else "training"
            )
            metrics[namespace][key].append([step, value])
            last[key] = value
    return dict(metrics), last, max([*steps_seen, *by_step], default=None), max_steps


def _find_metadata(root, states, notices):
    model = method = None
    for _, state in reversed(states):
        model = model or state.get("model_name_or_path") or state.get("model")
        method = method or state.get("method")
        model = model if isinstance(model, str) else None
        method = method if isinstance(method, str) else None
        if model and method:
            break
    if not model:
        folders = dict.fromkeys([root, *(folder for folder, _ in reversed(states))])
        for folder in folders:
            for name, key in (("adapter_config.json", "base_model_name_or_path"), ("config.json", "_name_or_path")):
                data = _read_json(root, folder / name, notices)
                if data and isinstance(value := data.get(key), str) and value:
                    model = value
                    break
            if model:
                break
    return model or None, method or None


def _read_run_log(root, notices):
    log = root / "log" / "run.log"
    if not _within(root, log) or not log.is_file():
        return None, None
    try:
        with log.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - _LOG_WINDOW))
            tail = stream.read(_LOG_WINDOW).decode("utf-8", errors="replace")
            method = next(reversed(list(_METHOD.finditer(tail))), None)
            runtimes = _RUNTIME.findall(tail, method.end() if method else 0)
            if not method and size > _LOG_WINDOW:
                stream.seek(0)
                method = _METHOD.search(stream.read(_LOG_WINDOW).decode("utf-8", errors="replace"))
        return method[1] if method else None, _number(float(runtimes[-1])) if runtimes else None
    except (OSError, ValueError):
        notices.append("log/run.log: could not read the Halo method or final runtime.")
        return None, None


def _read_row_json(raw):
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
        return _clean_json(value) if isinstance(value, dict) else None
    except (ValueError, RecursionError):
        return None


def _read_completions(root, notices):
    folder = root / "completions"
    if not _within(root, folder):
        return None
    sets = []
    for directory in folder.glob("completions_*"):
        if (match := _COMPLETION_SET.fullmatch(directory.name)) and _within(root, directory) and directory.is_dir():
            sets.append((int(match[1]), bool(match[2]), directory))
    if not sets:
        return None
    try:
        import pyarrow.parquet as parquet  # noqa: PLC0415
    except ImportError:
        notices.append("Saved completions cannot be read: optional pyarrow is not available.")
        return None

    rows = []
    readable = False
    limit_hit = False
    for step, evaluation, directory in sorted(sets, reverse=True):
        for path in sorted(directory.glob("rank*.parquet")):
            if not _RANK.fullmatch(path.name) or not _within(root, path) or not path.is_file():
                continue
            try:
                with parquet.ParquetFile(path) as part:
                    if len(rows) >= _COMPLETION_LIMIT:
                        limit_hit = True
                        break
                    columns = [name for name in _COMPLETION_COLUMNS if name in part.schema_arrow.names]
                    if not columns:
                        notices.append(f"{path.relative_to(root)}: no Halo completion columns.")
                        continue
                    previous = len(rows)
                    for batch in part.iter_batches(batch_size=_COMPLETION_LIMIT, columns=columns):
                        remaining = _COMPLETION_LIMIT - len(rows)
                        for row in batch.slice(0, remaining).to_pylist():
                            completion = row.get("completion")
                            rows.append(
                                {
                                    "step": step,
                                    "phase": "eval" if evaluation else "train",
                                    "completion": completion if isinstance(completion, str) else None,
                                    "environment_reward": _number(row.get("environment_reward")),
                                    "advantage": _number(row.get("advantage")),
                                    "reward_components": _read_row_json(row.get("reward_components")),
                                    "reward_details": _read_row_json(row.get("reward_details")),
                                }
                            )
                        if len(rows) >= _COMPLETION_LIMIT:
                            limit_hit = part.metadata.num_rows > len(rows) - previous
                            break
                    readable = True
            except (OSError, ValueError):
                notices.append(f"{path.relative_to(root)}: could not read parquet; the part may still be writing.")
        if limit_hit:
            notices.append(
                f"Showing only the most recent {_COMPLETION_LIMIT} saved completions, in step and rank order."
            )
            break
    return rows if readable else None


def collect_run(directory):
    """Return a JSON-ready run snapshot; missing or non-finite data is null."""
    root = Path(directory).resolve()
    notices = []
    states = _read_states(root, notices)
    if not states:
        notices.append("No readable trainer_state.json yet. Training curves update when Halo saves trainer state.")
    metrics, last, steps, max_steps = _read_training(states, notices)
    model, method = _find_metadata(root, states, notices)
    runtime = last.get("train_runtime")
    if method is None or "train_runtime" not in last:
        logged_method, logged_runtime = _read_run_log(root, notices)
        method = method or logged_method
        if "train_runtime" not in last:
            runtime = logged_runtime
    return {
        "name": root.name or str(root),
        "model": model,
        "method": method,
        "steps": steps,
        "max_steps": max_steps,
        "wall_time_s": runtime,
        "metrics": metrics,
        "last": last,
        "eval": _read_summary(root, "eval_summary.json", "tread-eval-summary/1", _EVAL_SCHEMA, notices),
        "teacher": _read_summary(root, "teacher_funnel.json", "tread-teacher-funnel/1", _TEACHER_SCHEMA, notices),
        "completions": _read_completions(root, notices),
        "notices": notices,
    }
