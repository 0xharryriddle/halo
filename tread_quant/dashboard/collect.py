"""Collect observed Halo metrics and optional dashboard summaries from one run directory."""

import hashlib
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from scripts.tread.eval_matrix import METHODOLOGY_SHA256, RECEIPT_FILE, SEEDS
from scripts.tread.score_model import BASE_TRACKS, TRACKS
from tread_quant.evalsum import FUNNEL_COUNTS

_CHECKPOINT = re.compile(r"checkpoint-([0-9]+)")
_COMPLETION_SET = re.compile(r"completions_([0-9]+)(_eval)?")
_RANK = re.compile(r"rank[0-9]+\.parquet")
_METHOD = re.compile(r"Starting ([^\r\n]+?) training \(mode: [^\r\n]+\)\.\.\.")
_RUNTIME = re.compile(r"['\"]train_runtime['\"]:\s*['\"]?([0-9.eE+-]+)['\"]?\s*[,}]")
_LOG_WINDOW = 2**20
_COMPLETION_LIMIT = 100
_COMPLETION_COLUMNS = ("completion", "environment_reward", "advantage", "reward_components", "reward_details")

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_PRIMARY_ARMS = ("raw-base", "prompted-base", "trained")
_LEGACY_EVAL_SCHEMA = {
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
_END_REASONS_EVAL_SCHEMA = _LEGACY_EVAL_SCHEMA | {
    "end_reasons": [
        {
            "arm": str,
            "seed": int,
            "final_answer": int,
            "output_budget_exhausted": int,
            "turn_cap": int,
            "invalid_or_error": int,
        }
    ],
}
_EVAL_SCHEMA = _END_REASONS_EVAL_SCHEMA | {
    "funnel": [{"arm": str, **dict.fromkeys(FUNNEL_COUNTS, int), "leak_rate": (float, None)}]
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


_HF_CACHE = re.compile(r"/models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{8})[0-9a-f]*")


def _display(path):
    """A served-weights path as a reader names it: the Hub id and revision, or the Modal volume path."""
    if not isinstance(path, str):
        return path
    if match := _HF_CACHE.search(path):
        return f"{match[1]}/{match[2]}@{match[3]}"
    return f"Modal volume tread-runs: /{path[len('/outputs/') :]}" if path.startswith("/outputs/") else path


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


def _read_json(root, path, notices, digests=None):
    if not _within(root, path) or not path.is_file():
        return None
    label = path.relative_to(root)
    try:
        raw = path.read_bytes()
        if digests is not None:
            digests[path.name] = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
    except (OSError, UnicodeError, ValueError, RecursionError):
        notices.append(f"{label}: could not read JSON; the file may still be writing.")
        return None
    if not isinstance(data, dict):
        notices.append(f"{label}: expected a JSON object.")
        return None
    return data


def _validated_summary(data, filename, version, schema, notices):
    if data is None:
        return None
    if data.get("schema") != version:
        notices.append(f"{filename}: Unsupported schema {data.get('schema')!r}; expected {version}. File refused.")
        return None
    if not _matches(data, schema):
        notices.append(
            f"{filename}: fields do not match the {version} dashboard summary. Descriptive panel unavailable."
        )
        return None
    return data


def _arm_track(root, report, notices):
    """Track named by the per-arm launch records whose trajectory hashes the primary report itself lists."""
    if not (root / _PRIMARY_ARMS[0] / "arm.json").exists():
        return None
    listed = {}
    for item in report["inputs"]["trajectories"]:
        listed.setdefault(item["arm"], {})[str(item["seed"])] = item["sha256"]
    families = set()
    for arm in _PRIMARY_ARMS:
        path = root / arm / "arm.json"
        record = _read_json(root, path, notices)
        if (
            path.is_symlink()
            or record is None
            or record.get("schema") != "tread-modal-eval-arm/1"
            or record.get("split") != report["split"]
            or record.get("trajectories") != listed.get(arm)
            or record.get("family") not in TRACKS.values()
        ):
            notices.append(f"{arm}/arm.json: conflicts with this run's primary report. Primary result withheld.")
            raise ValueError
        families.add(record["family"])
    if len(families) != 1:
        raise ValueError
    return next(key for key, family in TRACKS.items() if family in families)


def _primary_track(root, report, summary, digests, notices):
    tracks = {BASE_TRACKS[a["model"]] for a in report["arms"] if a["model"] in BASE_TRACKS}
    refs = report["inputs"]["matrix_receipts"]
    schemas = {RECEIPT_FILE: "tread-eval-run/1", "eval_summary.json": "tread-eval-summary/1"}
    if not isinstance(refs, dict) or not refs or not refs.keys() <= schemas.keys():
        raise ValueError
    for name, schema in schemas.items():
        bound = name in refs
        if bound and (not isinstance(refs[name], str) or not re.fullmatch(r"[0-9a-f]{64}", refs[name])):
            raise ValueError
        path = root / name
        if not path.exists() and not path.is_symlink():
            if bound:
                notices.append(f"{name}: recorded by primary_analysis.json but not present here.")
            continue
        receipt = _read_json(root, path, notices, digests if bound else None) if name == RECEIPT_FILE else summary
        if (
            path.is_symlink()
            or receipt is None
            or receipt.get("schema") != schema
            or (bound and digests.get(name) != refs[name])
            or not _matches(receipt.get("seeds"), [int])
            or any(receipt.get(key) != report[key] for key in ("arms", "split", "seeds"))
        ):
            notices.append(f"{name}: conflicts with this run's primary report. Primary result withheld.")
            raise ValueError
        if name == RECEIPT_FILE:
            track = receipt.get("track")
            if "family" in receipt:
                family_track = next((key for key, family in TRACKS.items() if family == receipt["family"]), None)
                if family_track is None or (track is not None and track != family_track):
                    raise ValueError
                track = family_track
            if track is not None:
                if track not in TRACKS or (tracks and tracks != {track}):
                    raise ValueError
                # An unbound receipt can contradict this run, but cannot identify it.
                if bound:
                    tracks.add(track)
    if track := _arm_track(root, report, notices):
        tracks.add(track)
    if len(tracks) > 1:
        raise ValueError
    return next(iter(tracks), None)


@lru_cache(maxsize=1)
def _registered_design(registration, split):
    from ruamel.yaml import YAML, YAMLError  # noqa: PLC0415 — only primary reports need the project's YAML reader

    yaml = YAML(typ="safe")
    try:
        rule, weights = yaml.load(registration), yaml.load(split)
    except YAMLError as exc:
        raise ValueError("Invalid public primary design") from exc
    split_hash = hashlib.sha256(split).hexdigest()
    if rule["version"] != 1 or rule["final_split_sha256"] != split_hash or rule["primary"]["cohort"] != "eval-out":
        raise ValueError
    held_out, seen = weights["eval-out"], weights["eval-in"]
    if not isinstance(held_out, dict) or not isinstance(seen, dict):
        raise ValueError
    # One held-out trap per world; the pooled schedule includes the trap and its twin in both cohorts.
    return (
        hashlib.sha256(registration).hexdigest(),
        split_hash,
        sum(held_out.values()),
        2 * sum((seen | held_out).values()),
        {"eval-out": sorted(held_out), "eval-in": sorted(seen)},
    )


def _coverage(endpoint, registered_items):
    items, present, arms = (endpoint[key] for key in ("scheduled_items", "manifest_items", "arms"))
    if type(items) is not int or items != registered_items or type(present) is not int or not 0 <= present <= items:
        raise ValueError
    if set(arms) != set(_PRIMARY_ARMS):
        raise ValueError
    scheduled = items * len(SEEDS)
    eligible = {}
    for name in _PRIMARY_ARMS:
        arm = arms[name]
        n, count, passed, missed, missing, invalid = (
            arm[k] for k in ("scheduled", "eligible", "passes", "misses", "missing", "infra_invalid")
        )
        if (
            any(type(v) is not int or v < 0 for v in (n, count, passed, missed, missing, invalid))
            or n != scheduled
            or count + missing + invalid != n
            or passed + missed != count
            or count + invalid > present * len(SEEDS)
        ):
            raise ValueError
        eligible[name] = count
    return scheduled, eligible


def _primary_snapshot(root, report, summary, digests, notices):
    primary, arms, decision = (report[key] for key in ("primary", "arms", "decision"))
    if (
        (report["schema"], report["endpoint"], report["split"])
        != ("tread-primary-analysis/1", "research_correct", "final")
        or not _matches(report["seeds"], [int])
        or tuple(report["seeds"]) != SEEDS
        or not _matches(arms, _EVAL_SCHEMA["arms"])
        or tuple(a["name"] for a in arms) != _PRIMARY_ARMS
        or not all(a["model"].strip() for a in arms)
        or arms[0]["model"] != arms[1]["model"]
        or [a["prompt_sha256"] for a in arms] != [None, METHODOLOGY_SHA256, None]
        or (primary["cohort"], primary["variant"], primary["decision_weighting"])
        != ("eval-out", "trap", "item_weighted")
        or _number(primary["superiority_boundary_pp"]) != 0
        or set(primary["contrasts"]) != set(_PRIMARY_ARMS[:2])
    ):
        raise ValueError
    registration_hash, split_hash, primary_items, pooled_items, cohorts = _registered_design(
        (_CONFIGS / "primary-preregistration.yaml").read_bytes(), (_CONFIGS / "final-split.yaml").read_bytes()
    )
    if (report.get("preregistration_sha256"), report.get("final_split_sha256")) != (registration_hash, split_hash):
        notices.append("primary_analysis.json: missing or stale hashes for this checkout's registered final design.")
        raise ValueError
    scheduled, eligible = _coverage(primary, primary_items)
    total, pooled = _coverage(report["secondary"]["pooled"], pooled_items)
    if any(not 0 <= pooled[a] - eligible[a] <= total - scheduled for a in _PRIMARY_ARMS):
        raise ValueError
    complete = all(n == total for n in pooled.values())
    contrasts = {}
    positive = True
    for name in _PRIMARY_ARMS[:2]:
        contrast = primary["contrasts"][name]
        matched = contrast["eligible_item_seeds"]
        items = contrast["eligible_items"]
        # A fully paired item has all its seeds; every other present item can contribute at most one fewer.
        if (
            type(matched) is not int
            or type(items) is not int
            or not 0 <= items <= primary["manifest_items"]
            or not items * len(SEEDS) <= matched <= items + primary["manifest_items"] * (len(SEEDS) - 1)
            or not max(0, eligible[name] + eligible["trained"] - scheduled)
            <= matched
            <= min(eligible[name], eligible["trained"])
        ):
            raise ValueError
        effect, ci = (contrast["item_weighted"][key] for key in ("effect_pp", "ci95_pp"))
        if matched == scheduled:
            if (
                contrast["status"] != "complete"
                or not isinstance(ci, list)
                or len(ci) != 2
                or any(_number(n) is None or not -100 <= n <= 100 for n in (effect, *ci))
                or ci[0] >= ci[1]
            ):
                raise ValueError
            interpretation = "positive" if ci[0] > 0 else "adverse" if ci[1] < 0 else "inconclusive"
        else:
            if contrast["status"] != "incomplete" or effect is not None or ci is not None:
                raise ValueError
            interpretation = "incomplete"
        if contrast["interpretation"] != interpretation:
            raise ValueError
        positive = positive and interpretation == "positive"
        contrasts[name] = {"effect_pp": effect, "ci95_pp": ci}
    # The producer requires the entire final matrix, not just the two primary contrasts, to be complete.
    expected = "incomplete" if not complete else "superior" if positive else "not_shown"
    if decision != expected:
        raise ValueError
    return {
        "decision": decision,
        "track": _primary_track(root, report, summary, digests, notices),
        "trained": _display(arms[2]["model"]),
        "base": _display(arms[0]["model"]),
        "cohorts": cohorts,
        "contrasts": contrasts,
        "arms": {name: {key: primary["arms"][name][key] for key in ("passes", "scheduled")} for name in _PRIMARY_ARMS},
        "items": primary["manifest_items"],
    }


def _read_evaluation(root, notices):
    path = root / "primary_analysis.json"
    report = None if path.is_symlink() else _read_json(root, path, notices)
    digests = {} if report is not None else None
    summary = _read_json(root, root / "eval_summary.json", notices, digests)
    if report is None:
        primary = {"decision": "invalid" if path.exists() or path.is_symlink() else "missing"}
    else:
        try:
            primary = _primary_snapshot(root, report, summary, digests, notices)
        except (KeyError, OSError, TypeError, ValueError):
            primary = {"decision": "invalid"}
        except ImportError:
            notices.append("Cannot verify the registered final design without the project's ruamel.yaml dependency.")
            primary = {"decision": "invalid"}
    summary = _validated_summary(
        summary,
        "eval_summary.json",
        "tread-eval-summary/1",
        (_EVAL_SCHEMA, _END_REASONS_EVAL_SCHEMA, _LEGACY_EVAL_SCHEMA),
        notices,
    )
    if summary is not None:
        del summary["schema"]
        summary.pop("end_reasons", None)
        for arm in summary["arms"]:
            del arm["prompt_sha256"]
            arm["model"] = _display(arm["model"])
        for cell in summary["cells"]:
            del cell["n_pass"]
    return primary, _clean_json(summary)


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


_QUANTIZATION = {"gpt_oss_mxfp4": "MXFP4 MoE weights", "None": "none (unquantized)"}


def _serving(root, notices):
    """Served weights and precision of each final arm, from its launch record and the vLLM engine line staged beside it."""
    rows = []
    for arm in _PRIMARY_ARMS:
        record = _read_json(root, root / arm / "arm.json", notices)
        path = root / arm / "launch.json"
        launch = _read_json(root, path, notices)
        if record is None or launch is None:
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != record.get("launch_sha256"):
            notices.append(f"{arm}/launch.json: does not match the hash in arm.json. Serving details withheld.")
            continue
        argv = launch.get("server_argv")
        dtype = argv[argv.index("--dtype") + 1] if isinstance(argv, list) and "--dtype" in argv[:-1] else None
        engine = root / arm / "quantization.txt"
        quantization = (
            engine.read_text(encoding="utf-8").strip() if _within(root, engine) and engine.is_file() else None
        )
        rows.append(
            {
                "arm": arm,
                "model": _display(record.get("model")),
                "dtype": dtype,
                "quantization": _QUANTIZATION.get(quantization, quantization),
            }
        )
    return rows or None


def _overlap(root, notices):
    """D-102 disclosure: the final items that overlap training, and the pooled contrasts without those worlds."""
    worlds = _read_json(root, root / "contaminated-worlds.json", notices)
    rest = _read_json(root, root / "secondary_excluding_detected_overlap.json", notices)
    if worlds is None or rest is None:
        return None
    try:
        contrasts = {
            arm: {
                "effect_pp": c["item_weighted"]["effect_pp"],
                "ci95_pp": c["item_weighted"]["ci95_pp"],
                "interval": c["item_weighted"]["interval_method"],
            }
            for arm, c in rest["secondary"]["pooled"]["contrasts"].items()
        }
        return _clean_json(
            {
                "decision": worlds["decision"],
                "worlds": worlds["n_worlds"],
                "items": len({f["final_item"] for w in worlds["worlds"] for f in w["findings"]}),
                "excluded_pairs": rest["pooled_pairs"],
                "contrasts": contrasts,
            }
        )
    except (KeyError, TypeError, AttributeError):
        notices.append("Overlap files do not have the expected fields. Overlap disclosure unavailable.")
        return None


def _rate(count, total):
    return count / total if total else None


def _mechanism(root, notices):
    """Per-arm behavior: trap pass, reads, listings and tool calls per episode, final-answer and turn-cap rates."""
    rows, episodes, basis = [], None, None
    try:
        if decision := _read_json(root, root / "lfo-decision.json", notices):
            basis = "dev leave-family-out, trap and twin episodes"
            for arm, f in decision["funnel"].items():
                trap, per = decision["arms"][arm]["trap"]["pooled"], f["tool_calls_per_episode"]
                episodes = f["episodes"]
                rows.append(
                    {
                        "arm": arm,
                        "trap_pass": [trap["pass"], trap["n"]],
                        "read_file": per.get("read_file", 0),
                        "list_files": per.get("list_files", 0),
                        "tool_calls": sum(per.values()),
                        "final_answer": f["final_answer_rate"],
                        "turn_cap": f["turn_cap_rate"],
                    }
                )
        elif diag := _read_json(root, root / "funnel-diag.json", notices):
            basis = "final eval-out families, trap and twin episodes"
            for arm in _PRIMARY_ARMS:
                trap, both = (diag["cells"][f"cohort|eval-out|{variant}|{arm}|all"] for variant in ("trap", "both"))
                n, counts = both["n"], both["tool_counts"]
                episodes = n
                rows.append(
                    {
                        "arm": arm,
                        "trap_pass": [trap["research_correct"], trap["n"]],
                        "read_file": counts.get("read_file", 0) / n,
                        "list_files": counts.get("list_files", 0) / n,
                        "tool_calls": both["tool_calls_mean"],
                        "final_answer": _rate(both["final_answer"], n),
                        "turn_cap": _rate(both["end_turn_cap"], n),
                    }
                )
    except (KeyError, TypeError, AttributeError, ZeroDivisionError):
        notices.append("Mechanism summary does not have the expected fields. Mechanism panel unavailable.")
        return None
    return _clean_json({"basis": basis, "episodes": episodes, "rows": rows}) if rows else None


_RETENTION_STRATA = ("tools", "python", "instruction", "math_knowledge", "macro")


def _retention(root, notices):
    """The general:locked retention gate of a final candidate against its BF16 base."""
    data = _read_json(root, root / "general_summary.json", notices)
    if data is None:
        return None
    try:
        paired = {row["stratum"]: row for row in data["paired"]}
        arms = {arm["name"]: arm["model"] for arm in data["arms"]}
        caps = data["caps"]
        return _clean_json(
            {
                "set": data["set"],
                "baseline": _display(arms["baseline"]),
                "candidate": _display(arms["candidate"]),
                "verdict": caps["verdict"],
                "breached": caps["breached"],
                "critical_failures": caps["critical_failures"],
                "caps": {key: caps[key] for key in ("max_stratum_loss_pp", "max_macro_loss_pp")},
                "rows": [
                    {key: paired[name][key] for key in ("stratum", "n_items", "diff_pp", "ci_lo_pp", "ci_hi_pp")}
                    for name in _RETENTION_STRATA
                ],
            }
        )
    except (KeyError, TypeError, AttributeError):
        notices.append("general_summary.json does not have the expected fields. Retention panel unavailable.")
        return None


def _read_config(root, notices):
    """Method and base model from the training config the run was staged from (`config.yaml`)."""
    path = root / "config.yaml"
    if not _within(root, path) or not path.is_file():
        return None, None
    from ruamel.yaml import YAML, YAMLError  # noqa: PLC0415 — the project's YAML reader, only for staged configs

    try:
        config = YAML(typ="safe").load(path.read_text(encoding="utf-8"))
        algorithm = "Offline GRPO" if "advantage_method" in config else "SFT"
        lora = f" · LoRA r={config['lora_r']}, α={config['lora_alpha']}" if config.get("use_peft") else ""
        revision = config.get("model_revision")
        model = _display(config["model_name_or_path"])
        return f"{algorithm}{lora}", f"{model}@{revision[:8]}" if revision and "@" not in model else model
    except (OSError, UnicodeError, YAMLError, KeyError, TypeError, AttributeError):
        notices.append("config.yaml: could not read the training config. Method unavailable.")
        return None, None


_DECISION = re.compile(r"\| (D-([0-9]+)) \| ([0-9-]+) \| \*\*(.+?)\*\*")


def read_changelog(path, first, last):
    """Decisions D-<first>..D-<last>, in file order: id, date and the bold title line of each table row."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if (match := _DECISION.match(line)) and first <= int(match[2]) <= last:
            rows.append({"id": match[1], "date": match[3], "title": match[4]})
    return rows


def collect_overview(directory):
    """The track-level panels of one run (mechanism and retention) without reading its training logs."""
    root, notices = Path(directory).resolve(), []
    return {"mechanism": _mechanism(root, notices), "retention": _retention(root, notices)}


def collect_run(directory):
    """Return a JSON-ready run snapshot; missing or non-finite data is null."""
    root = Path(directory).resolve()
    notices = []
    states = _read_states(root, notices)
    if not states:
        notices.append("No readable trainer_state.json yet. Training curves update when Halo saves trainer state.")
    metrics, last, steps, max_steps = _read_training(states, notices)
    model, method = _find_metadata(root, states, notices)
    config_method, config_model = _read_config(root, notices)
    method, model = method or config_method, model or config_model
    runtime = last.get("train_runtime")
    if method is None or "train_runtime" not in last:
        logged_method, logged_runtime = _read_run_log(root, notices)
        method = method or logged_method
        if "train_runtime" not in last:
            runtime = logged_runtime
    primary, evaluation = _read_evaluation(root, notices)
    model = _display(model or primary.get("trained"))
    teacher = _read_json(root, root / "teacher_funnel.json", notices)
    return {
        "name": root.name or str(root),
        "model": model,
        "method": method,
        "steps": steps,
        "max_steps": max_steps,
        "wall_time_s": runtime,
        "metrics": metrics,
        "last": last,
        "primary": primary,
        "serving": _serving(root, notices) if "cohorts" in primary else None,
        "overlap": _overlap(root, notices) if "cohorts" in primary else None,
        "mechanism": _mechanism(root, notices),
        "retention": _retention(root, notices),
        "eval": evaluation,
        "teacher": _clean_json(
            _validated_summary(teacher, "teacher_funnel.json", "tread-teacher-funnel/1", _TEACHER_SCHEMA, notices)
        ),
        "completions": _read_completions(root, notices),
        "notices": notices,
    }
