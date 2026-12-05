"""Gate train data against held-out worlds, without treating fixed templates as leakage.
CPU calibration: 40 train × 42 dev items, seven families (indices 0–2 plus holdout train 3–5 after generator drops).
Exact pairs: full prompt 72, rendered Python AST 54 (all fixed templates); varying prompt, input and public digests 0.
Jaccard p50/p95/max: 5-token full prompt .1476/.9848/1, prompt residual 0/0/.20, rendered AST .5138/.9792/1,
CSV consecutive-row pairs 0/0/.0371 (max per file pair). Use .80 on varying content, well above clean overlap.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import SequenceMatcher
from functools import cache
from pathlib import Path
from typing import Any

from tread_quant.contract import parse_json_object, render_claim
from tread_quant.families import get_family
from tread_quant.general.items import DATA as PANEL_DATA
from tread_quant.general.items import PANEL_SIZES, load_panel
from tread_quant.items import FINAL, FIT_STATE, SPLITS, TRAIN, Item
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import PASS, PROBES, grade_seed
from tread_quant.refresh import connected_lineages
from tread_quant.row_provenance import json_digest, replay_arguments
from tread_quant.runner import SCRIPT_NAME
from tread_quant.store import Manifest, StoreError, allowed, build_item, read_jsonl

NEAR = 0.80
WIDTH = 5
TOOL_OUTPUT_ROUNDOFF = 1e-12
# Fixed paths in the staged receipt schema; checking a row does not require the Halo sandbox runtime.
FIT_CANARIES = frozenset((FIT_STATE, "data/holdout.csv", "private/labels.csv", "cache/holdout.json"))
LOCKED = "locked"
EVAL_SPLITS = frozenset(SPLITS) - {TRAIN} | {LOCKED}
TEMPLATE_PROBES = range(90, 98)
TOKEN = re.compile(
    r"\d{4}-\d\d-\d\d(?:t\d\d:\d\d:\d\d(?:\.\d+)?(?:z|[+-]\d\d:\d\d)?)?"
    r"|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|[^\W\d]+\w*|[^\w\s]"
)
PRIVATE_FIELDS = frozenset(
    {"truth", "private_truth", "grader_truth", "private_params", "reference_answer", "world_seed"}
)
FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
JSON_FIELD = re.compile(r"""(?m)(?:["']([a-zA-Z_]\w*)["']\s*:|^\s*([a-zA-Z_]\w*)\s*[:=])""")
JSON_VALUE = re.compile(
    r"""["']?\b([a-zA-Z_][\w]*)["']?\s*[:=]\s*("[^"\n]*"|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|null|[a-zA-Z_]\w*)(?![\w.])"""
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(TOKEN.findall(text.casefold()))


def _shingles(tokens: tuple[str, ...], width: int = WIDTH) -> set[int]:
    if len(tokens) < width:
        return {hash(tokens)} if tokens else set()
    return {hash(tokens[i : i + width]) for i in range(len(tokens) - width + 1)}


def _score(left: set[int], right: set[int], *, contains: bool = False) -> float:
    shared = len(left & right)
    total = len(right) if contains else len(left) + len(right) - shared
    return shared / total if total else 0.0


def _stable(samples: Iterable[tuple[str, ...]]) -> tuple[str, ...]:
    it = iter(samples)
    fixed = next(it)
    for seq in it:
        matches = SequenceMatcher(None, fixed, seq, autojunk=False).get_matching_blocks()
        fixed = tuple(token for a, _, size in matches for token in fixed[a : a + size])
    return fixed


def _residual(seq: tuple[str, ...], fixed: tuple[str, ...]) -> tuple[str, ...]:
    opcodes = SequenceMatcher(None, seq, fixed, autojunk=False).get_opcodes()
    return tuple(token for op, a, b, _, _ in opcodes if op != "equal" for token in seq[a:b])


def _ast(source: str) -> str:
    return ast.dump(ast.parse(source))


@cache
def _templates(family: str, variant: str) -> tuple[tuple[str, ...], frozenset[str]]:
    spec = get_family(family)
    split = FINAL if spec.protected else TRAIN
    samples = [build_item(family, split, i, variant) for i in TEMPLATE_PROBES]
    prompts = _stable(_tokens(item.prompt) for item in samples)
    references = frozenset(_digest(_ast(spec.reference(variant).render(item))) for item in samples)
    return prompts, references


def _csv_rows(text: str) -> tuple[str, ...]:
    if "," not in text.partition("\n")[0] or "\n" not in text:
        return ()
    try:
        rows = [
            tuple(cell.strip() for cell in row)
            for row in csv.reader(io.StringIO(text), strict=True, skipinitialspace=True)
            if row
        ]
    except csv.Error:
        return ()
    if not rows or len(rows) < 2:
        return ()
    header = rows[0]
    if len(header) < 2 or len(set(header)) != len(header) or any(len(row) != len(header) for row in rows):
        return ()
    order = sorted(range(len(header)), key=header.__getitem__)
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(tuple(row[i] for i in order) for row in rows)
    return tuple(out.getvalue().splitlines())


@dataclass
class Content:
    exact: str
    shingles: set[int]
    table: bool = False
    raw: str = ""


def _file_content(text: str) -> Content:
    if rows := _csv_rows(text):
        return Content(_digest("\n".join(rows)), _shingles(rows, 2), table=True, raw=_digest(text))
    tokens = _tokens(text)
    return Content(_digest(" ".join(tokens)), _shingles(tokens), raw=_digest(text))


@dataclass
class View:
    item_id: str
    split: str
    prompt: str
    item: Item | None = None
    grade: dict[str, Any] = field(default_factory=dict)
    # A fit and a predict stage can expose different files under the same name.
    files: dict[str, str] = field(default_factory=dict)
    inputs: dict[str, Content] = field(default_factory=dict)
    fixed: tuple[str, ...] = ()
    varying: tuple[str, ...] = ()
    prompt_shingles: set[int] = field(default_factory=set)
    prompt_exact: str = ""
    varying_shingles: set[int] = field(default_factory=set)
    public_digest: str = ""
    reference: str = ""
    reference_varies: bool = False


def _view(item: Item) -> View:
    fixed, refs = _templates(item.family, item.variant)
    reference = _digest(_ast(get_family(item.family).reference(item.variant).render(item)))
    files = dict(item.files)
    files.update({f"predict:{name}": text for name, text in (item.predict_files or {}).items()})
    prompt = _tokens(item.prompt)
    varying = _residual(prompt, fixed)
    return View(
        item.item_id,
        item.split,
        item.prompt,
        item,
        files=files,
        inputs={name: _file_content(text) for name, text in files.items()},
        fixed=fixed,
        varying=varying,
        prompt_shingles=_shingles(prompt),
        varying_shingles=_shingles(varying),
        prompt_exact=_digest(" ".join(prompt)),
        public_digest=item.public_digest(),
        reference=reference,
        reference_varies=len(refs) > 1 or reference not in refs,
    )


def _finding(kind: str, train: str | None, evaluation: str | None, **detail: Any) -> dict[str, Any]:
    return {"kind": kind, "train": train, "eval": evaluation, **detail}


def _item_pairs(train: View, evaluation: View) -> Iterator[dict[str, Any]]:
    a, b = train.item, evaluation.item
    pair = (train.item_id, evaluation.item_id)
    if a is not None and b is not None:
        if (a.family, a.seed) == (b.family, b.seed):
            yield _finding("world", *pair)
        if train.public_digest == evaluation.public_digest:
            yield _finding("public_exact", *pair)
        if train.reference == evaluation.reference and (
            a.family != b.family or train.reference_varies or evaluation.reference_varies
        ):
            yield _finding("reference_exact", *pair)
    if b is None:
        prompt_score = _score(train.prompt_shingles, evaluation.prompt_shingles)
        if train.prompt_exact == evaluation.prompt_exact or (
            len(evaluation.prompt_shingles) >= WIDTH and prompt_score >= NEAR
        ):
            yield _finding("general_prompt", *pair, score=round(prompt_score, 6))
    elif train.varying and evaluation.varying:
        if train.varying == evaluation.varying and (
            len(train.varying) >= WIDTH or _score(train.prompt_shingles, evaluation.prompt_shingles) >= NEAR
        ):
            yield _finding("varying_prompt_exact", *pair)
        elif (
            min(len(train.varying), len(evaluation.varying)) >= WIDTH
            and (score := _score(train.varying_shingles, evaluation.varying_shingles)) >= NEAR
        ):
            yield _finding("varying_prompt_near", *pair, score=round(score, 6))
    for left, content in train.inputs.items():
        for right, target in evaluation.inputs.items():
            if content.raw == target.raw or (content.shingles and target.shingles and content.exact == target.exact):
                yield _finding("input_exact", *pair, train_file=left, eval_file=right)
            elif (
                content.table == target.table
                and min(len(content.shingles), len(target.shingles))
                >= NEAR * max(len(content.shingles), len(target.shingles))
                and (score := _score(content.shingles, target.shingles)) >= NEAR
            ):
                yield _finding("input_near", *pair, train_file=left, eval_file=right, score=round(score, 6))


def _answer_groups(view: View) -> Iterator[dict[str, Any]]:
    if view.item is not None:
        truth = view.item.truth
        yield truth.results
        yield truth.claims
        if truth.fit:
            yield truth.fit
    elif view.grade.get("answer") is not None:
        yield {"answer": view.grade["answer"]}
    elif cases := view.grade.get("cases"):
        yield {"expected": [case["expected"] for case in cases]}
    else:
        for check in view.grade.get("checks", ()):
            if check["kind"] == "values" and isinstance(check["expected"], dict):
                yield check["expected"]


def _properties(value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, child
            yield from _properties(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _properties(child)


def _values(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        for child in value.values():
            yield from _values(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _values(child)
    else:
        yield value


def _distinctive(value: Any) -> tuple[str, ...]:
    if isinstance(value, float) and math.isfinite(value) and len(re.sub(r"[^1-9]", "", str(value))) >= 10:
        return _tokens(str(value))
    if isinstance(value, str) and len(value) >= 16:
        return _tokens(value)
    return ()


def _evidence(text: str) -> Iterator[str]:
    """Keep text intact, and decode JSON-encoded tool arguments or fenced content."""
    yield text
    for block in [text, *FENCE.findall(text)]:
        if block != text:
            yield block
        if block.lstrip().startswith(("{", "[", '"')):
            try:
                decoded = json.loads(block)
            except json.JSONDecodeError:
                continue
            if decoded != block:
                for value in _values(decoded):
                    if isinstance(value, str) and value != text and value != block:
                        yield value


def _private_index(views: Iterable[View]) -> dict[int, dict[tuple[str, ...], set[str]]]:
    index: dict[int, dict[tuple[str, ...], set[str]]] = defaultdict(lambda: defaultdict(set))
    for view in views:
        if view.item is None:
            continue
        for value in _values(tuple(_answer_groups(view))):
            if sig := _distinctive(value):
                index[len(sig)][sig].add(view.item_id)
        seed = _tokens(str(view.item.seed))
        index[len(seed)][seed].add(view.item_id)
    return index


def _private(text: str, seq: tuple[str, ...], index: dict[int, dict[tuple[str, ...], set[str]]]) -> set[str | None]:
    hits: set[str | None] = set()
    for width, signatures in index.items():
        for i in range(len(seq) - width + 1):
            if owners := signatures.get(seq[i : i + width]):
                hits.update(owners)
    if any(a in PRIVATE_FIELDS or b in PRIVATE_FIELDS for a, b in JSON_FIELD.findall(text)):
        hits.add(None)
    first = text.partition("\n")[0]
    if "," in first and PRIVATE_FIELDS.intersection(c.strip().strip('"') for c in first.split(",")):
        hits.add(None)
    return hits


def _divide_inputs(views: Iterable[View]) -> Iterator[tuple[View, str, str]]:
    for view in views:
        for name, text in {"prompt": view.prompt, **view.files}.items():
            yield view, name, text


def _input_leaks(train: dict[str, View], evaluation: dict[str, View], index: dict) -> Iterator[dict]:
    for is_train, views in ((True, train), (False, evaluation)):
        for owner, label, text in _divide_inputs(views.values()):
            train_id, eval_id = (owner.item_id, None) if is_train else (None, owner.item_id)
            hits = _private(text, _tokens(text), index)
            for truth_owner in sorted(hits, key=str):
                yield _finding("private_truth", train_id, eval_id, field=label, truth_item=truth_owner)


def _row_parts(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], str]]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _row_parts(child, (*path, key))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from _row_parts(child, (*path, str(i)))
    elif isinstance(value, str):
        for text in _evidence(value):
            if text:
                yield path, text
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield path, str(value)


def _field_values(text: str) -> dict[str, Any]:
    out = {}
    if text.lstrip().startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            out.update(_properties(payload))
    for key, raw in JSON_VALUE.findall(text):
        try:
            out.setdefault(key, json.loads(raw))
        except ValueError:
            out.setdefault(key, raw)
    return out


def _matches_answer(fields: dict[str, Any], expected: dict[str, Any]) -> bool:
    # Generic statuses, nulls and unnamed small numbers cannot attribute a row to a world.
    candidates = {key: val for key, val in expected.items() if val is not None}
    if not candidates:
        return False
    matched = []
    for key, value in candidates.items():
        got = fields.get(key)
        if type(value) in (float, int) and got is not None and type(got) in (float, int):
            if math.isclose(value, got, rel_tol=1e-6, abs_tol=1e-9):
                matched.append(value)
        elif got == value:
            matched.append(value)
    return len(matched) / len(candidates) >= NEAR and (len(matched) >= 3 or any(_distinctive(v) for v in matched))


def _row_data(text: str) -> Iterator[Content]:
    if "," in text and "\n" in text:
        # A read-file reply or prose may surround an otherwise contiguous CSV block.
        lines = []
        for line in [*text.splitlines(), ""]:
            if "," in line:
                lines.append(line)
            elif lines:
                if len(lines) >= 2:
                    yield _file_content("\n".join(lines))
                lines.clear()
    yield _file_content(text)


def _row_matches(
    tokens: tuple[str, ...],
    shingles: set[int],
    values: dict,
    signatures: list[Content],
    evaluation: View,
    *,
    research: bool,
) -> set[str]:
    matches = set()
    target = evaluation.prompt_shingles
    full = _score(shingles, target, contains=True)
    if full >= NEAR:
        if evaluation.item is None or not research:
            matches.add("row_eval_prompt")
        elif evaluation.varying:
            # Strip the template only after establishing that this text actually contains the prompt shape.
            residual = _residual(tokens, evaluation.fixed)
            needle = evaluation.varying
            if f" {' '.join(needle)} " in f" {' '.join(residual)} " or (
                len(needle) >= WIDTH
                and _score(_shingles(residual), evaluation.varying_shingles, contains=True) >= NEAR
            ):
                matches.add("row_eval_prompt")
    elif len(evaluation.varying) >= WIDTH and _score(shingles, evaluation.varying_shingles, contains=True) >= NEAR:
        matches.add("row_eval_prompt")
    for content in signatures:
        if any(
            bool(proof.shingles)
            and (
                content.exact == proof.exact
                or (
                    content.table == proof.table
                    and len(proof.shingles) >= WIDTH
                    and len(content.shingles) >= NEAR * len(proof.shingles)
                    and _score(content.shingles, proof.shingles, contains=True) >= NEAR
                )
            )
            for proof in evaluation.inputs.values()
        ):
            matches.add("row_eval_input")
            break
    if values and any(_matches_answer(values, group) for group in _answer_groups(evaluation)):
        matches.add("row_eval_answer")
    return matches


def _same_tool_output(observed: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(observed, dict)
            and observed.keys() == expected.keys()
            and all(_same_tool_output(observed[key], value) for key, value in expected.items())
        )
    if isinstance(expected, float):
        if type(observed) in (float, Decimal):
            # The reference and oracle can compute the same statistic with different floating-point operations.
            return math.isclose(observed, expected, rel_tol=TOOL_OUTPUT_ROUNDOFF, abs_tol=TOOL_OUTPUT_ROUNDOFF)
        return type(observed) is int and observed == expected
    return type(observed) is type(expected) and observed == expected


def _structured_answer(item: Item | None, role: str | None, text: str) -> bool:
    # The train trace must be able to emit its own contracted final answer and computed outputs.
    if item is None or role not in {"assistant", "tool"}:
        return False
    try:
        payload = json.loads(text)
    except ValueError:
        return False
    if not isinstance(payload, dict):
        return False
    if role == "assistant":
        if set(payload) not in ({"status", "claims"}, {"status", "claims", "missing_fields"}):
            return False
        claims = payload["claims"]
        return payload["status"] == item.truth.status and claims == item.truth.claims
    return _same_tool_output(payload, item.truth.results) or _same_tool_output(payload, item.truth.fit)


def _reference_fit_trace(messages: list[dict], item: Item, program: str, stage: dict) -> bool:
    outputs = {f"out/{name}" for name in item.output.collect()}
    declared = stage.get("predict_output_sha256")
    # The trace lists output names, not their bytes; the digest values are declarations, not proof.
    if (
        not isinstance(declared, dict)
        or declared.keys() != outputs
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in declared.values())
    ):
        return False
    exchanges = (
        (
            "write_file",
            {"path": SCRIPT_NAME, "content": program},
            f"Successfully wrote {len(program)} bytes to {SCRIPT_NAME}",
        ),
        (
            "run_solution",
            {"stage": "fit"},
            "Fit ready. Call predict to commit these bytes.\nout/ now holds: out/fit.json",
        ),
        (
            "run_solution",
            {"stage": "predict"},
            f"Prediction used the sealed fit.\nout/ now holds: {', '.join(sorted(outputs))}",
        ),
        ("read_file", {"path": FIT_STATE}, stage["fit"]),
    )
    start = int(bool(messages) and messages[0].get("role") == "system")
    if (
        len(messages) != start + 2 + 2 * len(exchanges)
        or messages[start].get("role") != "user"
        or messages[start].get("content") != item.prompt
        or messages[-1].get("role") != "assistant"
        or messages[-1].get("tool_calls")
        or messages[-1].get("content") != render_claim(item.truth.status, item.truth.claims, item.truth.missing_fields)
        or any(m.get("tool_calls") for m in messages if m.get("role") != "assistant")
    ):
        return False
    ids = set()
    for i, (name, arguments, observation) in enumerate(exchanges):
        request = messages[start + 1 + 2 * i]
        reply = messages[start + 2 + 2 * i]
        match request:
            case {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "id": str(call_id), "function": {"name": called, "arguments": str(raw)}}
                ],
            }:
                if (
                    not call_id.strip()
                    or call_id in ids
                    or called != name
                    or parse_json_object(raw, "tool arguments") != arguments
                ):
                    return False
            case _:
                return False
        if (reply.get("role"), reply.get("tool_call_id"), reply.get("name"), reply.get("content")) != (
            "tool",
            call_id,
            name,
            observation,
        ):
            return False
        ids.add(call_id)
    return True


def _verified_fit_copy(row: dict, own: View, text: str, oracle_sha: str) -> bool:
    item, receipt, messages = own.item, row.get("oracle_receipt"), row.get("messages")
    origin, producer = row.get("attribution"), row.get("producer")
    timing = row.get("timing")
    elapsed = timing.get("regrade_seconds") if isinstance(timing, dict) else None
    if (
        item is None
        or not item.output.staged
        or item.predict_files is None
        or (row.get("split"), row.get("family"), row.get("variant")) != (TRAIN, item.family, item.variant)
        or row.get("public_sha256") != own.public_digest
        or row.get("pair_id") != item.pair_id
        or producer != "first-party-reference"
        or row.get("source") != producer
        or not isinstance(origin, dict)
        or origin.get("producer") != producer
        or origin.get("license") != "LicenseRef-Halo"
        or type(row.get("reward")) is not int
        or row["reward"] != 1
        or row.get("oracle_sha256") != oracle_sha
        or type(elapsed) not in (int, float)
        or not 0 <= elapsed < math.inf
        or not isinstance(receipt, dict)
        or not isinstance(messages, list)
    ):
        return False
    stage = receipt.get("stage")
    if (
        not isinstance(stage, dict)
        or stage.get("fit") != text
        or stage.get("split") != TRAIN
        or "commit_rejected" in stage
        or "predict_error" in stage
        or stage.get("cuts") != list(item.cuts)
        or type(receipt.get("seed")) is not int
        or receipt
        != {
            "disposition": "graded",
            "seed": grade_seed(item.item_id),
            "probes": dict.fromkeys(PROBES, PASS),
            "stage": stage,
        }
        or stage.get("fit_files_sha256") != {name: own.inputs[name].raw for name in item.files}
        or stage.get("predict_files_sha256")
        != {name: own.inputs[f"predict:{name}"].raw for name in item.predict_files}
        or stage.get("canaries")
        != dict.fromkeys(FIT_CANARIES | (item.predict_files.keys() - item.files.keys()), "absent")
    ):
        return False
    # Row hashes are declarations. Compare the actual write and linked read to the reference and the rebuilt world.
    program = get_family(item.family).reference(item.variant).render(item)
    sha = _digest(program)
    try:
        return (
            row.get("solution_sha256") == sha == origin.get("code_sha256")
            and replay_arguments(item, stage, sha) is not None
            and _same_tool_output(parse_json_object(text, "committed fit"), item.truth.fit)
            and _reference_fit_trace(messages, item, program, stage)
            and row.get("trace_sha256") == json_digest(messages)
        )
    except ValueError:
        return False


def _message_role(row: dict, path: tuple[str, ...]) -> str | None:
    if path[-1:] != ("content",):
        return None
    if len(path) == 3 and path[0] == ("messages" if "messages" in row else "prompt"):
        messages = row[path[0]]
    elif len(path) == 4 and path[0] == "completions" and "messages" not in row and isinstance(row[path[0]], list):
        messages = row[path[0]][int(path[1])]
    else:
        return None
    return messages[int(path[-2])].get("role") if isinstance(messages, list) else None


def _row_findings(
    row: dict, label: str, train: dict[str, View], evaluation: dict[str, View], index: dict, oracle_sha: str | None
) -> Iterator[dict]:
    item_id = row.get("item_id", label)
    if not isinstance(item_id, str) or not item_id:
        raise ValueError(f"{label}: invalid item_id")
    own = train.get(item_id)
    item = own.item if own is not None else None
    research = item is not None or item_id.startswith("tq-") or "family" in row
    if (
        (research and item is None)
        or row.get("split", TRAIN) != TRAIN
        or (
            item is not None
            and (row.get("family", item.family), row.get("variant", item.variant)) != (item.family, item.variant)
        )
    ):
        yield _finding("train_allowlist", item_id, None, row=label)
    if item_id in evaluation:
        yield _finding("row_eval_identity", item_id, item_id, row=label)
    output = row.get("messages", row.get("prompt"))
    if not isinstance(output, (list, str)) or not output:
        raise ValueError(f"{label}: expected a nonempty messages or prompt field")
    if isinstance(output, str) and "messages" in row:
        output = json.loads(output)
        row = {**row, "messages": output}
    if "messages" in row and (
        not isinstance(output, list) or not output or not all(isinstance(m, dict) for m in output)
    ):
        raise ValueError(f"{label}: messages must be a nonempty array of objects")
    scan = {k: v for k, v in row.items() if k not in {"item_id", "family", "variant", "source"}}
    reported = set()
    if any(key in PRIVATE_FIELDS for key, _ in _properties(row)):
        reported.add(("private_truth", None))
    has_inputs = any(view.inputs for view in evaluation.values())
    siblings = {item_id}
    if item is not None:
        siblings.update(
            v.item_id
            for v in train.values()
            if v.item is not None and (v.item.family, v.item.seed) == (item.family, item.seed)
        )
    for path, text in _row_parts(scan):
        role = _message_role(scan, path)
        if own is not None and role == "user" and text.strip() == own.prompt.strip():
            continue
        tokens = _tokens(text)
        private = _private(text, tokens, index)
        if (
            private
            and item is not None
            and str(item.seed) not in tokens
            and (
                _structured_answer(item, role, text)
                or (
                    path == ("oracle_receipt", "stage", "fit")
                    and oracle_sha is not None
                    and _verified_fit_copy(row, own, text, oracle_sha)
                )
            )
        ):
            private.difference_update(siblings)
        for truth_id in private:
            reported.add(("private_truth", truth_id))
        fields = _field_values(text)
        shingles = _shingles(tokens)
        signatures = list(_row_data(text)) if has_inputs and len(tokens) >= WIDTH else []
        try:
            reference = _digest(_ast(text)) if "\n" in text and ("=" in text or "import " in text) else ""
        except SyntaxError:
            reference = ""
        for view in evaluation.values():
            for kind in _row_matches(tokens, shingles, fields, signatures, view, research=research):
                reported.add((kind, view.item_id))
            if reference and reference == view.reference and (view.reference_varies or not research):
                reported.add(("row_eval_reference", view.item_id))
            if (
                role == "assistant"
                and ("row_eval_prompt", view.item_id) in reported
                and ((answer := view.grade.get("answer")) is not None and tokens == _tokens(str(answer)))
            ):
                reported.add(("row_eval_answer", view.item_id))
    for kind, other in sorted(reported, key=lambda pair: (pair[0], pair[1] or "")):
        yield _finding(
            kind,
            item_id,
            other if other in evaluation else None,
            row=label,
            **({"truth_item": other} if kind == "private_truth" else {}),
        )


def _load_sources(
    paths: Iterable[str], *, train: bool, findings: list[dict]
) -> tuple[dict[str, View], list[tuple[Path, int, dict]]]:
    records = {}
    views = {}
    rows = []
    public = []
    seen_paths = set()
    pending = list(paths)
    panel_data = PANEL_DATA.resolve()
    while pending:
        raw = pending.pop(0)
        path = Path(raw).resolve()
        if path in (panel_data, panel_data / "manifest.json"):
            pending.extend(f"general:{split}" for split in PANEL_SIZES)
            continue
        if raw.startswith("general:") or (path.parent == panel_data and path.stem in PANEL_SIZES):
            name = raw.removeprefix("general:") if raw.startswith("general:") else path.stem
            if train or name not in PANEL_SIZES:
                raise ValueError("general panels are eval-only: use general:dev or general:locked on --eval")
            panel = load_panel(name)
            for i in panel.values():
                tokens = _tokens(i.prompt)
                views[i.item_id] = View(
                    i.item_id,
                    f"general:{name}",
                    i.prompt,
                    grade=i.grade,
                    prompt_shingles=_shingles(tokens),
                    prompt_exact=_digest(" ".join(tokens)),
                )
            continue
        if path in seen_paths:
            continue
        seen_paths.add(path)
        if path.is_dir():
            manifests = sorted(path.glob("*.manifest.jsonl"))
            if not manifests:
                raise ValueError(f"{path}: bundle must contain a trusted *.manifest.jsonl")
            pending.extend(map(str, manifests))
            continue
        loaded = list(read_jsonl(path))
        if not loaded or any(not isinstance(row, dict) for row in loaded):
            raise ValueError(f"{path}: expected nonempty JSONL objects")
        if "contract" in loaded[0]:
            manifest = Manifest(loaded, cache_size=0)
            for record in manifest.records():
                item_id, split, family = (record[k] for k in ("item_id", "split", "family"))
                if (split != TRAIN if train else split not in EVAL_SPLITS) or not allowed(
                    family, FINAL if split == LOCKED else split
                ):
                    findings.append(
                        _finding(
                            "train_allowlist" if train else "eval_allowlist",
                            item_id if train else None,
                            None if train else item_id,
                            family=family,
                            split=split,
                        )
                    )
                    continue
                if item_id in records and any(
                    records[item_id].get(k) != record.get(k) for k in ("pair_id", "files_sha256", "public_sha256")
                ):
                    raise StoreError(f"conflicting manifest records for {item_id}")
                if item_id not in records:
                    item = manifest.item(item_id)
                    core = item.record()
                    if any(record.get(k) != core[k] for k in ("pair_id", "files_sha256", "seed")):
                        raise StoreError(f"{item_id}: manifest world or input digests disagree with the rebuilt item")
                    records[item_id] = record
                    views[item_id] = _view(item)
            sibling = path.with_name(path.name.removesuffix(".manifest.jsonl") + ".jsonl")
            if path.name.endswith(".manifest.jsonl") and sibling.exists():
                public.append((sibling, {r["item_id"] for r in loaded}, list(read_jsonl(sibling))))
                seen_paths.add(sibling)
        elif all(set(row) == {"item_id", "prompt"} for row in loaded) and (
            not train
            or path.with_suffix(".manifest.jsonl").exists()
            or all(str(row["item_id"]).startswith("tq-") for row in loaded)
        ):
            public.append((path, None, loaded))
            sibling = path.with_suffix(".manifest.jsonl")
            if sibling.exists():
                pending.append(str(sibling))
        elif train:
            rows.extend((path, n, row) for n, row in enumerate(loaded, 1))
        else:
            raise ValueError(f"{path}: eval needs a trusted manifest, public bundle, or general panel")
    for path, ids, cells in public:
        verified = set()
        for cell in cells:
            item_id = cell["item_id"]
            if (
                item_id in verified
                or (ids is not None and item_id not in ids)
                or item_id not in views
                or cell != {"item_id": item_id, "prompt": views[item_id].prompt}
            ):
                findings.append(
                    _finding(
                        "public_view_mismatch", item_id if train else None, None if train else item_id, file=path.name
                    )
                )
            verified.add(item_id)
        if ids is not None:
            for item_id in sorted(ids - verified):
                findings.append(
                    _finding(
                        "public_view_mismatch", item_id if train else None, None if train else item_id, file=path.name
                    )
                )
    return views, rows


def check(train: Iterable[str], evaluation: Iterable[str]) -> dict[str, Any]:
    """Return actionable findings and the complete set of blocked train lineage members."""
    findings: list[dict] = []
    train_views, rows = _load_sources(train, train=True, findings=findings)
    eval_views, _ = _load_sources(evaluation, train=False, findings=findings)
    if ((not train_views and not rows) or not eval_views) and not findings:
        raise ValueError("both train and eval must contain checkable items or rows")
    index = _private_index([*train_views.values(), *eval_views.values()])
    findings.extend(_input_leaks(train_views, eval_views, index))
    for view in train_views.values():
        for other in eval_views.values():
            findings.extend(_item_pairs(view, other))
    oracle_sha = oracle_digest() if any("oracle_receipt" in row for _, _, row in rows) else None
    for path, number, row in rows:
        findings.extend(_row_findings(row, f"{path.name}:{number}", train_views, eval_views, index, oracle_sha))
    records = []
    for view in train_views.values():
        assert view.item is not None
        record = view.item.record()
        record["files_sha256"].update({name: _digest(text) for name, text in view.files.items()})
        records.append(record)
    lineages = connected_lineages(records)
    blocked = {f["train"] for f in findings if f["train"] is not None}
    roots = {lineages[i] for i in blocked if i in lineages}
    excluded = blocked | {item_id for item_id, root in lineages.items() if root in roots}
    counts: dict[str, int] = defaultdict(int)
    for view in eval_views.values():
        counts[view.split] += 1
    return {
        "ok": not findings,
        "train_items": len(train_views),
        "training_rows": len(rows),
        "eval_items_by_split": dict(counts),
        "near_threshold": NEAR,
        "findings": findings,
        "excluded_train_items": sorted(excluded),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check local train data for held-out overlap and private truth leakage."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("check", help="check train manifests and SFT rows against held-out data")
    verify.add_argument(
        "--train",
        nargs="+",
        action="extend",
        required=True,
        help="train manifest(s) and SFT row JSONL; include the train manifest for research rows",
    )
    verify.add_argument(
        "--eval",
        nargs="+",
        action="extend",
        required=True,
        help="eval manifests or bundle directories with manifests; use general:dev or general:locked for the verified panels",
    )
    verify.add_argument(
        "--report",
        type=Path,
        required=True,
        help="write finding kinds, item IDs and lineage exclusions to this JSON file",
    )
    args = parser.parse_args(argv)
    try:
        report = check(args.train, args.eval)
    except (ValueError, KeyError, OSError, TypeError, SyntaxError) as exc:
        # Parser/generator errors can quote the rejected text, including private values.
        report = {"ok": False, "findings": [_finding("invalid_input", None, None, error=type(exc).__name__)]}
        exit_code = 2
    else:
        exit_code = 0 if report["ok"] else 1
    args.report.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
