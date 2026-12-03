"""Build or verify byte-identical panel files from public, pinned dataset revisions."""

import argparse
import ast
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Any
from urllib.request import urlopen

from pyarrow.parquet import read_table

from tread_quant.general.graders import IFEVAL_KINDS
from tread_quant.general.items import (
    DATA,
    DEFAULT_SEED,
    EVAL_SETTINGS,
    KNOWN_REPLAY_DERIVATIVES,
    MAX_TURNS,
    PANEL_SIZES,
    REPLAY,
    SCORER_FILES,
    SELECTION_SEED,
    digest,
    reject_replay_source,
    replay_sources,
)

_HUB = "https://huggingface.co"
_LICENSES = {"mit", "apache-2.0"}
_KNOWLEDGE_SUBJECTS = (
    "astronomy",
    "conceptual_physics",
    "high_school_european_history",
    "high_school_geography",
    "high_school_macroeconomics",
    "high_school_psychology",
    "human_aging",
    "management",
    "marketing",
    "philosophy",
    "sociology",
    "world_religions",
)


@dataclass(frozen=True)
class Source:
    hub_id: str | None
    revision: str
    license: str
    attribution: str
    path: str = ""

    @property
    def metadata_url(self) -> str:
        return f"{_HUB}/api/datasets/{self.hub_id}/revision/{self.revision}"


HUB_SOURCES = {
    "python": Source(
        "bigcode/humanevalpack",
        "9a41762f73a8cb23bb5811b73d5aab164efcf378",
        "mit",
        "HumanEvalFix (Muennighoff et al., 2023), adapted from HumanEval (Chen et al., 2021); "
        "https://arxiv.org/abs/2308.07124",
        "python/test-00000-of-00001.parquet",
    ),
    "ifeval": Source(
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        "apache-2.0",
        "Instruction-Following Evaluation for Large Language Models (Zhou et al., 2023); "
        "https://arxiv.org/abs/2311.07911",
        "ifeval_input_data.jsonl",
    ),
    "math": Source(
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "mit",
        "Grade School Math 8K (Cobbe et al., 2021); https://arxiv.org/abs/2110.14168",
        "main/test-00000-of-00001.parquet",
    ),
    "knowledge": Source(
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "mit",
        "Measuring Massive Multitask Language Understanding (Hendrycks et al., 2021); "
        "https://arxiv.org/abs/2009.03300",
        "all/test-00000-of-00001.parquet",
    ),
}
_AUTHORED = Source(None, "tread-general-authored/1", "apache-2.0", "Tread-Quant contributors (authored fixtures)")


def verify_hub_metadata(source: Source, meta: dict) -> None:
    """Require an exact, ungated public dataset pin with a permitted card license and no declared replay ancestry."""
    if source.hub_id is None or not re.fullmatch(r"[0-9a-f]{40}", source.revision):
        raise ValueError("Hub source requires a full lowercase revision")
    reject_replay_source(source.hub_id)
    if (
        (meta.get("id"), meta.get("sha"), meta.get("gated"), meta.get("private"))
        != (source.hub_id, source.revision, False, False)
        or meta.get("gated") is not False
        or meta.get("private") is not False
    ):
        raise ValueError(f"unverified, private or gated pin: {source.metadata_url}")
    card = meta.get("cardData") or {}
    licenses = card.get("license")
    if licenses != source.license and licenses != [source.license] or source.license not in _LICENSES:
        raise ValueError(f"unapproved redistribution license {licenses!r}: {source.metadata_url}")
    ancestry = card.get("source_datasets") or []
    if isinstance(ancestry, str):
        ancestry = [ancestry]
    for parent in ancestry:
        reject_replay_source(parent)


def _download(url: str) -> bytes:
    with urlopen(url, timeout=60) as response:
        return response.read()


def _source_rows(source: Source) -> list[dict]:
    verify_hub_metadata(source, json.loads(_download(source.metadata_url)))
    raw = _download(f"{_HUB}/datasets/{source.hub_id}/resolve/{source.revision}/{source.path}")
    return (
        read_table(io.BytesIO(raw)).to_pylist()
        if source.path.endswith(".parquet")
        else [json.loads(line) for line in raw.splitlines()]
    )


def _item(ident: str, stratum: str, prompt: str, grade: dict, component: str | None = None) -> dict:
    return {"item_id": ident, "stratum": stratum, "component": component, "prompt": prompt, "grade": grade}


def _repair_cases(test: str) -> list[dict]:
    # Convert only self-contained, equality-assertion unit tests with JSON-roundtrippable literals.
    check = next(n for n in ast.parse(test).body if isinstance(n, ast.FunctionDef) and n.name == "check")
    parameter = check.args.args[0].arg
    cases = []
    for node in check.body:
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        test_expr = node.test
        if len(test_expr.ops) != 1 or not isinstance(test_expr.ops[0], ast.Eq):
            continue
        call = test_expr.left
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id != parameter
            or call.keywords
        ):
            continue
        try:
            case = {
                "args": [ast.literal_eval(arg) for arg in call.args],
                "expected": ast.literal_eval(test_expr.comparators[0]),
            }
            if case == json.loads(json.dumps(case, allow_nan=False)) and case not in cases:
                cases.append(case)
        except (ValueError, TypeError):
            continue
    return cases


def _repair_rows(rows: list[dict]) -> list[dict]:
    items = []
    for row in rows:
        cases = _repair_cases(row["test"])
        if len(cases) < 3:
            continue
        task_id = row["task_id"]
        buggy = (row["prompt"] + row["buggy_solution"]).strip()
        prompt = (
            "Repair the Python module below without changing the public function signature. "
            "Return the complete corrected module in one ```python fenced block and no other text.\n\n"
            f"```python\n{buggy}\n```"
        )
        items.append(
            _item(
                f"repair-{task_id.split('/')[-1]}",
                "python",
                prompt,
                {
                    "entry_point": row["entry_point"],
                    "cases": cases,
                },
            )
        )
    return items


def _ifeval_rows(rows: list[dict]) -> list[dict]:
    return [
        _item(
            f"ifeval-{r['key']}",
            "instruction",
            r["prompt"],
            {
                "checks": [
                    {"kind": kind, **kwargs}
                    for kind, kwargs in zip(r["instruction_id_list"], r["kwargs"], strict=True)
                ]
            },
        )
        for r in rows
        if IFEVAL_KINDS.issuperset(r["instruction_id_list"]) and "http" not in r["prompt"].casefold()
    ]


def _schema_rows(rng: Random) -> list[dict]:
    rows = []
    for i in range(24):
        value, threshold = rng.sample(range(2, 90), 2)
        tag = f"R{rng.randrange(10**6):06d}"
        mode = i % 4
        if mode == 0:
            task = f"Record {tag} has {value} units; its minimum is {threshold}."
            fields = {"record": "string", "units": "integer", "meets_minimum": "boolean"}
            expected = {"record": tag, "units": value, "meets_minimum": value >= threshold}
            rule = "Set meets_minimum to whether units are at least the minimum."
        elif mode == 1:
            task = f"Parcel {tag} has stops numbered {value} then {threshold}."
            fields = {"parcel": "string", "stops": ["integer"]}
            expected = {"parcel": tag, "stops": [value, threshold]}
            rule = "Use an array of integers in the original order for stops."
        elif mode == 2:
            task = f"Route {tag} connects station {value} to station {threshold}."
            fields = {"route": "string", "legs": {"from": "integer", "to": "integer"}}
            expected = {"route": tag, "legs": {"from": value, "to": threshold}}
            rule = 'The legs object has exactly two keys: "from" and "to", with integer station numbers as values.'
        else:
            task = f"Batch {tag} started with {value} pieces and received {threshold} more."
            fields = {"batch": "string", "total": "integer"}
            expected = {"batch": tag, "total": value + threshold}
            rule = "Put the final total in total."
        types = ", ".join(
            f"{key} ({kind if isinstance(kind, str) else 'array' if isinstance(kind, list) else 'object'})"
            for key, kind in fields.items()
        )
        prompt = f"{task} {rule} Return only a JSON object, not Markdown, with exactly these keys: {types}."
        rows.append(
            _item(
                f"schema-{i:02d}",
                "instruction",
                prompt,
                {"checks": [{"kind": "schema", "fields": fields}, {"kind": "values", "expected": expected}]},
            )
        )
    return rows


def _tool_rows(rng: Random) -> list[dict]:
    rows = []
    fixtures = (
        ("currency_rate", "the four-decimal fictional currency rate", lambda n: f"{n // 10000}.{n % 10000:04d}"),
        ("unit_converter", "the calibrated conversion in millimetres as digits only", str),
        ("calendar_lookup", "the desk calendar's confirmation code", lambda n: f"CAL-{n}"),
        ("catalogue_search", "the catalogue's status reference", lambda n: f"STOCK-{n}"),
    )
    for i in range(72):
        tool, description, render = fixtures[i % 4]
        answer = render(rng.randrange(10000, 99999))
        mode = i // 4 % 3
        valid_key = f"{tool}-{i:02d}-{rng.randrange(100000, 999999)}"
        error_key = f"legacy-{i:02d}-{rng.randrange(100000, 999999)}" if mode == 2 else None
        if mode == 0:
            prompt = (
                f"For record {valid_key}, the supplied value for {description} is {answer}. Return just that value."
            )
            calls = []
        else:
            prompt = (
                f"Find {description} for record key {error_key or valid_key} using the native lookup. "
                "If the lookup gives a replacement key, retry with it. Return just the value, without explanation."
            )
            calls = ([{"key": error_key}] if error_key else []) + [{"key": valid_key}]
        rows.append(
            _item(
                f"tool-{i:02d}",
                "tools",
                prompt,
                {
                    "tool": tool,
                    "valid_key": valid_key,
                    "error_key": error_key,
                    "calls": calls,
                    "answer": answer,
                },
            )
        )
    return rows


def _partition(rows: list[dict], dev: int, locked: int, rng: Random) -> tuple[list[dict], list[dict]]:
    distinct = list({row["prompt"]: row for row in rows}.values())
    selected = rng.sample(distinct, dev + locked)
    return selected[:dev], selected[dev:]


def _build_parts(rng: Random) -> dict[str, tuple[list[dict], list[dict]]]:
    source = {name: _source_rows(pin) for name, pin in HUB_SOURCES.items()}
    math = [
        _item(
            f"gsm8k-{i:04d}",
            "math_knowledge",
            row["question"].strip() + "\n\nReturn only the exact numeric answer.",
            {"answer": row["answer"].rsplit("####", 1)[1].strip().replace(",", "")},
            "math",
        )
        for i, row in enumerate(source["math"])
    ]
    subjects: dict[str, list[dict]] = {name: [] for name in _KNOWLEDGE_SUBJECTS}
    for i, row in enumerate(source["knowledge"]):
        if row["subject"] in subjects and len(row["choices"]) == 4:
            choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
            subjects[row["subject"]].append(
                _item(
                    f"mmlu-{i:05d}",
                    "math_knowledge",
                    f"{row['question'].strip()}\n{choices}\n\nReturn only the letter A, B, C, or D.",
                    {"answer": "ABCD"[row["answer"]]},
                    "knowledge",
                )
            )
    knowledge: tuple[list[dict], list[dict]] = ([], [])
    for subject in subjects.values():
        for output, chosen in zip(knowledge, _partition(subject, 1, 2, rng), strict=True):
            output.extend(chosen)
    # Each fixed block of 12 has all four tools in each of the three decision modes.
    tool_rows = _tool_rows(rng)
    tools = (tool_rows[:24], tool_rows[24:])
    return {
        "python": _partition(_repair_rows(source["python"]), 24, 48, rng),
        "ifeval": _partition(_ifeval_rows(source["ifeval"]), 16, 32, rng),
        "schema": _partition(_schema_rows(rng), 8, 16, rng),
        "math": _partition(math, 12, 24, rng),
        "knowledge": knowledge,
        "tools": tools,
    }


def _file_entry(source: Source, rows: list[dict], raw: bytes) -> dict[str, Any]:
    entry = {
        **asdict(source),
        "selection_seed": SELECTION_SEED,
        "item_ids": [row["item_id"] for row in rows],
        "sha256": digest(raw),
    }
    if source.hub_id:
        entry["license_verification"] = {
            "api_url": source.metadata_url,
            "card_license": source.license,
            "gated": False,
            "private": False,
            "license_notice": "APACHE-2.0.txt"
            if source.license == "apache-2.0"
            else "tread_quant/general/data/NOTICES.txt",
        }
    return entry


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()


def build_files() -> dict[str, bytes]:
    parts = _build_parts(Random(SELECTION_SEED))
    files: dict[str, bytes] = {}
    entries: dict[str, dict] = {}
    for index, panel_set in enumerate(PANEL_SIZES):
        source_files, public = [], []
        for part, partition in parts.items():
            filename = f"{panel_set}.{part}.jsonl"
            rows = partition[index]
            files[filename] = _jsonl(rows)
            entries[filename] = _file_entry(HUB_SOURCES.get(part, _AUTHORED), rows, files[filename])
            source_files.append(filename)
            public.extend({"item_id": row["item_id"], "prompt": row["prompt"]} for row in rows)
        name = f"{panel_set}.jsonl"
        files[name] = _jsonl(public)
        entries[name] = {
            **_file_entry(
                Source(None, "tread-general-panel/1", "mixed: see source_files", "See source_files"),
                public,
                files[name],
            ),
            "source_files": source_files,
        }
    manifest = {
        "schema": "tread-general-panel/1",
        "files": entries,
        "settings": {"seeds": [DEFAULT_SEED], "num_samples": 1, "max_turns": MAX_TURNS, **EVAL_SETTINGS},
        "scoring_sha256": {name: digest((DATA.parent / name).read_bytes()) for name in SCORER_FILES},
        "adaptations": {
            "python": "Python repair prompts, faulty code and literal equality unit cases adapted from HumanEvalFix.",
            "ifeval": "Original prompt text, selected instruction IDs and parameters; Tread-Quant strict local graders.",
            "math": "GSM8K questions with an answer-only instruction, retaining only the normalized numeric target.",
            "knowledge": "MMLU questions with lettered choices and an answer-only instruction.",
        },
        "replay_check": {
            "result": "no known overlap at source level",
            "source_manifest_sha256": digest(REPLAY.read_bytes()),
            "blocked_hub_ids": replay_sources(),
            "blocked_derivatives": list(KNOWN_REPLAY_DERIVATIVES),
            "method": "Repo names/known aliases and declared card ancestry checked before download; "
            "not a content duplicate or pretraining contamination audit.",
        },
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if sum(map(len, files.values())) >= 1_000_000:
        raise ValueError("general retention panel exceeds the 1 MB budget")
    return files


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--check", action="store_true", help="Rebuild in memory and compare without writing")
    args = parser.parse_args(argv)
    files = build_files()
    if args.check:
        drift = [
            name
            for name, raw in files.items()
            if not (args.out / name).is_file() or (args.out / name).read_bytes() != raw
        ]
        if drift:
            raise SystemExit(f"panel files differ from the pinned rebuild: {', '.join(drift)}")
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, raw in files.items():
            (args.out / name).write_bytes(raw)
    print(  # noqa: T201 — CLI receipt
        f"{'Verified' if args.check else 'Wrote'} {len(files)} panel files ({sum(map(len, files.values()))} bytes)"
    )


if __name__ == "__main__":
    main()
