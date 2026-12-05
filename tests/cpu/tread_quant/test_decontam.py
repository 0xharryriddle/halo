"""The decontamination gate distinguishes shared task templates from shared worlds."""

import csv
import io
import json
import math
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tread_quant import decontam
from tread_quant.decontam import check
from tread_quant.families import get_family
from tread_quant.general.items import Item as GeneralItem
from tread_quant.generate import generate
from tread_quant.items import CLEAN_TWIN, FIT_STATE, TRAP, Item, OutputSpec, Truth
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import PASS, PROBES, grade_seed
from tread_quant.row_provenance import IDENTITY_FIELDS, episode_evidence, json_digest
from tread_quant.runner import script_digest
from tread_quant.store import build_item, read_jsonl, write_jsonl


def _gate(tmp_path, train, evaluation, *, code):
    report = tmp_path / "check.json"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "tread_quant.decontam",
            "check",
            "--train",
            *map(str, train),
            "--eval",
            *map(str, evaluation),
            "--report",
            str(report),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == code, run.stderr
    return json.loads(report.read_text())


def _manifest(path, *items):
    write_jsonl(path, (i.record() for i in items))
    return path


@pytest.fixture
def toy_panels(monkeypatch):
    panels = {"dev": {}, "locked": {}}
    for name, prompt in (
        ("dev", "What unit does this toy barometer use?"),
        ("locked", "Name the missing note in this toy melody."),
        ("locked", "How many sleeves are shown on the drawing?"),
    ):
        item = GeneralItem(f"fixture-{name}-{len(panels[name])}", "instruction", None, prompt, {})
        panels[name][item.item_id] = item
    monkeypatch.setattr(decontam, "load_panel", panels.__getitem__)
    return panels


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("worlds")
    for split in ("train", "dev", "final", "fresh"):
        generate(out, split, 1, salt="test-decontam")
    return out


def test_disjoint_generated_worlds_and_both_retention_panels_pass(tmp_path, generated, toy_panels):
    train = generated / "train.manifest.jsonl"
    evaluation = [generated / f"{s}.manifest.jsonl" for s in ("dev", "final", "fresh")]
    report = _check_in_process(tmp_path, [train], [*evaluation, "general:dev", "general:locked"], code=0)
    assert report["ok"]
    assert report["findings"] == []
    assert report["eval_items_by_split"] == {
        "dev": 14,
        "final": 20,
        "fresh": 20,
        "general:dev": 1,
        "general:locked": 2,
    }


def test_twin_relabelled_into_train_has_cross_split_world_identity(tmp_path):
    dev = build_item("signal-timing", "dev", 2, TRAP)
    family = get_family(dev.family)
    twin = family.build(dev.seed, CLEAN_TWIN, "train")
    report = _gate(tmp_path, [_manifest(tmp_path / "tr.jsonl", twin)], [_manifest(tmp_path / "ev.jsonl", dev)], code=1)
    assert any(
        f["kind"] == "world" and f["train"] == twin.item_id and f["eval"] == dev.item_id for f in report["findings"]
    )


def test_allowlists_reject_dev_and_protected_train_records(tmp_path):
    dev = build_item("signal-timing", "dev", 0, TRAP)
    protected = build_item("corporate-actions", "final", 0, TRAP, salt="test-decontam")
    bad = replace(protected, split="train")
    report = _gate(
        tmp_path, [_manifest(tmp_path / "tr.jsonl", dev, bad)], [_manifest(tmp_path / "ev.jsonl", protected)], code=1
    )
    assert {f["train"] for f in report["findings"] if f["kind"] == "train_allowlist"} == {dev.item_id, bad.item_id}


def _insert_train(monkeypatch, train):
    family = get_family(train.family)
    original = family.build
    monkeypatch.setattr(
        family,
        "build",
        lambda seed, variant, split: (
            train
            if (seed, variant, split) == (train.seed, train.variant, train.split)
            else original(seed, variant, split)
        ),
    )


def _check_in_process(tmp_path, train, evaluation, *, code=1):
    report = tmp_path / "check.json"
    args = ["check", "--train", *map(str, train), "--eval", *map(str, evaluation), "--report", str(report)]
    assert decontam.main(args) == code
    return json.loads(report.read_text())


@pytest.mark.parametrize(
    "plant, expected",
    [
        ("prompt", "varying_prompt_exact"),
        ("reference", "reference_exact"),
        ("tape", "input_exact"),
        ("near-tape", "input_near"),
        ("predict-tape", "input_exact"),
        ("public", "public_exact"),
    ],
)
def test_planted_cross_world_collisions(tmp_path, monkeypatch, plant, expected):
    dev = build_item("signal-timing", "dev", 4, TRAP)
    train = build_item("signal-timing", "train", 5, TRAP)
    if plant == "prompt":
        train = replace(train, prompt=dev.prompt.replace("\n", "\n  "))
    elif plant == "reference":
        family = get_family(train.family)
        ref = family.reference(TRAP)
        original = type(ref).render
        monkeypatch.setattr(
            type(ref),
            "render",
            lambda self, item: (
                "# harmless formatting\n" + original(self, dev)
                if item.item_id == train.item_id
                else original(self, item)
            ),
        )
    elif plant in ("tape", "near-tape", "predict-tape"):
        tape = next(iter(dev.files.values()))
        cells = list(csv.reader(io.StringIO(tape)))
        if plant == "near-tape":
            cells[5][1] = "999999.000012"
        out = io.StringIO()
        csv.writer(out).writerows([list(reversed(row)) for row in cells])
        file = {"renamed.tape": out.getvalue()}
        train = replace(train, predict_files=file) if plant == "predict-tape" else replace(train, files=file)
    else:
        train = replace(train, prompt=dev.prompt, files=dev.files)
    _insert_train(monkeypatch, train)
    report = _check_in_process(
        tmp_path, [_manifest(tmp_path / "tr.jsonl", train)], [_manifest(tmp_path / "ev.jsonl", dev)]
    )
    assert any(
        f["kind"] == expected and f["train"] == train.item_id and f["eval"] == dev.item_id for f in report["findings"]
    )


def test_a_collision_excludes_the_transitive_train_lineage(tmp_path, monkeypatch):
    dev = build_item("signal-timing", "dev", 4, TRAP)
    first = build_item("signal-timing", "train", 0, TRAP)
    twin = build_item(first.family, "train", 0, CLEAN_TWIN)
    far = build_item(first.family, "train", 1, TRAP)
    first = replace(first, files=dev.files)
    far = replace(far, files={"same-under-an-alias.csv": next(iter(twin.files.values()))})
    _insert_train(monkeypatch, first)
    _insert_train(monkeypatch, far)
    report = _check_in_process(
        tmp_path, [_manifest(tmp_path / "tr.jsonl", first, twin, far)], [_manifest(tmp_path / "ev.jsonl", dev)]
    )
    assert report["excluded_train_items"] == sorted((first.item_id, twin.item_id, far.item_id))


@pytest.mark.parametrize("location", ["input", "training-row"])
def test_private_truth_value_is_caught_without_echoing_the_value(tmp_path, monkeypatch, location):
    train = build_item("return-algebra", "train", 3, TRAP)
    dev = build_item("return-algebra", "dev", 8, TRAP)
    secret = repr(train.truth.results["total_return"])
    paths = []
    if location == "input":
        train = replace(train, files={**train.files, "data/example.txt": f"An unrelated sentence. {secret}"})
        _insert_train(monkeypatch, train)
    else:
        rows = tmp_path / "sft.jsonl"
        write_jsonl(
            rows,
            [
                {
                    "item_id": train.item_id,
                    "messages": [
                        {"role": "user", "content": train.prompt},
                        {"role": "assistant", "thinking": f"This was precomputed: {secret}", "content": "Example"},
                    ],
                }
            ],
        )
        paths.append(rows)
    report = _check_in_process(
        tmp_path, [_manifest(tmp_path / "tr.jsonl", train), *paths], [_manifest(tmp_path / "ev.jsonl", dev)]
    )
    assert any(f["kind"] == "private_truth" and f["train"] == train.item_id for f in report["findings"])
    assert secret not in json.dumps(report)


@pytest.mark.parametrize("scope", ["quant", "general:locked"])
def test_replay_rejects_an_eval_prompt_embedded_in_a_message(tmp_path, scope, toy_panels):
    if scope == "quant":
        item = build_item("signal-timing", "dev", 0, CLEAN_TWIN)
        evaluation = _manifest(tmp_path / "ev.jsonl", item)
    else:
        item = next(iter(toy_panels["locked"].values()))
        evaluation = scope
    rows = tmp_path / "replay.jsonl"
    write_jsonl(
        rows,
        [
            {
                "item_id": "replay:test:example",
                "source": "replay:test",
                "messages": [
                    {"role": "user", "content": "Read the following example:\n\n" + item.prompt + "\n\nNow comment."}
                ],
            }
        ],
    )
    report = _check_in_process(tmp_path, [rows], [evaluation], code=1)
    assert not report["ok"]
    assert any(f["kind"] == "row_eval_prompt" and f["eval"] == item.item_id for f in report["findings"])


def test_genuine_train_claim_is_allowed_but_other_items_answers_are_not(tmp_path):
    a = build_item("return-algebra", "train", 3, TRAP)
    b = build_item("return-algebra", "dev", 8, TRAP)
    rows = tmp_path / "sft.jsonl"
    train, evaluation = _manifest(tmp_path / "tr.jsonl", a), _manifest(tmp_path / "ev.jsonl", b)
    for item, code in ((a, 0), (b, 1)):
        final = json.dumps({"status": item.truth.status, "claims": item.truth.claims})
        write_jsonl(
            rows,
            [
                {
                    "item_id": a.item_id,
                    "messages": [{"role": "user", "content": a.prompt}, {"role": "assistant", "content": final}],
                }
            ],
        )
        report = _gate(tmp_path, [train, rows], [evaluation], code=code)
        if code:
            assert any(f["kind"] == "row_eval_answer" and f["eval"] == b.item_id for f in report["findings"])


@pytest.mark.parametrize("case", ["roundoff", "outside", "wrong-shape", "foreign-train", "foreign-eval"])
def test_tool_output_roundoff_exemption_is_limited_to_its_own_world(tmp_path, monkeypatch, case):
    item = build_item("signal-timing", "train", 0, CLEAN_TWIN)
    twin = build_item("signal-timing", "train", 0, TRAP)
    dev = build_item("signal-timing", "dev", 8, CLEAN_TWIN)
    value = item.truth.results["annual_return"]
    payload = item.truth.results | {"annual_return": math.nextafter(value, math.inf)}
    train = [item, twin]
    foreign_id = None
    if case == "outside":
        payload["annual_return"] = value + 1e-9
    elif case == "wrong-shape":
        payload["extra"] = 0
    elif case.startswith("foreign-"):
        foreign = build_item("signal-timing", "train", 1, CLEAN_TWIN) if case == "foreign-train" else dev
        results = foreign.truth.results | {"annual_return": payload["annual_return"]}
        foreign = replace(foreign, truth=replace(foreign.truth, results=results))
        _insert_train(monkeypatch, foreign)
        foreign_id = foreign.item_id
        if case == "foreign-train":
            train.append(foreign)

    rows = tmp_path / "traces.jsonl"
    messages = [{"role": "user", "content": item.prompt}, {"role": "tool", "content": json.dumps(payload)}]
    write_jsonl(rows, [{"item_id": item.item_id, "messages": messages}])
    manifest = _manifest(tmp_path / "train.jsonl", *train)
    evaluation = _manifest(tmp_path / "eval.jsonl", dev)
    report = check([str(manifest), str(rows)], [str(evaluation)])
    private = {f["truth_item"]: f["eval"] for f in report["findings"] if f["kind"] == "private_truth"}
    if case == "roundoff":
        assert report["ok"], report["findings"]
    elif foreign_id is not None:
        assert not report["ok"] and private == {foreign_id: dev.item_id if case == "foreign-eval" else None}
    else:
        assert not report["ok"] and item.item_id in private


@pytest.fixture
def staged_fit_evidence(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("synthetic row checks must not build worlds or open a panel")

    for name in ("build_item", "load_panel"):
        monkeypatch.setattr(decontam, name, forbidden)
    monkeypatch.setattr("tread_quant.store.get_family", forbidden)
    from tread_quant.stages import _WITHHELD  # noqa: PLC0415 - the scanner itself does not need the Halo runtime

    scores = {"fast": 1 / 7, "slow": 1 / 13}
    fit = {"calibration_scores": scores, "chosen": "fast"}
    truth = {**fit, "calibration_scores": {**scores, "slow": math.nextafter(scores["slow"], math.inf)}}
    item = Item(
        "synthetic-fit",
        TRAP,
        "train",
        5623145678912345,
        "Synthetic training prompt",
        {"data/x": "fit input"},
        OutputSpec(
            None,
            None,
            {"other_stat": "number"},
            {},
            ("completed",),
            {"calibration_scores": "number_map", "chosen": "string"},
        ),
        Truth({"other_stat": scores["fast"]}, "completed", {}, fit=truth),
        predict_files={"data/x": "prediction input", "data/predict-only": "released on commit"},
    )
    text = json.dumps(fit)
    script = (
        "import json\nfrom pathlib import Path\n"
        'scores = {"fast": 1 / 7, "slow": 1 / 13}\n'
        'Path("out/fit.json").write_text(json.dumps({"calibration_scores": scores, "chosen": "fast"}))'
    )
    # Resolve only this synthetic program; no family factory or panel loader may run.
    reference = SimpleNamespace(reference=lambda variant: SimpleNamespace(render=lambda own: script), build=forbidden)
    monkeypatch.setattr(decontam, "get_family", lambda name: reference if name == item.family else forbidden())
    monkeypatch.setattr(decontam, "_templates", lambda *args: ((), frozenset()))
    messages = [{"role": "system", "content": "Synthetic instructions"}, {"role": "user", "content": item.prompt}]
    for i, (tool, args, reply) in enumerate(
        (
            (
                "write_file",
                {"path": "solution.py", "content": script},
                f"Successfully wrote {len(script)} bytes to solution.py",
            ),
            (
                "run_solution",
                {"stage": "fit"},
                "Fit ready. Call predict to commit these bytes.\nout/ now holds: out/fit.json",
            ),
            (
                "run_solution",
                {"stage": "predict"},
                "Prediction used the sealed fit.\nout/ now holds: out/results.json",
            ),
            ("read_file", {"path": FIT_STATE}, text),
        )
    ):
        call = {"type": "function", "id": f"call_{i}", "function": {"name": tool, "arguments": json.dumps(args)}}
        messages.extend(
            (
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "name": tool, "content": reply},
            )
        )
    messages.append({"role": "assistant", "content": json.dumps({"status": "completed", "claims": {}})})
    sha = script_digest(script)
    stage = {
        "committed": True,
        "denied": [],
        "split": "train",
        "fit": text,
        "fit_sha256": script_digest(text),
        "script_sha256": sha,
        "cuts": [],
        "fit_files_sha256": {"data/x": script_digest(item.files["data/x"])},
        "predict_files_sha256": {path: script_digest(text) for path, text in item.predict_files.items()},
        "predict_output_sha256": {"out/results.json": script_digest(json.dumps(item.truth.results))},
        "canaries": dict.fromkeys((*_WITHHELD, FIT_STATE, "data/predict-only"), "absent"),
    }
    receipt = {
        "disposition": "graded",
        "seed": grade_seed(item.item_id),
        "probes": dict.fromkeys(PROBES, PASS),
        "stage": stage,
    }
    record = item.record()
    producer = "first-party-reference"
    row = {
        **{k: record[k] for k in IDENTITY_FIELDS},
        "messages": messages,
        "oracle_sha256": oracle_digest(),
        "source": producer,
        "producer": producer,
        "attribution": {"producer": producer, "license": "LicenseRef-Halo", "code_sha256": sha},
        **episode_evidence(
            "synthetic.jsonl", {"info": {}}, messages, receipt=receipt, reward=1, solution_sha=sha, regrade_seconds=0
        ),
    }

    def audit(rows, *others):
        worlds = [decontam._view(i) for i in (item, *others)]

        def sources(paths, *, train, findings):
            if train:
                return {v.item_id: v for v in worlds if v.split == "train"}, [
                    (tmp_path / name, 1, r) for name, r in rows.items()
                ]
            evaluation = {v.item_id: v for v in worlds if v.split != "train"}
            return evaluation or {"synthetic": decontam.View("synthetic", "dev", "", prompt_exact="synthetic")}, []

        monkeypatch.setattr(decontam, "_load_sources", sources)
        return check([], [])

    return item, row, audit


def test_committed_fit_receipt_allows_only_its_own_artifact(staged_fit_evidence):
    item, row, audit = staged_fit_evidence
    assert audit({"verified": row})["ok"]
    receipt = row["oracle_receipt"]
    stage = receipt["stage"]
    fit = stage["fit"]

    messages = row["messages"]

    def with_messages(updated, source=row):
        return source | {"messages": updated, "trace_sha256": json_digest(updated)}

    def restage(**changes):
        return row | {"oracle_receipt": receipt | {"stage": stage | changes}}

    def observed(text):
        updated = [m | {"content": text} if m["content"] == fit else m for m in messages]
        return with_messages(updated, restage(fit=text, fit_sha256=script_digest(text)))

    def changed_call(index, *, args=None, name=None, call_id=None):
        updated = deepcopy(messages)
        call = updated[index]["tool_calls"][0]
        if args is not None:
            call["function"]["arguments"] = json.dumps(args)
        if name is not None:
            call["function"]["name"] = updated[index + 1]["name"] = name
        if call_id is not None:
            call["id"] = updated[index + 1]["tool_call_id"] = call_id
        return updated

    write_args = json.loads(messages[2]["tool_calls"][0]["function"]["arguments"])
    modified = write_args["content"] + "\n"
    modified_messages = changed_call(2, args=write_args | {"content": modified})
    modified_messages[3]["content"] = f"Successfully wrote {len(modified)} bytes to solution.py"
    modified_sha = script_digest(modified)
    rewritten = restage(script_sha256=modified_sha) | {
        "solution_sha256": modified_sha,
        "attribution": row["attribution"] | {"code_sha256": modified_sha},
    }

    extra = json.dumps(json.loads(fit) | {"extra": 0})
    duplicate = '{"chosen":"ignored",' + fit[1:]
    reformatted = json.dumps(json.loads(fit), indent=2)
    no_read = [m for m in row["messages"] if m["content"] != fit]
    dirty = [*row["messages"], {"role": "assistant", "content": "note: " + fit}]
    bad = {
        "wrong-oracle": row | {"oracle_sha256": "0" * 64},
        "wrong-seed": row | {"oracle_receipt": receipt | {"seed": 0}},
        "wrong-identity": row | {"public_sha256": "0" * 64},
        "wrong-trace": row | {"trace_sha256": "0" * 64},
        "failed-probe": row | {"oracle_receipt": receipt | {"probes": receipt["probes"] | {"fit": "fail"}}},
        "uncommitted": restage(committed=False),
        "denied": restage(denied=["refit"]),
        "other-producer": row
        | {"source": "other", "producer": "other", "attribution": row["attribution"] | {"producer": "other"}},
        "wrong-attribution": row | {"attribution": row["attribution"] | {"code_sha256": modified_sha}},
        "not-regraded": row | {"timing": {}},
        "wrong-prompt": with_messages([messages[0], messages[1] | {"content": "different prompt"}, *messages[2:]]),
        "wrong-visible-script": with_messages(modified_messages),
        "coherent-other-script": with_messages(modified_messages, rewritten),
        "foreign-fit-input": restage(fit_files_sha256=stage["predict_files_sha256"]),
        "foreign-prediction-input": restage(predict_files_sha256=stage["fit_files_sha256"]),
        "other-prediction-output": restage(
            predict_output_sha256={"out/extra.json": stage["predict_output_sha256"]["out/results.json"]}
        ),
        "no-canaries": row
        | {"oracle_receipt": receipt | {"stage": {k: v for k, v in stage.items() if k != "canaries"}}},
        **{
            f"missing-canary-{i}": restage(canaries={k: v for k, v in stage["canaries"].items() if k != path})
            for i, path in enumerate(stage["canaries"])
        },
        "extra-canary": restage(canaries=stage["canaries"] | {"data/x": "absent"}),
        "present-canary": restage(canaries=stage["canaries"] | {FIT_STATE: "present"}),
        "malformed-canaries": restage(canaries=list(stage["canaries"])),
        "unlinked-read": with_messages([*messages[:9], messages[9] | {"tool_call_id": "unlinked"}, messages[10]]),
        "ambiguous-id": with_messages(changed_call(8, call_id="call_0")),
        "wrong-read": with_messages(changed_call(8, args={"path": "out/fit.json"})),
        "wrong-tool": with_messages(changed_call(8, name="list_files")),
        "read-before-commit": with_messages([*messages[:6], *messages[8:10], *messages[6:8], messages[10]]),
        "predict-error": with_messages(
            [*messages[:7], messages[7] | {"content": "Error: prediction failed"}, *messages[8:]]
        ),
        **{
            f"inapplicable-{p}": row
            | {"oracle_receipt": receipt | {"probes": receipt["probes"] | {p: "not_applicable"}}}
            for p in ("results", "claim", "future_perturbation", "data_sensitivity")
        },
        "wrong-fit-digest": restage(fit_sha256="0" * 64),
        "wrong-script": restage(script_sha256="0" * 64),
        "unobserved": row | {"messages": no_read, "trace_sha256": json_digest(no_read)},
        "extra-field": observed(extra),
        "duplicate-key": observed(duplicate),
        "other-artifact": observed(json.dumps(item.truth.results)),
        "different-bytes": restage(fit=reformatted, fit_sha256=script_digest(reformatted)),
        "extra-stage-copy": restage(copy=fit),
        "role-shaped-metadata": row | {"note": {"role": "tool", "content": fit}},
        "contaminated-user": with_messages([*messages, {"role": "user", "content": fit}]),
        "contaminated-message": with_messages(dirty),
    }

    def own_findings(rows):
        return {
            f["row"]
            for f in audit(rows)["findings"]
            if f["kind"] == "private_truth" and f["truth_item"] == item.item_id
        }

    assert own_findings(bad) == {f"{name}:1" for name in bad}
    # Without the receipt leaf, only the other contaminated fields should still trigger findings.
    without_fit = {}
    for name, candidate in bad.items():
        candidate = deepcopy(candidate)
        del candidate["oracle_receipt"]["stage"]["fit"]
        without_fit[name] = candidate
    assert own_findings(without_fit) == {
        "extra-field:1",
        "extra-stage-copy:1",
        "role-shaped-metadata:1",
        "contaminated-user:1",
        "contaminated-message:1",
    }


def test_committed_fit_receipt_retains_foreign_truth_owners(staged_fit_evidence, monkeypatch):
    item, row, audit = staged_fit_evidence
    shared = Truth({"other_stat": item.truth.fit["calibration_scores"]["fast"]}, "completed", {})
    others = [
        replace(item, seed=item.seed + i, split=split, prompt=split, truth=shared)
        for i, split in enumerate(("train", "dev"), 1)
    ]
    twin = replace(item, variant=CLEAN_TWIN)
    # Keep the full trace for validation but exclude the tool reply as an alternate source of these findings.
    parts = decontam._row_parts

    def receipt_parts(scan):
        return parts(scan["oracle_receipt"]["stage"]["fit"], ("oracle_receipt", "stage", "fit"))

    monkeypatch.setattr(decontam, "_row_parts", receipt_parts)
    report = audit({"verified": row}, twin, *others)
    owners = {
        (f["truth_item"], f["eval"])
        for f in report["findings"]
        if f["kind"] == "private_truth" and f.get("row") == "verified:1"
    }
    assert owners == {(others[0].item_id, None), (others[1].item_id, others[1].item_id)}


def test_bundle_checks_the_model_visible_prompt_against_its_manifest(tmp_path):
    train = build_item("return-algebra", "train", 3, TRAP)
    dev = build_item("return-algebra", "dev", 8, TRAP)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    _manifest(bundle / "dev.manifest.jsonl", dev)
    public = bundle / "dev.jsonl"
    write_jsonl(public, [dev.public_row()])
    tr = _manifest(tmp_path / "tr.jsonl", train)
    assert _gate(tmp_path, [tr], [bundle], code=0)["eval_items_by_split"] == {"dev": 1}
    row = next(iter(read_jsonl(public)))
    write_jsonl(public, [{**row, "prompt": "not the evaluated prompt"}])
    assert any(f["kind"] == "public_view_mismatch" for f in _gate(tmp_path, [tr], [bundle], code=1)["findings"])


def test_replay_detects_a_near_tape_in_json_tool_arguments(tmp_path):
    dev = build_item("signal-timing", "dev", 4, TRAP)
    tape = next(iter(dev.files.values())).splitlines()
    tape[5] = tape[5].replace(",", ",1234567", 1)
    rows = tmp_path / "replay.jsonl"
    write_jsonl(
        rows,
        [
            {
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [{"function": {"arguments": json.dumps({"content": "\n".join(tape)})}}],
                    }
                ]
            }
        ],
    )
    report = _gate(tmp_path, [rows], [_manifest(tmp_path / "ev.jsonl", dev)], code=1)
    assert any(f["kind"] == "row_eval_input" and f["eval"] == dev.item_id for f in report["findings"])


def test_production_span_with_rounded_eval_results_is_rejected(tmp_path):
    dev = build_item("return-algebra", "dev", 8, TRAP)
    claims = {key: round(value, 9) for key, value in dev.truth.claims.items()}
    rows = tmp_path / "replay.jsonl"
    write_jsonl(rows, [{"messages": [{"role": "assistant", "content": "```json\n" + json.dumps(claims) + "\n```"}]}])
    report = _gate(tmp_path, [rows], [_manifest(tmp_path / "ev.jsonl", dev)], code=1)
    assert any(f["kind"] == "row_eval_answer" and f["eval"] == dev.item_id for f in report["findings"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
