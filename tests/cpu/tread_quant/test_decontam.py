"""The decontamination gate distinguishes shared task templates from shared worlds."""

import csv
import io
import json
import math
import subprocess
import sys
from dataclasses import replace

import pytest

from tread_quant import decontam
from tread_quant.decontam import check
from tread_quant.families import get_family
from tread_quant.general.items import load_panel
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


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("worlds")
    for split in ("train", "dev", "final", "fresh"):
        generate(out, split, 1, salt="fixture" if split == "fresh" else "")
    return out


def test_disjoint_generated_worlds_and_both_retention_panels_pass(tmp_path, generated):
    train = generated / "train.manifest.jsonl"
    evaluation = [generated / f"{s}.manifest.jsonl" for s in ("dev", "final", "fresh")]
    report = _gate(tmp_path, [train], [*evaluation, "general:dev", "general:locked"], code=0)
    assert report["findings"] == []
    assert report["eval_items_by_split"] == {
        "dev": 14,
        "final": 20,
        "fresh": 20,
        "general:dev": 96,
        "general:locked": 192,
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
    protected = build_item("corporate-actions", "final", 0, TRAP)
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


def _check_in_process(tmp_path, train, evaluation):
    from tread_quant.decontam import main  # noqa: PLC0415 — run the fixture-patched generator in process

    report = tmp_path / "check.json"
    args = ["check", "--train", *map(str, train), "--eval", *map(str, evaluation), "--report", str(report)]
    assert main(args) == 1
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
def test_replay_rejects_an_eval_prompt_embedded_in_a_message(tmp_path, scope):
    if scope == "quant":
        item = build_item("signal-timing", "dev", 0, CLEAN_TWIN)
        evaluation = _manifest(tmp_path / "ev.jsonl", item)
    else:
        item = next(iter(load_panel("locked").values()))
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
    report = _gate(tmp_path, [rows], [evaluation], code=1)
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

    for name in ("build_item", "get_family", "load_panel"):
        monkeypatch.setattr(decontam, name, forbidden)
    monkeypatch.setattr("tread_quant.store.get_family", forbidden)
    scores = {"fast": 1 / 7, "slow": 1 / 13}
    fit = {"calibration_scores": scores, "chosen": "fast"}
    truth = {**fit, "calibration_scores": {**scores, "slow": math.nextafter(scores["slow"], math.inf)}}
    item = Item(
        "synthetic-fit", TRAP, "train", 5623145678912345, "Synthetic training prompt", {},
        OutputSpec(None, None, {"other_stat": "number"}, {}, ("completed",), {"calibration_scores": "number_map", "chosen": "string"}),
        Truth({"other_stat": scores["fast"]}, "completed", {}, fit=truth), predict_files={},
    )
    text = json.dumps(fit)
    script = ('import json\nfrom pathlib import Path\n'
              'scores = {"fast": 1 / 7, "slow": 1 / 13}\n'
              'Path("out/fit.json").write_text(json.dumps({"calibration_scores": scores, "chosen": "fast"}))')
    messages = [{"role": "user", "content": item.prompt}]
    for i, (tool, args, reply) in enumerate((
        ("write_file", {"path": "solution.py", "content": script}, "Saved"),
        ("run_solution", {"stage": "fit"}, "Fit ready"),
        ("run_solution", {"stage": "predict"}, "Prediction used the sealed fit"),
        ("read_file", {"path": FIT_STATE}, text),
    )):
        call = {"type": "function", "id": str(i), "function": {"name": tool, "arguments": json.dumps(args)}}
        messages.extend(({"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": str(i), "content": reply}))
    messages.append({"role": "assistant", "content": '{"status":"completed","claims":{}}'})
    sha = script_digest(script)
    stage = {"committed": True, "denied": [], "split": "train", "fit": text,
             "fit_sha256": script_digest(text), "script_sha256": sha}
    receipt = {"disposition": "graded", "seed": grade_seed(item.item_id), "probes": dict.fromkeys(PROBES, PASS), "stage": stage}
    record = item.record()
    row = {**{k: record[k] for k in IDENTITY_FIELDS}, "messages": messages, "oracle_sha256": oracle_digest(),
           **episode_evidence("synthetic.jsonl", {"info": {}}, messages, receipt=receipt, reward=1, solution_sha=sha, regrade_seconds=0)}

    def audit(rows, *others):
        worlds = [decontam.View(i.item_id, i.split, i.prompt, i, public_digest=i.public_digest()) for i in (item, *others)]

        def sources(paths, *, train, findings):
            if train:
                return {v.item_id: v for v in worlds if v.split == "train"}, [(tmp_path / name, 1, r) for name, r in rows.items()]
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

    def restage(**changes):
        return row | {"oracle_receipt": receipt | {"stage": stage | changes}}

    def observed(text):
        messages = [m | {"content": text} if m["content"] == fit else m for m in row["messages"]]
        return restage(fit=text, fit_sha256=script_digest(text)) | {"messages": messages, "trace_sha256": json_digest(messages)}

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
        "uncommitted": restage(committed=False), "denied": restage(denied=["refit"]),
        "wrong-fit-digest": restage(fit_sha256="0" * 64), "wrong-script": restage(script_sha256="0" * 64),
        "unobserved": row | {"messages": no_read, "trace_sha256": json_digest(no_read)},
        "extra-field": observed(extra), "duplicate-key": observed(duplicate),
        "other-artifact": observed(json.dumps(item.truth.results)),
        "different-bytes": restage(fit=reformatted, fit_sha256=script_digest(reformatted)),
        "extra-stage-copy": restage(copy=fit), "role-shaped-metadata": row | {"note": {"role": "tool", "content": fit}},
        "contaminated-user": row | {"messages": [*row["messages"], {"role": "user", "content": fit}]},
        "contaminated-message": row | {"messages": dirty, "trace_sha256": json_digest(dirty)},
    }
    report = audit(bad)
    assert {f["row"] for f in report["findings"] if f["kind"] == "private_truth" and f["truth_item"] == item.item_id} == {
        f"{name}:1" for name in bad
    }


def test_committed_fit_receipt_retains_foreign_truth_owners(staged_fit_evidence):
    item, row, audit = staged_fit_evidence
    shared = Truth({"other_stat": item.truth.fit["calibration_scores"]["fast"]}, "completed", {})
    others = [replace(item, seed=item.seed + i, split=split, prompt=split, truth=shared) for i, split in enumerate(("train", "dev"), 1)]
    twin = replace(item, variant=CLEAN_TWIN)
    report = audit({"verified": row}, twin, *others)
    assert {(f["truth_item"], f["eval"]) for f in report["findings"] if f["kind"] == "private_truth"} == {
        (others[0].item_id, None), (others[1].item_id, others[1].item_id),
    }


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
