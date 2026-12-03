"""Supervised traces are built only from verified train episodes whose graded program is the one the trace shows."""

import copy
import json
from itertools import count

import pytest

from halo.environments.rollouts.eval_runner import serialize_trajectory, write_trajectories_jsonl
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.families import get_family
from tread_quant.generate import generate
from tread_quant.halo_env import TreadQuantEnvironment
from tread_quant.selfcheck import canonical_message
from tread_quant.store import Manifest, read_jsonl
from tread_quant.traces import build, final_message, written_solution

_ids = count()


def _call(name: str, **arguments) -> dict:
    call = {"id": f"c{next(_ids)}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return {"tool_calls": [call]}


def _play(env, row, script, message):
    ids, _ = env.reset([row["prompt"]], [{"item_id": row["item_id"]}])
    env.step(ids, [""], [_call("write_file", path="solution.py", content=script)])
    env.step(ids, [""], [_call("run_solution")])
    trajectory = env.step(ids, [message], [{}])[0].trajectory
    record = serialize_trajectory(trajectory)
    env.cleanup(ids)
    return record


@pytest.fixture(scope="module")
def episodes(tmp_path_factory):
    out = tmp_path_factory.mktemp("tread-quant-traces")
    generate(out, "train", 1, ["signal-timing"])
    generate(out, "dev", 1, ["signal-timing"])
    manifests = [out / "train.manifest.jsonl", out / "dev.manifest.jsonl"]
    manifest = Manifest.load(*manifests)
    env = TreadQuantEnvironment(
        manifest=[str(m) for m in manifests],
        grader_backend="local",
        allow_unconfined_grader=True,
        sandbox=WorkdirSandbox(),
    )
    results = []
    for split in ("train", "dev"):
        for row in read_jsonl(out / f"{split}.jsonl"):
            item = manifest.item(row["item_id"])
            family = get_family(item.family)
            reference = family.reference(item.variant).render(item)
            samples = [_play(env, row, reference, canonical_message(item))]
            if split == "train":
                samples.append(_play(env, row, reference, canonical_message(item)))  # an exact duplicate
                mutant = family.mutants_for(item.variant)[0].render(item)
                samples.append(_play(env, row, mutant, canonical_message(item)))
            results.append({"id": row["item_id"], "samples": [{"trajectory": s} for s in samples]})
    env.close()
    path = out / "episodes.jsonl"
    write_trajectories_jsonl(str(path), {"model": "scripted-reference"}, results)
    return path, manifests


def test_only_verified_distinct_train_episodes_become_rows(episodes):
    path, manifests = episodes
    rows, report = build([path], manifests, grader_backend="local", allow_unconfined_grader=True)
    assert report["episodes_read"] == 2 * 3 + 2
    assert report["rows_kept"] == 2 and {row["variant"] for row in rows} == {"trap", "clean_twin"}
    assert report["drops"] == {
        "duplicate solution or per-item cap reached": 2,
        "item is on the dev split, not train": 2,
        "verdict reward 0": 2,
    }
    for row in rows:
        assert row["source"] == "scripted-reference" and json.loads(row["tools"])
        assert written_solution(row["messages"]) is not None and final_message(row["messages"])


def test_a_trace_that_does_not_show_the_graded_program_is_dropped(episodes, tmp_path):
    path, manifests = episodes
    records = list(read_jsonl(path))
    tampered = copy.deepcopy(records[1])
    for message in tampered["messages"]:
        for call in message.get("tool_calls") or []:
            arguments = json.loads(call["function"]["arguments"])
            if arguments.get("path") == "solution.py":
                arguments["content"] += "\n# edited after grading\n"
                call["function"]["arguments"] = json.dumps(arguments)
    tampered_path = tmp_path / "tampered.jsonl"
    tampered_path.write_text(json.dumps(records[0]) + "\n" + json.dumps(tampered) + "\n")
    rows, report = build([tampered_path], manifests, grader_backend="local", allow_unconfined_grader=True)
    assert rows == [] and report["drops"] == {"graded solution is not the last write_file of solution.py": 1}


def test_building_refuses_an_unconfined_grader_unless_allowed(episodes):
    path, manifests = episodes
    with pytest.raises(ValueError, match="unconfined"):
        build([path], manifests, grader_backend="local")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
