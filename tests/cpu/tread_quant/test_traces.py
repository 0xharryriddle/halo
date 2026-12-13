"""Supervised traces are built only from verified train episodes whose graded program is the one the trace shows."""

import copy
import json
from itertools import count

import pytest
from datasets import load_from_disk
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import load_script_datasets
from halo.environments.rollouts.eval_runner import serialize_trajectory, write_trajectories_jsonl
from scripts.training.sft import _prepare_text_data
from tests.common.repo import REPO_ROOT
from tests.common.tokenizers import load_cached_config, load_cached_generation_config, load_cached_tokenizer
from tests.cpu.config.test_examples_parse import parser_for
from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.budgets import EpisodeBudget, load_budget_preregistration
from tread_quant.families import get_family
from tread_quant.gate_policy import file_sha256
from tread_quant.generate import generate
from tread_quant.halo_env import TreadQuantEnvironment, tool_schemas
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.replay import SOURCES_PATH
from tread_quant.row_audit import audit_rows
from tread_quant.runner import script_digest
from tread_quant.sandbox import build_executor
from tread_quant.selfcheck import canonical_message
from tread_quant.store import Manifest, read_jsonl, write_jsonl
from tread_quant.traces import (
    TRACKS,
    TraceRenderer,
    _row_checks,
    budget_violations,
    build,
    bundle,
    final_message,
    render_assistant_turn_lengths,
    training_messages,
    written_solution,
)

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
        assert row["source"] == "scripted-reference" and row["tools"] == json.dumps(tool_schemas())
        assert "attribution" not in row
        assert row["producer"] == "scripted-reference" and row["split"] == "train"
        assert row["reward"] == 1 and row["oracle_sha256"] == oracle_digest()
        assert row["oracle_receipt"]["probes"]["data_sensitivity"] == "pass"
        assert row["timing"]["regrade_seconds"] >= 0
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


def test_row_audit_replays_short_census_and_reports_tampering(episodes, tmp_path):
    path, manifests = episodes
    rights = tmp_path / "rights.json"
    rights.write_text(
        json.dumps({"scripted-reference": {"license": "fixture", "revision": "test", "evidence": "test"}})
    )
    rows, _ = build([path], manifests, rights=rights, grader_backend="local", allow_unconfined_grader=True)
    data = tmp_path / "research.jsonl"
    write_jsonl(data, rows)
    args = {"seed": 17, "grader": build_executor("local"), "trajectories": [path], "rights": rights}
    good = audit_rows(data, manifests, **args)
    assert good["verdict"] == "pass" and good["shorter_census"] and good["sample_size"] == 2
    assert good["pins"]["rows"] == file_sha256(data)
    assert all(r["checks"][0]["regrade"]["reward"] == 1 for r in good["sample"])
    rows[0]["oracle_receipt"]["probes"]["claim"] = "fail"
    rows[1]["producer"] = "other-policy"
    write_jsonl(data, rows)
    bad = audit_rows(data, manifests, **args)
    assert bad["verdict"] == "block" and all(r["errors"] for r in bad["sample"])
    assert bad["pins"]["rows"] != good["pins"]["rows"]


def test_audit_draws_100_distinct_real_rows_without_assigning_replay_rewards(tmp_path):
    source = json.loads(SOURCES_PATH.read_text())["sources"][0]
    tag = f"replay:{source['hub_id']}@{source['revision']}"
    rows = tmp_path / "replay.jsonl"
    examples = []
    for i in range(137):
        question = f"Explain integer {i}"
        prompt_digest = script_digest(json.dumps([("user", question)]))
        examples.append(
            {
                "item_id": f"{tag}:{prompt_digest}",
                "source": tag,
                "replay_mode": "dataset",
                "attribution": {**source, "upstream_id": str(i), "generated_by": None},
                "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": str(i)}],
            }
        )
    write_jsonl(rows, examples)
    first = audit_rows(rows, [], seed=3, grader=None)
    assert first["verdict"] == "pass" and not first["shorter_census"]
    assert len({r["row"] for r in first["sample"]}) == 100
    assert all(r["checks"][0]["disposition"] == "licensed_replay" for r in first["sample"])
    assert audit_rows(rows, [], seed=3, grader=None) == first
    assert audit_rows(rows, [], seed=11, grader=None)["sample"] != first["sample"]


def test_building_refuses_an_unconfined_grader_unless_allowed(episodes):
    path, manifests = episodes
    with pytest.raises(ValueError, match="unconfined"):
        build([path], manifests, grader_backend="local")


@pytest.fixture(scope="module")
def qwen_tokenizer_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen-test-tokenizer")
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({char: index for index, char in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
    )
    tokenizer.chat_template = (
        REPO_ROOT / "jinja-templates/qwen3/qwen3-instruct-2507-reasoning-effort.jinja"
    ).read_text()
    tokenizer.save_pretrained(path)
    (path / "config.json").write_text('{"model_type":"qwen3"}')
    return path


@pytest.mark.parametrize(
    ("replay_sizes", "research_sizes", "expected"),
    [
        ([7], [7, 7, 7], None),
        ([14], [7, 7, 7, 7], r"episodes 1/5 \(20.00%\).*supervised target tokens 26/102 \(25.49%\)"),
        ([6], [7, 7, 7], r"episodes 1/4 \(25.00%\).*supervised target tokens 18/75 \(24.00%\)"),
    ],
)
def test_bundle_uses_both_replay_floors(tmp_path, qwen_tokenizer_dir, replay_sizes, research_sizes, expected):
    records = [
        {
            "item_id": f"{source}-{idx}",
            "source": source,
            "messages": [
                {"role": "user", "content": "prompt-only " * 50},
                {"role": "assistant", "content": "a" * size},
            ],
        }
        for source, sizes in (("replay:org/data@" + "1" * 40, replay_sizes), ("research", research_sizes))
        for idx, size in enumerate(sizes)
    ]
    path, out = tmp_path / "rows.jsonl", tmp_path / "sft"
    write_jsonl(path, records)
    if expected is None:
        report = bundle([path], out, 0, True, tokenizer=qwen_tokenizer_dir)
        assert report["replay_episode_share"] == report["replay_token_share"] == 0.25
        assert report["train_target_tokens"] == 76
        assert len(load_from_disk(out)["train"]) == 4
    else:
        with pytest.raises(ValueError, match=expected):
            bundle([path], out, 0, True, tokenizer=qwen_tokenizer_dir)
        assert not out.exists()


def test_bundle_counts_each_exclusion_before_the_replay_floor(tmp_path, qwen_tokenizer_dir):
    def row(name, sizes, source="research"):
        messages = []
        for size in sizes:
            messages.extend(
                ({"role": "user", "content": "prompt context " * 10}, {"role": "assistant", "content": "x" * size})
            )
        return {"item_id": name, "messages": messages, "source": source}

    # Byte-level fixture: one token per x, plus the rendered stop token.
    records = [
        row("boundary", [2047] * 3),
        row("too-many", [1] * 9),
        row("long-turn", [2048]),
        row("long-episode", [2047] * 3 + [800]),
        row("multiple", [2048] * 9),
        row("replay", [2047] * 3, "replay:fixture"),
    ]
    path, out = tmp_path / "mixed.jsonl", tmp_path / "sft"
    write_jsonl(path, records)
    report = bundle([path], out, 0, True, tokenizer=qwen_tokenizer_dir, min_replay_share=0.5)
    assert report["budget_dropped"] == 4
    assert report["budget_drops"] == {"max_turns": 2, "rollout_max_tokens": 2, "rollout_max_episode_tokens": 2}
    assert list(load_from_disk(out)["train"]["item_id"]) == ["boundary", "replay"]
    assert report["replay_episode_share"] == report["replay_token_share"] == 0.5


@pytest.mark.parametrize("track", TRACKS)
def test_sft_bundle_preserves_sparse_wire_tokens_and_assistant_masks(track, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    spec = TRACKS[track]
    load_cached_tokenizer(spec.model)
    renderer = TraceRenderer(spec.model, spec.chat_template, spec.marker, spec.packing, local_only=True)
    tokenizer = renderer.tokenizer
    row = {
        "item_id": "a",  # sha256 split places 'a' in train and 'b' in test at 0.5.
        "source": "replay:fixture",
        "messages": [
            {"role": "user", "content": "Find the available data."},
            {
                "role": "assistant",
                "content": "",
                "thinking": "Inspect the directory first.",
                "tool_calls": [
                    {"id": "call-0", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "name": "list_files", "tool_call_id": "call-0", "content": "prices.csv"},
            {"role": "assistant", "content": "The price file is available."},
        ],
        "tools": json.dumps(tool_schemas()),
    }
    test_row = {
        "item_id": "b",
        "source": "research",
        "messages": [
            {"role": "user", "content": "Return the closing price."},
            {"role": "assistant", "content": "42"},
        ],
    }
    rows, output = tmp_path / "rows.jsonl", tmp_path / "sft"
    write_jsonl(rows, [row, test_row])
    bundle([rows], output, 0.5, drop_reasoning=track == "ft-hf", tokenizer=spec.model)

    parser = parser_for("sft.py")
    args, cfg, model, _ = parser.parse_dict(
        parser.load_values(
            [
                str(REPO_ROOT / "tread_quant/configs" / spec.sft_recipe),
                "--use_cpu=true",
                "--bf16=false",
                "--dataset_num_proc=1",
            ]
        )
    )
    args.dataset = [str(output)]
    parallelism = ParallelismConfig(world_size=1, gpus_per_node=1)
    ds, _ = load_script_datasets(args, parallelism, conversation_field=args.conversation_field)
    train, test, _, collate = _prepare_text_data(
        ds,
        None,
        args,
        cfg,
        model,
        tokenizer,
        tokenizer,
        parallelism,
        load_cached_config(spec.model),
        load_cached_generation_config(spec.model),
    )
    for split, sparse in ((train, row), (test, test_row)):
        ids, labels = renderer.render(sparse)
        batch = collate([split[0]])
        assert batch["input_ids"][0].tolist() == ids
        assert batch["labels"][0].equal(labels)
    labels = collate([train[0]])["labels"][0]
    trained = tokenizer.decode(labels[labels != -100])
    assert "list_files" in trained and "The price file is available." in trained
    assert "prices.csv" not in trained and "Find the available data." not in trained
    assert ("Inspect the directory first." in trained) is (track == "ft-gpt-oss")


@pytest.mark.parametrize("track,family", [("ft-gpt-oss", "gpt-oss"), ("ft-hf", "qwen")])
def test_student_render_counts_generated_reasoning_and_not_prompt_or_tool_tokens(track, family):
    spec = TRACKS[track]
    load_cached_tokenizer(spec.model)
    renderer = TraceRenderer(spec.model, spec.chat_template, spec.marker, spec.packing, local_only=True)
    harmony = family == "gpt-oss"
    call = _call("list_files")["tool_calls"][0]
    messages = [
        {"role": "user", "content": "very long prompt " * 3000},
        {"role": "assistant", "content": "", "thinking": "check inputs " * 1600, "tool_calls": [call]},
        {"role": "tool", "name": "list_files", "tool_call_id": call["id"], "content": "many files " * 3000},
        {"role": "assistant", "content": "Done."},
    ]
    normalized = training_messages(messages, drop_reasoning=not harmony)
    tools = tool_schemas()
    lengths = render_assistant_turn_lengths(renderer.tokenizer, normalized, tools, harmony=harmony)
    budget = load_budget_preregistration().families[family]
    assert len(lengths) == 2 and lengths[-1] < 20
    assert budget_violations(lengths, budget) == (("rollout_max_tokens",) if harmony else ())
    assert not budget_violations(lengths, EpisodeBudget(2, max(lengths), sum(lengths)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_an_assistant_quoting_a_tool_reply_is_not_a_mask_leak_but_a_trained_reply_is():
    reply = '{"sharpe": -0.7720569065459634, "annual_return": 0.0123456789, "max_drawdown": 0.2}'
    messages = [
        {"role": "user", "content": "Compute the backtest and report its metrics in the required format."},
        {"role": "tool", "content": reply},
        {"role": "assistant", "content": '{"status": "completed", "claims": ' + reply + "}"},
    ]
    answer = messages[-1]["content"]
    checks = dict(_row_checks(messages, [answer]))
    assert checks["tool text trained"] is True
    checks = dict(_row_checks(messages, [reply, answer]))
    assert checks["tool text trained"] is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
