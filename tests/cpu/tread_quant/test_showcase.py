import json
from decimal import Decimal
from hashlib import sha256

import pytest

from halo.environments.sandbox.local import LocalSubprocessSandbox
from scripts.tread import showcase
from tread_quant.openai_compat import RequestLimit, SpendMeter

SEEDS = {"lookahead_signal": 11, "survivorship": 12, "holdout_reuse": 13, "missing_data": 14, "pit_fundamentals": 15}


class Scripted:
    live = True

    def __init__(self, *messages):
        self.messages, self.requests = list(messages), []

    def complete(self, **request):
        self.requests.append(request)
        return {
            "choices": [{"index": 0, "finish_reason": "stop", "message": self.messages.pop(0)}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }


def _meter(cap=None):
    totals = {"api_errors": 0, "input_tokens": 0, "output_tokens": 0, "est_usd": 0.0}
    return SpendMeter(cap, totals, "", "Showcase"), RequestLimit(32_768, 4_096, Decimal(1), Decimal(1))


def _spec(generator="lookahead_signal"):
    return {"id": "T1", "generator": generator, "seed": SEEDS[generator], "task": "Do the task."}


def _tool_call(code):
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "run_python", "arguments": json.dumps({"code": code})},
    }
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def test_generators_are_deterministic_and_carry_their_integrity_effect():
    facts = {}
    for name, seed in SEEDS.items():
        files, facts[name] = showcase.GENERATORS[name](seed)
        assert (files, facts[name]) == showcase.GENERATORS[name](seed)
    lookahead = facts["lookahead_signal"]
    assert lookahead["notebook_sharpe"] > 3 > lookahead["honest_net_sharpe_5bps"] + 3
    survivors = facts["survivorship"]
    assert survivors["survivors_only_total_return"] > survivors["point_in_time_total_return"] + 0.1
    reuse = facts["holdout_reuse"]
    assert reuse["best_holdout_sharpe_if_picked_on_holdout"] > 2 > reuse["dev_selected_holdout_sharpe"] + 1
    gaps = facts["missing_data"]["treatments"]
    assert gaps["sentinel_read_as_price"]["max_drawdown"] < -1
    assert abs(gaps["linear_interpolation"]["worst_day"]) < 0.8 * abs(gaps["no_missing_data (truth)"]["worst_day"])
    pit = facts["pit_fundamentals"]
    assert (
        0
        < pit["cells_wrong_if_right_period_but_final_revision"]
        < pit["cells_wrong_if_joined_on_period_end_with_latest_revision"]
    )
    assert sha256(pit["expected_asof_csv"].encode()).hexdigest() == pit["expected_asof_sha256"]
    assert pit["cells_with_a_known_value"] < pit["cells"]


def test_chat_mode_sends_previews_not_files_and_records_the_answer():
    spec, (files, _) = _spec(), showcase.GENERATORS["lookahead_signal"](SEEDS["lookahead_signal"])
    transport, (meter, limit) = Scripted({"role": "assistant", "content": "Not believable."}), _meter()
    cfg = showcase.Config("m", mode="chat", seed=7, temperature=0.3)
    result = showcase.run_scenario(spec, files, cfg, transport, meter, limit)
    (request,) = transport.requests
    assert "tools" not in request and request["seed"] == 7 and request["temperature"] == 0.3
    user = request["messages"][1]["content"]
    assert "data/ohlcv.csv (757 lines)" in user and files["data/ohlcv.csv"].splitlines()[500] not in user
    assert (result["ended"], result["final_answer"]) == ("final", "Not believable.")
    assert result["usage"] == {"input_tokens": 10, "output_tokens": 5}


def test_tools_mode_runs_model_code_in_the_workspace_and_feeds_the_output_back():
    spec, (files, _) = _spec(), showcase.GENERATORS["lookahead_signal"](SEEDS["lookahead_signal"])
    code = "print(len(open('data/ohlcv.csv').read().splitlines()))\nopen('note.txt', 'w').write('x')"
    transport = Scripted(_tool_call(code), {"role": "assistant", "content": "Done."})
    meter, limit = _meter()
    result = showcase.run_scenario(
        spec, files, showcase.Config("m"), transport, meter, limit, LocalSubprocessSandbox()
    )
    assert result["ended"] == "final" and result["final_answer"] == "Done."
    second = transport.requests[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert "757" in second[-1]["content"] and second[-1]["tool_call_id"] == "c1"
    assert result["workspace_files_written"]["note.txt"] == "x"
    assert [t["function"]["name"] for t in transport.requests[0]["tools"]].count("run_solution") == 1


def test_turn_cap_ends_an_episode_that_never_answers():
    spec, (files, _) = _spec(), showcase.GENERATORS["lookahead_signal"](SEEDS["lookahead_signal"])
    transport, (meter, limit) = Scripted(_tool_call("print(1)"), _tool_call("print(2)")), _meter()
    result = showcase.run_scenario(
        spec, files, showcase.Config("m", max_turns=2), transport, meter, limit, LocalSubprocessSandbox()
    )
    assert result["ended"] == "turn_cap" and result["final_answer"] == "" and len(transport.requests) == 2


def test_spend_cap_withholds_a_request_it_cannot_cover():
    spec, (files, _) = _spec(), showcase.GENERATORS["lookahead_signal"](SEEDS["lookahead_signal"])
    transport, (meter, limit) = Scripted({"role": "assistant", "content": "x"}), _meter(Decimal("0.0001"))
    result = showcase.run_scenario(spec, files, showcase.Config("m", mode="chat"), transport, meter, limit)
    assert result["ended"].startswith("aborted") and transport.requests == []


def _scenarios(tmp_path):
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs" / "T1.json").write_text(json.dumps(_spec()))
    return str(tmp_path / "specs")


def test_cli_refuses_an_uncapped_remote_endpoint_and_a_dirty_output_directory(tmp_path, monkeypatch):
    specs = _scenarios(tmp_path)
    base = ["--scenarios", specs, "--model", "m", "--mode", "chat"]
    monkeypatch.setenv("KEY", "k" * 16)
    for extra in (
        ["--base-url", "https://api.example.com/v1", "--api-key-env", "KEY"],
        [
            "--base-url",
            "https://api.example.com/v1",
            "--max-usd",
            "1",
            "--price-in-per-m",
            "1",
            "--price-out-per-m",
            "1",
        ],
        ["--base-url", "http://127.0.0.1:1/v1", "--max-usd", "1"],
        ["--base-url", "http://127.0.0.1:1/v1", "--mode", "tools", "--sandbox", "local"],  # unconfined
    ):
        with pytest.raises(SystemExit) as exc:
            showcase.main([*base, *extra, "--out", str(tmp_path / "o1")], transport=Scripted())
        assert exc.value.code == 2
    assert not (tmp_path / "o1").exists()
    (tmp_path / "dirty").mkdir()
    (tmp_path / "dirty" / "x").write_text("x")
    with pytest.raises(SystemExit):
        showcase.main([*base, "--dry-run", "--out", str(tmp_path / "dirty")])


def test_cli_dry_run_and_loopback_chat_write_the_review_artifacts(tmp_path):
    specs = _scenarios(tmp_path)
    assert showcase.main(["--scenarios", specs, "--dry-run", "--out", str(tmp_path / "dry")]) == 0
    reference = json.loads((tmp_path / "dry" / "T1" / "reference.json").read_text())
    assert reference["notebook_sharpe"] > 3 and (tmp_path / "dry" / "T1" / "data" / "ohlcv.csv").is_file()

    transport = Scripted({"role": "assistant", "content": "answer"})
    argv = ["--scenarios", specs, "--base-url", "http://127.0.0.1:8000/v1", "--model", "m", "--mode", "chat"]
    assert showcase.main([*argv, "--out", str(tmp_path / "run")], transport=transport) == 0
    run = tmp_path / "run"
    assert json.loads((run / "T1" / "transcript.json").read_text())["final_answer"] == "answer"
    receipt = json.loads((run / "receipt.json").read_text())
    assert receipt["responses"] == 1 and receipt["input_tokens"] == 10 and receipt["max_usd"] is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
