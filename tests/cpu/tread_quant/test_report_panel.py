"""Compare saved Halo reports with replay and in-process HTTP only."""

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from openai import OpenAI

from tread_quant.report_panel import (
    DEFAULT_JUDGES,
    PanelAbort,
    PanelOptions,
    ReplayTransport,
    load_arm,
    run_panel,
)
from tread_quant.teacher import DEFAULT_BASE_URL, OpenAITransport


def _arm(tmp_path, name, rows, *, seed=0):
    path = tmp_path / f"{name}-{seed}.jsonl"
    meta = {"type": "meta", "model": name, "system_prompt": "PRIVATE_SYSTEM", "seed": seed}
    episodes = []
    for item, report in rows:
        episodes.append(
            {
                "type": "episode",
                "id": item,
                "sample_index": 0,
                "reward": "PRIVATE_REWARD",
                "done": True,
                "truncated": report is None,
                "messages": [
                    {"role": "user", "content": f"Task {item}", "answer": "PRIVATE_ANSWER"},
                    {"role": "assistant", "content": "PRIVATE_TOOL_TURN", "tool_calls": [{}]},
                    {"role": "tool", "content": "PRIVATE_TOOL_OUTPUT"},
                    *([] if report is None else [{"role": "assistant", "content": report, "thinking": "PRIVATE_COT"}]),
                ],
                "info": {
                    "tread_quant_item_id": item,
                    "completed": report is not None,
                    "final_response": report,
                    "tread_quant_verdict": {"probes": "PRIVATE_ORACLE"},
                    "eval_stats": "PRIVATE_STATS",
                },
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in [meta, *episodes]), encoding="utf-8")
    return path


def _completion(content):
    return {
        "id": "replay",
        "model": DEFAULT_JUDGES[0],
        "created": 0,
        "object": "chat.completion",
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
    }


def _verdict(winner):
    return json.dumps({"winner": winner, "reasons": ["One report is better supported."]})


class _RecordingReplay(ReplayTransport):
    def __init__(self, path: Path):
        super().__init__(path)
        self.requests = []

    def complete(self, **request):
        self.requests.append(request)
        return super().complete(**request)


def _replay(tmp_path, contents):
    path = tmp_path / "replay.jsonl"
    path.write_text("".join(json.dumps(_completion(c)) + "\n" for c in contents), encoding="utf-8")
    return _RecordingReplay(path)


def _arms(tmp_path, items=("item-1", "item-2")):
    base = _arm(tmp_path, "base", [(item, "base report") for item in items])
    tuned = _arm(tmp_path, "tuned", [(item, "tuned report") for item in reversed(items)])
    return load_arm([base]), load_arm([tuned])


def _run(tmp_path, transport, options=None, arms=None):
    base, tuned = arms or _arms(tmp_path)
    return run_panel(transport, base, tuned, tmp_path / "out", options or PanelOptions("gpt-oss"))


def _log(tmp_path):
    return [json.loads(line) for line in (tmp_path / "out/report_panel_pairs.jsonl").read_text().splitlines()]


def test_replay_unwinds_swapped_orders_and_never_sends_grader_data(tmp_path):
    # Order is A=base first, A=tuned second. First item: win, win, tie. Second: loss, tie, loss.
    contents = [_verdict(w) for w in ("B", "A", "B", "A", "tie", "tie", "A", "B", "B", "B", "A", "B")]
    replay = _replay(tmp_path, contents)
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("NEBIUS_API_KEY", raising=False)
        summary = _run(tmp_path, replay)
    replay.close()
    assert summary == json.loads((tmp_path / "out/report_panel.json").read_text())
    assert summary["schema"] == "tread-report-panel/1" and summary["n_pairs"] == 2
    assert summary["arms"] == {"base": "base", "tuned": "tuned"}
    assert summary["per_judge"] == [
        {"judge": DEFAULT_JUDGES[0], "win": 1, "tie": 0, "loss": 1, "invalid": 0},
        {"judge": DEFAULT_JUDGES[1], "win": 1, "tie": 1, "loss": 0, "invalid": 0},
        {"judge": DEFAULT_JUDGES[2], "win": 0, "tie": 1, "loss": 1, "invalid": 0},
    ]
    assert summary["panel"] == {"win": 1, "tie": 0, "loss": 1, "win_rate": 0.5, "ci_lo": 0.0, "ci_hi": 1.0}
    assert summary["agreement"] == pytest.approx(1 / 3)
    assert (summary["input_tokens"], summary["output_tokens"], summary["est_usd"]) == (1200, 120, 0.0)
    first, swapped = [json.loads(req["messages"][1]["content"]) for req in replay.requests[:2]]
    assert first == {"task_prompt": "Task item-1", "A": "base report", "B": "tuned report"}
    assert swapped == {"task_prompt": "Task item-1", "A": "tuned report", "B": "base report"}
    assert len(replay.requests) == 12
    for request in replay.requests:
        assert "PRIVATE_" not in json.dumps(request)
        assert request["temperature"] == 0 and request["n"] == 1 and not request["stream"]
    assert [row["panel"] for row in _log(tmp_path) if row["type"] == "pair"] == ["win", "loss"]


@pytest.mark.parametrize("bad", ["not JSON", '{"winner":"A","winner":"B","reasons":[]}', '{"winner":[],"reasons":[]}'])
def test_probe_stops_on_first_invalid_response(tmp_path, bad):
    replay = _replay(tmp_path, [bad])
    with pytest.raises(PanelAbort, match="probe.*invalid verdict"):
        _run(tmp_path, replay)
    replay.close()
    assert len(replay.requests) == 1
    assert not (tmp_path / "out/report_panel.json").exists()
    assert _log(tmp_path)[-1]["output_tokens"] == 10


def test_probe_stops_as_soon_as_position_bias_threshold_is_unavoidable(tmp_path):
    replay = _replay(tmp_path, [_verdict("A")] * 6)
    with pytest.raises(PanelAbort, match="position bias"):
        _run(tmp_path, replay)
    replay.close()
    assert len(replay.requests) == 4
    assert not (tmp_path / "out/report_panel.json").exists()


def test_after_probe_invalid_and_missing_reports_do_not_become_wins(tmp_path):
    arms = (
        load_arm([_arm(tmp_path, "base", [("a", "report"), ("b", None), ("c", "report")])]),
        load_arm([_arm(tmp_path, "tuned", [("a", "report"), ("b", "report"), ("c", "report")])]),
    )
    replay = _replay(tmp_path, [_verdict("tie")] * 6 + ["bad", _verdict("A")] * 2 + [_verdict("B"), _verdict("A")])
    summary = _run(tmp_path, replay, arms=arms)
    replay.close()
    assert summary["n_pairs"] == 3 and summary["panel"]["tie"] == 1 and summary["panel"]["win"] == 0
    assert [j["invalid"] for j in summary["per_judge"]] == [2, 2, 1]
    assert len(replay.requests) == 12
    assert [row["panel"] for row in _log(tmp_path) if row["type"] == "pair"] == ["tie", None, None]


def test_budget_reserves_at_provider_token_bounds_before_dispatch(tmp_path):
    replay = _replay(tmp_path, [_verdict("A")])
    prices = {judge: (Decimal(1), Decimal(1)) for judge in DEFAULT_JUDGES}
    opts = PanelOptions("gpt-oss", max_usd=Decimal("0.000001"), prices=prices)
    with pytest.raises(PanelAbort, match="budget cannot cover"):
        _run(tmp_path, replay, opts)
    replay.close()
    assert not replay.requests
    assert not (tmp_path / "out/report_panel.json").exists()


def test_retry_is_metered_and_echoed_api_key_never_appears(tmp_path, monkeypatch, caplog):
    secret = "local-fixture-credential-do-not-retain"
    monkeypatch.setenv("NEBIUS_API_KEY", secret)
    monkeypatch.setattr("tread_quant.report_panel.sleep", lambda _: None)
    prices = {judge: (Decimal(1), Decimal(1)) for judge in DEFAULT_JUDGES}
    opts = PanelOptions("gpt-oss", max_usd=Decimal("10"), prices=prices)
    observed = []

    def respond(request):
        assert request.headers["Authorization"] == f"Bearer {secret}"
        assert secret not in request.content.decode()
        observed.append(request)
        if len(observed) == 1:
            return httpx.Response(503, json={"error": {"message": secret}})
        return httpx.Response(200, json=_completion(json.dumps({"winner": "B", "reasons": [secret]})))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        with OpenAI(base_url=DEFAULT_BASE_URL, api_key=secret, max_retries=0, http_client=http) as sdk:
            with pytest.raises(PanelAbort, match="Credential detected") as error:
                _run(tmp_path, OpenAITransport(sdk), opts)
    assert len(observed) == 2
    accounting = _log(tmp_path)[-1]
    assert (accounting["api_retries"], accounting["api_errors"], accounting["input_tokens"]) == (1, 1, 100)
    assert accounting["unconfirmed_usd_reserved"] > 0
    assert secret not in str(error.value) + caplog.text
    assert all(secret not in path.read_text() for path in (tmp_path / "out").iterdir())


def test_possible_charge_on_failed_request_can_block_a_retry(tmp_path, monkeypatch):
    secret = "local-fixture-charge-key"
    monkeypatch.setenv("NEBIUS_API_KEY", secret)
    monkeypatch.setattr("tread_quant.report_panel.sleep", lambda _: None)
    prices = {judge: (Decimal(1), Decimal(1)) for judge in DEFAULT_JUDGES}
    opts = PanelOptions("gpt-oss", max_usd=Decimal("1.5"), prices=prices)
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as http,
        OpenAI(base_url=DEFAULT_BASE_URL, api_key=secret, max_retries=0, http_client=http) as sdk,
        pytest.raises(PanelAbort, match="budget cannot cover"),
    ):
        _run(tmp_path, OpenAITransport(sdk), opts)
    assert len(calls) == 1
    accounting = _log(tmp_path)[-1]
    assert (accounting["api_retries"], accounting["api_errors"], accounting["input_tokens"]) == (0, 1, 0)
    assert accounting["unconfirmed_usd_reserved"] > 1


def test_bootstrap_resamples_items_not_individual_seeds(tmp_path):
    arms = []
    for arm in ("base", "tuned"):
        files = [_arm(tmp_path, arm, [("a", arm), ("z", arm)], seed=seed) for seed in range(3)]
        arms.append(load_arm(list(reversed(files)) if arm == "tuned" else files))
    verdicts = ["B", "A"] * 9 + ["A", "B"] * 9
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("NEBIUS_API_KEY", raising=False)
        replay = _replay(tmp_path, [_verdict(winner) for winner in verdicts])
        summary = _run(tmp_path, replay, PanelOptions("qwen", bootstrap_seed=53), arms=arms)
        replay.close()
    assert summary["panel"] == {"win": 3, "tie": 0, "loss": 3, "win_rate": 0.5, "ci_lo": 0.0, "ci_hi": 1.0}
    assert [(row["item_id"], row["seed"]) for row in _log(tmp_path) if row["type"] == "pair"] == [
        (item, seed) for item in ("a", "z") for seed in range(3)
    ]


@pytest.mark.parametrize("ids, seed", [("other", 0), ("item-1", 1)])
def test_mismatched_items_or_seeds_stop_before_request(tmp_path, ids, seed):
    base, _ = _arms(tmp_path, ("item-1",))
    tuned = load_arm([_arm(tmp_path, "different", [(ids, "report")], seed=seed)])
    replay = _replay(tmp_path, [])
    with pytest.raises(ValueError, match="item and seed sets"):
        _run(tmp_path, replay, arms=(base, tuned))
    replay.close()
    assert not replay.requests and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "family, model",
    [("Qwen3", "Qwen/Qwen3-235B-A22B"), ("qwen", "deepseek-ai/Distill-Qwen-32B"), ("gemma", "openai/gpt-oss-120b")],
)
def test_excluded_families_are_refused_before_request(tmp_path, family, model):
    replay = _replay(tmp_path, [])
    with pytest.raises(ValueError, match="excluded family"):
        _run(tmp_path, replay, PanelOptions(family, judges=(*DEFAULT_JUDGES[:2], model)))
    replay.close()
    assert not replay.requests


def test_module_cli_replays_unstamped_halo_files_with_explicit_seeds(tmp_path, monkeypatch):
    base = _arm(tmp_path, "base", [("item-1", "base report")])
    tuned = _arm(tmp_path, "tuned", [("item-1", "tuned report")])
    for path in (base, tuned):
        meta, episode = [json.loads(line) for line in path.read_text().splitlines()]
        del meta["seed"]
        path.write_text(json.dumps(meta) + "\n" + json.dumps(episode) + "\n")
    with pytest.raises(ValueError, match="sampling seed"):
        load_arm([base])
    _replay(tmp_path, [_verdict("tie")] * 6).close()
    monkeypatch.delenv("NEBIUS_API_KEY", raising=False)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tread_quant.report_panel",
            "--base",
            str(base),
            "--tuned",
            str(tuned),
            "--base_seed",
            "7",
            "--tuned_seed",
            "7",
            "--student_family",
            "qwen",
            "--replay",
            str(tmp_path / "replay.jsonl"),
            "--out_dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert _log(tmp_path)[0]["seed"] == 7


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
