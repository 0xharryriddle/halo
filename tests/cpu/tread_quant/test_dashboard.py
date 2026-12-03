"""Dashboard contracts for on-disk Halo artifacts, loopback HTTP, and offline export."""

import json
import os
import re
import subprocess
import sys
from http.client import HTTPConnection
from pathlib import Path
from threading import Thread

import pytest

from tread_quant.dashboard import collect
from tread_quant.dashboard import server as dashboard_server

FIXTURES = Path(__file__).with_name("fixtures_dashboard")


def test_collect_full_run():
    run = collect.collect_run(FIXTURES / "full")
    assert (run["model"], run["method"]) == ("openai/gpt-oss-20b", "Environmental GRPO (tread_quant)")
    assert (run["steps"], run["max_steps"], run["wall_time_s"]) == (12, 12, 321.75)
    assert run["metrics"]["training"]["loss"][-1] == [12, 0.2]
    assert run["metrics"]["outcome"]["outcome/solve_rate"][-1] == [12, 0.75]
    assert run["metrics"]["eval"]["eval_outcome/solve_rate"] == [[12, 0.625]]
    assert run["metrics"]["probe"]["probe/signal"] == [[10, 1.25]]
    assert run["last"]["episode/error_rate"] == 0
    assert run["eval"]["cells"][0]["seed"] is None
    assert run["eval"]["paired"][0]["n_pairs"] == 8
    assert run["teacher"]["by_family"]["signal-timing"]["accepted"] == 7


def test_partial_history_and_nonfinite_values():
    run = collect.collect_run(FIXTURES / "partial")
    assert run["steps"] == 7 and run["max_steps"] is None
    assert run["metrics"]["training"]["loss"] == [[2, 1.0], [4, None], [7, 0.7]]
    assert run["metrics"]["training"]["grad_norm"] == [[4, None]]
    assert run["last"]["grad_norm"] is None
    assert run["model"] is run["method"] is run["wall_time_s"] is None
    assert run["completions"] is run["eval"] is run["teacher"] is None
    json.dumps(run, allow_nan=False)


def test_empty_run_has_no_observed_values(tmp_path):
    run = collect.collect_run(tmp_path)
    assert all(
        run[key] is None
        for key in ("steps", "max_steps", "model", "method", "wall_time_s", "eval", "teacher", "completions")
    )
    assert run["metrics"] == run["last"] == {}


def test_newer_snapshot_wins_and_distinct_rows_at_one_step_survive(tmp_path):
    sources = [
        ("trainer_state.json", [{"step": 1, "loss": 1.0}, {"step": 9, "loss": 9.0}]),
        ("checkpoint-2/trainer_state.json", [{"step": 2, "loss": 3.0}]),
        ("checkpoint-10/trainer_state.json", [{"step": 2, "loss": 0.9}, {"step": 2, "eval_loss": 0.8}]),
    ]
    for order, (relative, rows) in enumerate(sources, start=1):
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"log_history": rows}), encoding="utf-8")
        os.utime(path, (order, order))
    run = collect.collect_run(tmp_path)
    assert run["metrics"]["training"]["loss"] == [[1, 1.0], [2, 0.9], [9, 9.0]]
    assert run["metrics"]["eval"]["eval_loss"] == [[2, 0.8]]


@pytest.mark.parametrize(("artifact", "key"), [("eval_summary.json", "eval"), ("teacher_funnel.json", "teacher")])
def test_refuse_unknown_version_loudly(tmp_path, artifact, key):
    (tmp_path / artifact).write_text('{"schema":"unknown/99"}', encoding="utf-8")
    run = collect.collect_run(tmp_path)
    assert run[key] is None
    assert any(
        artifact in notice and "Unsupported schema" in notice and "unknown/99" in notice for notice in run["notices"]
    )


def test_halo_run_log_supplies_method_and_final_elapsed_time(tmp_path):
    log = tmp_path / "log" / "run.log"
    log.parent.mkdir()
    log.write_text(
        "INFO - Starting SFT training (mode: lora)...\n"
        "{'loss': 0.4, 'epoch': 1.0}\n"
        "{'train_runtime': 18.25, 'train_samples_per_second': 2.5, 'epoch': 1.0}\n",
        encoding="utf-8",
    )
    run = collect.collect_run(tmp_path)
    assert run["method"] == "SFT"
    assert run["wall_time_s"] == 18.25
    assert run["steps"] is None


def test_incomplete_snapshot_does_not_hide_finished_checkpoint(tmp_path):
    (tmp_path / "trainer_state.json").write_text('{"log_history": [', encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-3"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text('{"global_step": 3}', encoding="utf-8")
    run = collect.collect_run(tmp_path)
    assert run["steps"] == 3
    assert any("trainer_state.json" in notice for notice in run["notices"])


def test_parquet_uses_halo_layout_and_recovers_text():
    pytest.importorskip("pyarrow.parquet")
    rows = collect.collect_run(FIXTURES / "full")["completions"]
    assert [(r["step"], r["phase"]) for r in rows] == [(12, "eval"), (10, "train"), (10, "train")]
    assert rows[1]["environment_reward"] == 1
    assert rows[1]["advantage"] == 0.5
    assert rows[1]["reward_components"] == {"objective": 1, "extra": None}
    assert rows[1]["reward_details"] == {"objective": "correct"}
    assert rows[2]["advantage"] is None
    assert rows[1]["completion"] == "Observed <script>unsafe()</script> & </script> text"


def test_parquet_is_optional(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    run = collect.collect_run(FIXTURES / "full")
    assert run["completions"] is None
    assert any("pyarrow" in notice for notice in run["notices"])


def test_run_does_not_follow_artifact_links_outside_its_root(tmp_path):
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "trainer_state.json").write_text('{"global_step": 404}', encoding="utf-8")
    root = tmp_path / "run"
    root.mkdir()
    (root / "checkpoint-404").symlink_to(outside, target_is_directory=True)
    (root / "trainer_state.json").symlink_to(outside / "trainer_state.json")
    assert collect.collect_run(root)["steps"] is None


def test_server_routes_are_read_only_and_indexed():
    with dashboard_server.build_server([FIXTURES / "full", FIXTURES / "partial"], port=0, refresh=23) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            connection.request("GET", "/")
            response = connection.getresponse()
            assert response.status == 200 and b"Halo training dashboard" in response.read()
            assert response.getheader("X-Content-Type-Options") == "nosniff"
            connection.request("GET", "/api/runs")
            response = connection.getresponse()
            assert response.getheader("Content-Type", "").startswith("application/json")
            assert json.loads(response.read()) == {
                "runs": [{"id": 0, "name": "full"}, {"id": 1, "name": "partial"}],
                "refresh": 23,
            }
            connection.request("GET", "/api/runs/1")
            assert json.loads(connection.getresponse().read())["steps"] == 7
            for path in (
                "/api/runs/2",
                "/api/runs/-1",
                "/api/runs/0/../1",
                "/api/runs/%2e%2e%2f0",
                "/../trainer_state.json",
                "/api/runs/0?path=../",
            ):
                connection.request("GET", path)
                response = connection.getresponse()
                assert response.status == 404, path
                assert json.loads(response.read())["error"] == "Not found"
            connection.request("POST", "/api/runs/0")
            response = connection.getresponse()
            assert response.status in (405, 501)
            response.read()
            connection.request("GET", "/api/runs/0", headers={"Host": "unrelated.invalid"})
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            connection.close()
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_cli_exports_single_offline_html(tmp_path):
    out = tmp_path / "snapshot.html"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tread_quant.dashboard",
            "--runs",
            str(FIXTURES / "full"),
            str(FIXTURES / "partial"),
            "--export",
            str(out),
        ],
        check=True,
    )
    page = out.read_text(encoding="utf-8")
    assert list(tmp_path.iterdir()) == [out]
    assert "http://" not in page and "https://" not in page
    assert "<script src=" not in page and '<link rel="stylesheet"' not in page
    data = re.search(r'<script id="snapshot" type="application/json">(.*?)</script>', page, re.S)
    assert data and [run["steps"] for run in json.loads(data[1])["runs"]] == [12, 7]


def test_export_escapes_script_tags_and_round_trips(tmp_path):
    pytest.importorskip("pyarrow.parquet")
    out = tmp_path / "snapshot.html"
    dashboard_server.export_dashboard([FIXTURES / "full"], out)
    page = out.read_text(encoding="utf-8")
    assert "<script>unsafe()" not in page
    data = re.search(r'<script id="snapshot" type="application/json">(.*?)</script>', page, re.S)
    assert data and r"\u003cscript\u003e" in data[1]
    assert (
        json.loads(data[1])["runs"][0]["completions"][1]["completion"]
        == "Observed <script>unsafe()</script> & </script> text"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
