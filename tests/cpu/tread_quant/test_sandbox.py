"""The confined grader: canaries a model-written script must not get past. Skipped where bubblewrap cannot run."""

import subprocess
import time

import pytest

from tests.cpu.tread_quant.workdir_sandbox import WorkdirSandbox
from tread_quant.runner import LocalExecutor
from tread_quant.sandbox import BwrapExecutor, HaloSandboxExecutor, build_executor


def _jail() -> BwrapExecutor | None:
    try:
        jail = BwrapExecutor()
    except RuntimeError:
        return None
    probe = jail.run("from pathlib import Path\nPath('out/ok').write_text('1')\n", {}, collect=("ok",))
    return jail if probe.ok and probe.outputs.get("ok") == "1" else None


JAIL = _jail()
needs_jail = pytest.mark.skipif(JAIL is None, reason="bubblewrap with unprivileged user namespaces is not available")
INPUTS = {"data/x.csv": "a\n1\n"}


def _run(script: str, timeout: float = 20.0):
    assert JAIL is not None
    return JAIL.run(script, INPUTS, collect=("o.txt",), timeout=timeout)


@needs_jail
def test_a_script_reads_its_inputs_and_writes_out():
    result = _run("from pathlib import Path\nPath('out/o.txt').write_text(Path('data/x.csv').read_text())\n")
    assert result.ok and result.outputs["o.txt"] == "a\n1\n"


@needs_jail
@pytest.mark.parametrize("target", ["data/x.csv", "solution.py"])
def test_inputs_and_the_script_are_read_only(target):
    result = _run(f"open({target!r}, 'a').write('x')\n")
    assert result.returncode != 0 and "Read-only file system" in result.stderr
    assert result.inputs_changed == ()


@needs_jail
def test_there_is_no_network():
    script = (
        "import socket\nfrom pathlib import Path\n"
        "try:\n    socket.create_connection(('1.1.1.1', 53), timeout=3)\n    r = 'connected'\n"
        "except OSError:\n    r = 'blocked'\nPath('out/o.txt').write_text(r)\n"
    )
    assert _run(script).outputs["o.txt"] == "blocked"


@needs_jail
def test_host_files_tmp_and_environment_do_not_reach_the_script(tmp_path, monkeypatch):
    canary = tmp_path / "host-secret.txt"
    canary.write_text("secret")
    monkeypatch.setenv("TREAD_QUANT_CANARY_KEY", "secret")
    script = (
        "import os\nfrom pathlib import Path\n"
        f"Path('out/o.txt').write_text(repr((os.path.exists({str(canary)!r}), os.listdir('/tmp'), "
        "sorted(k for k in os.environ if 'CANARY' in k))))\n"
    )
    assert _run(script).outputs["o.txt"] == "(False, [], [])"


@needs_jail
def test_a_timed_out_script_leaves_no_process_behind():
    marker = f"tread-quant-orphan-{time.time_ns()}"
    script = f"import subprocess, time\nsubprocess.Popen(['sh', '-c', 'exec -a {marker} sleep 300'])\ntime.sleep(60)\n"
    result = _run(script, timeout=2.0)
    assert result.timed_out
    time.sleep(0.5)
    found = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True).stdout.strip()
    assert found == ""


def test_the_unconfined_executor_says_so():
    assert LocalExecutor().confined is False
    assert build_executor("local").confined is False
    with pytest.raises(ValueError, match="unknown executor backend"):
        build_executor("docker")


def test_staged_replay_refuses_a_writable_workspace_backend():
    backend = WorkdirSandbox()
    run = HaloSandboxExecutor(backend).run("print('fit')", INPUTS, argv=("fit",))
    assert run.infra_error and "read-only" in run.infra_error
    assert not backend.opened


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
