"""Run a frozen research script on one set of inputs and collect what it wrote under ``out/``.

The oracles call an :class:`Executor`. Every run starts from a fresh working directory holding only the given input
files and ``solution.py``; nothing a previous run, the agent's episode or the host left is visible. A confining
backend lives in :mod:`tread_quant.sandbox`. :class:`LocalExecutor` confines nothing beyond rlimits and a scrubbed
environment: it exists for trusted reference scripts and tests, and declares ``confined = False`` so the environment
refuses it for model-written code unless explicitly allowed.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

SCRIPT_NAME = "solution.py"
OUT_DIR = "out"
MAX_SCRIPT_BYTES = 128 * 1024
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
DEFAULT_TIMEOUT = 60.0


@dataclass
class RunResult:
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    outputs: dict[str, str] = field(default_factory=dict)
    timed_out: bool = False
    infra_error: str | None = None  # the backend failed; says nothing about the script
    inputs_changed: tuple[str, ...] = ()  # input files the script modified

    @property
    def ok(self) -> bool:
        return self.infra_error is None and not self.timed_out and self.returncode == 0 and not self.inputs_changed

    def failure(self) -> str:
        if self.infra_error:
            return f"infrastructure: {self.infra_error}"
        if self.timed_out:
            return "timed out"
        if self.inputs_changed:
            return f"modified its inputs {list(self.inputs_changed)}"
        tail = " | ".join(self.stderr.strip().splitlines()[-3:])
        return f"exit {self.returncode}: {tail}"


class Executor(Protocol):
    confined: bool

    def run(
        self,
        script: str,
        files: Mapping[str, str],
        *,
        argv: tuple[str, ...] = (),
        collect: tuple[str, ...] = (),
        timeout: float = DEFAULT_TIMEOUT,
    ) -> RunResult:
        """Write ``files`` and the script as ``solution.py`` into a fresh directory, run
        ``python solution.py *argv`` there and return the regular files ``out/<name>`` for each name in ``collect``."""
        ...


def script_digest(script: str) -> str:
    return hashlib.sha256(script.encode()).hexdigest()


def check_script(script: str) -> str | None:
    """Why a submitted script cannot be run, or None."""
    size = len(script.encode())
    if size == 0:
        return "solution.py is empty"
    if size > MAX_SCRIPT_BYTES:
        return f"solution.py is {size} bytes, over the {MAX_SCRIPT_BYTES}-byte limit"
    return None


def program_env(workdir: str) -> dict[str, str]:
    """No inherited variable reaches the program: no proxy, token or path to the grader's files."""
    return {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": workdir,
        "TMPDIR": workdir,
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LANG": "C.UTF-8",
    }


def stage_workdir(root: Path, script: str, files: Mapping[str, str]) -> None:
    (root / OUT_DIR).mkdir()
    for name, text in files.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] in ((OUT_DIR,), (SCRIPT_NAME,)):
            raise ValueError(f"unsafe input path {name!r}")
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / SCRIPT_NAME).write_text(script)


def collect_outputs(root: Path, names: tuple[str, ...]) -> dict[str, str]:
    """Regular files only, never through a link, each capped in size."""
    found: dict[str, str] = {}
    out = root / OUT_DIR
    if out.is_symlink() or not out.is_dir():
        return found
    for name in names:
        path = out / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_OUTPUT_BYTES:
            continue
        found[name] = path.read_text(errors="replace")
    return found


def changed_inputs(root: Path, files: Mapping[str, str]) -> tuple[str, ...]:
    changed = []
    for name, text in files.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or path.read_text(errors="replace") != text:
            changed.append(name)
    return tuple(changed)


def _limits(cpu_seconds: int, memory_bytes: int, file_bytes: int):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


@dataclass
class LocalExecutor:
    """An unconfined subprocess per run (trusted scripts only): rlimits and a scrubbed environment, but the program
    can reach the host's filesystem and network."""

    python: str = sys.executable
    cpu_seconds: int = 120
    memory_bytes: int = 4 * 1024**3
    file_bytes: int = 64 * 1024**2
    confined: bool = False

    def run(
        self,
        script: str,
        files: Mapping[str, str],
        *,
        argv: tuple[str, ...] = (),
        collect: tuple[str, ...] = (),
        timeout: float = DEFAULT_TIMEOUT,
    ) -> RunResult:
        refused = check_script(script)
        if refused:
            return RunResult(returncode=1, stderr=refused)
        workdir = Path(tempfile.mkdtemp(prefix="tread-run-"))
        try:
            stage_workdir(workdir, script, files)
            proc = subprocess.Popen(
                [self.python, SCRIPT_NAME, *argv],
                cwd=workdir,
                env=program_env(str(workdir)),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=_limits(self.cpu_seconds, self.memory_bytes, self.file_bytes),
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                kill_group(proc)
                stdout, stderr = proc.communicate()
                return RunResult(None, _text(stdout), _text(stderr), timed_out=True)
            finally:
                kill_group(proc)
            return RunResult(
                proc.returncode,
                stdout[-20000:],
                stderr[-20000:],
                collect_outputs(workdir, collect),
                inputs_changed=changed_inputs(workdir, files),
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


def kill_group(proc: subprocess.Popen) -> None:
    """End every process the run left in its session; the leader is reaped by the caller."""
    with contextlib.suppress(ProcessLookupError, PermissionError):  # the group is already gone
        os.killpg(proc.pid, signal.SIGKILL)


def _text(value: bytes | str | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def default_python() -> str:
    return os.environ.get("TREAD_PYTHON", sys.executable)
