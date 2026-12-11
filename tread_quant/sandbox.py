"""Confined replay: run a frozen script on fresh, read-only inputs where it cannot reach the network, the host's files,
another run's directory or the grader's truth.

Two confining backends share the :class:`~tread_quant.runner.Executor` contract:

- :class:`BwrapExecutor` runs each replay under an unprivileged bubblewrap jail: fresh user, PID, mount, IPC, UTS,
  cgroup and network namespaces; only the system and interpreter trees bound read-only; the inputs (``data/``,
  ``state/`` and ``solution.py``) bound read-only over a fresh writable working directory; a private ``/tmp``; no
  inherited environment. When the jail's runner is killed its PID namespace dies with it, so no descendant
  outlives a run. It needs no root, which Halo's own bubblewrap backend does.
- :class:`HaloSandboxExecutor` uses a fresh Halo session per replay. Staged runs need a private sandbox with
  read-only input files; other runs check that the program left its inputs unchanged.

:func:`build_executor` picks one by name. ``local`` (:class:`~tread_quant.runner.LocalExecutor`) is unconfined and is
marked so; the Halo environment refuses it for model-written code unless told otherwise.
"""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tread_quant.runner import (
    DEFAULT_TIMEOUT,
    MAX_OUTPUT_BYTES,
    OUT_DIR,
    SCRIPT_NAME,
    Executor,
    LocalExecutor,
    RunResult,
    changed_inputs,
    check_script,
    collect_outputs,
    kill_group,
    program_env,
    stage_workdir,
)

JAIL_WORKDIR = "/work"
SYSTEM_BINDS = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/alternatives",
    "/opt",
)
READONLY_DIRS = ("data", "state")
# bwrap's own setup failures start with this prefix on stderr and exit 1 before the program runs.
_BWRAP_PREFIX = "bwrap: "

# A launcher run as the Halo session's program: it executes solution.py as __main__ with the stage arguments.
_LAUNCHER = """import runpy, sys
sys.argv = ["solution.py", *{argv!r}]
runpy.run_path("solution.py", run_name="__main__")
"""


def _interpreter_binds(python: str) -> list[str]:
    """The trees the interpreter and its packages live in, when they are outside the system binds."""
    paths = {sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(python))}
    out = []
    for path in sorted(paths):
        real = os.path.realpath(path)
        if not any(real == p or real.startswith(p + "/") for p in SYSTEM_BINDS) and os.path.isdir(real):
            out.append(real)
    return out


def _limits(cpu_seconds: int, file_bytes: int, open_files: int):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (open_files, open_files))

    return apply


@dataclass
class BwrapExecutor:
    """One unprivileged bubblewrap jail per run. Memory is capped with ``RLIMIT_AS`` inside the jail; a process
    count cap needs a cgroup, which an unprivileged jail cannot create, so none is claimed."""

    python: str = os.path.abspath(sys.executable)  # a literal `..` in argv[0] cannot be exec'd inside the jail
    bwrap: str | None = None
    cpu_seconds: int = 120
    memory_bytes: int = 4 * 1024**3
    file_bytes: int = 64 * 1024**2
    open_files: int = 256
    confined: bool = True
    extra_ro_binds: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.bwrap = self.bwrap or shutil.which("bwrap")
        if not self.bwrap:
            raise RuntimeError("the bwrap backend needs bubblewrap's `bwrap` on PATH")

    def command(self, workdir: Path, argv: tuple[str, ...]) -> list[str]:
        cmd = [str(self.bwrap), "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
        for path in (*SYSTEM_BINDS, *_interpreter_binds(self.python), *self.extra_ro_binds):
            cmd += ["--ro-bind-try", path, path]
        cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        if argv in (("fit",), ("predict",)):
            cmd += ["--ro-bind", str(workdir), JAIL_WORKDIR]
            cmd += ["--bind", str(workdir / OUT_DIR), f"{JAIL_WORKDIR}/{OUT_DIR}"]
        else:
            cmd += ["--bind", str(workdir), JAIL_WORKDIR]
            for name in (*READONLY_DIRS, SCRIPT_NAME):
                if (workdir / name).exists():
                    cmd += ["--ro-bind", str(workdir / name), f"{JAIL_WORKDIR}/{name}"]
        cmd += ["--chdir", JAIL_WORKDIR]
        for key, value in program_env(JAIL_WORKDIR).items():
            cmd += ["--setenv", key, value]
        # The address-space cap applies inside the jail only: bwrap itself maps more than a small program needs.
        limit = f'ulimit -v {self.memory_bytes // 1024}; exec "$@"'
        return [*cmd, "/bin/sh", "-c", limit, "tread-jail", self.python, "-s", SCRIPT_NAME, *argv]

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
        if self.extra_ro_binds and argv in (("fit",), ("predict",)):
            return RunResult(None, infra_error="staged runs cannot expose additional host mounts")
        retries_left = 2
        while True:
            workdir = Path(tempfile.mkdtemp(prefix="tread-jail-"))
            try:
                stage_workdir(workdir, script, files)
                proc = subprocess.Popen(
                    self.command(workdir, argv),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    preexec_fn=_limits(self.cpu_seconds, self.file_bytes, self.open_files),
                    start_new_session=True,
                )
                try:
                    stdout, stderr = proc.communicate(timeout=timeout)
                except subprocess.TimeoutExpired:
                    kill_group(proc)
                    stdout, stderr = proc.communicate()
                    return RunResult(None, stdout[-20000:], stderr[-20000:], timed_out=True)
                finally:
                    kill_group(proc)
                if proc.returncode == 1 and stderr.startswith(_BWRAP_PREFIX):
                    # gVisor can transiently fail while configuring the jail's loopback interface.
                    if retries_left:
                        retries_left -= 1
                        continue
                    return RunResult(proc.returncode, stdout, stderr, infra_error=stderr.strip().splitlines()[0])
                return RunResult(
                    proc.returncode,
                    stdout[-20000:],
                    stderr[-20000:],
                    collect_outputs(workdir, collect),
                    inputs_changed=changed_inputs(workdir, files),
                )
            finally:
                shutil.rmtree(workdir, ignore_errors=True)


@dataclass
class HaloSandboxExecutor:
    """A fresh Halo sandbox session per run; confined exactly when the Halo backend says it is."""

    sandbox: Any  # halo.environments.sandbox.base.SandboxExecutor
    confined: bool = field(init=False)

    def __post_init__(self) -> None:
        self.confined = bool(self.sandbox.isolated)

    def run(
        self,
        script: str,
        files: Mapping[str, str],
        *,
        argv: tuple[str, ...] = (),
        collect: tuple[str, ...] = (),
        timeout: float = DEFAULT_TIMEOUT,
    ) -> RunResult:
        from halo.environments.sandbox.results import SandboxInfraError  # noqa: PLC0415 — optional Halo backend

        refused = check_script(script)
        if refused:
            return RunResult(returncode=1, stderr=refused)
        staged = argv in (("fit",), ("predict",))
        open_session = self.sandbox.open_session
        payload = {**files, SCRIPT_NAME: script}
        options = {}
        if staged:
            open_session = getattr(self.sandbox, "open_private_session", None)
            if not self.confined or open_session is None:
                return RunResult(None, infra_error="staged runs require bwrap or a private, read-only sandbox")
            options["writable_dir"] = OUT_DIR
        else:
            payload[f"{OUT_DIR}/.keep"] = ""
        try:
            with open_session() as session:
                result = session.run(
                    _LAUNCHER.format(argv=list(argv)), language="python", files=payload, timeout=timeout, **options
                )
                if result.error:
                    return RunResult(result.returncode, result.stdout, result.stderr, infra_error=result.error)
                outputs = {}
                for name in collect:
                    text = session.read_file(f"{OUT_DIR}/{name}")
                    if text is not None and (not staged or len(text.encode()) <= MAX_OUTPUT_BYTES):
                        outputs[name] = text
                changed = () if staged else tuple(p for p, text in files.items() if session.read_file(p) != text)
        except SandboxInfraError as exc:
            return RunResult(None, infra_error=str(exc))
        return RunResult(
            result.returncode,
            result.stdout[-20000:],
            result.stderr[-20000:],
            outputs,
            timed_out=result.timed_out,
            inputs_changed=changed,
        )


def build_executor(backend: str = "bwrap", **options: Any) -> Executor:
    """``bwrap`` (unprivileged jail), ``local`` (unconfined; trusted scripts only) or ``halo:<backend>`` (a Halo
    sandbox backend such as ``halo:bubblewrap``)."""
    if backend == "bwrap":
        return BwrapExecutor(**options)
    if backend == "local":
        return LocalExecutor(**options)
    if backend.startswith("halo:"):
        from halo.environments.sandbox.factory import build_sandbox  # noqa: PLC0415 — Halo is optional for tread_quant

        return HaloSandboxExecutor(build_sandbox(backend=backend.split(":", 1)[1], **options))
    raise ValueError(f"unknown executor backend {backend!r}: expected bwrap, local or halo:<backend>")
