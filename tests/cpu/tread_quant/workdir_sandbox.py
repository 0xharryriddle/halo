"""A plain working-directory sandbox for driving the tread_quant environment in CPU tests: every session is a fresh
temporary directory and every run a subprocess of this interpreter. It isolates nothing and says so."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxResult


class WorkdirSession(SandboxSession):
    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="tq-session-"))

    def run(
        self,
        code: str,
        *,
        stdin: str = "",
        timeout: float = SANDBOX_DEFAULT_TIMEOUT,
        language: str = "python",
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        for name, text in (files or {}).items():
            self.write_file(name, text)
        if language == "python":
            (self.root / "main.py").write_text(code)
            argv = [sys.executable, "-s", "-E", "main.py"]
        elif language == "bash":
            (self.root / "main.sh").write_text(code)
            argv = ["bash", "main.sh"]
        else:
            return SandboxResult(error=f"unsupported language {language!r}")
        try:
            proc = subprocess.run(argv, cwd=self.root, input=stdin, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return SandboxResult(timed_out=True)
        return SandboxResult(stdout=proc.stdout, stderr=proc.stderr, returncode=proc.returncode)

    def write_file(self, path: str, content: str) -> None:
        self.reject_unsafe_path(path)
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        target = self.root / path
        return target.read_text() if target.is_file() else None

    def list_files(self) -> list[str]:
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file())

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


class WorkdirSandbox(SandboxExecutor):
    isolated = False

    def __init__(self) -> None:
        self.opened: list[WorkdirSession] = []

    def open_session(self) -> WorkdirSession:
        session = WorkdirSession()
        self.opened.append(session)
        return session
