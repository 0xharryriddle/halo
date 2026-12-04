"""Fit-only editing followed by a sealed, read-only prediction view for one Halo episode."""

from pathlib import PurePosixPath
from typing import NoReturn

from halo.environments.sandbox.base import SANDBOX_DEFAULT_TIMEOUT, SandboxSession
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from tread_quant.contract import ContractError
from tread_quant.items import FIT, FIT_STATE, Item
from tread_quant.oracles import PASS, check_fit
from tread_quant.runner import OUT_DIR, SCRIPT_NAME, Executor, RunResult, script_digest

_FIT_OUTPUT = f"{OUT_DIR}/{FIT}"
# Negative controls in the initial workspace, also reserved for the lifetime of the episode.
_WITHHELD = ("data/holdout.csv", "private/labels.csv", "cache/holdout.json")


class StagedWorkspace(SandboxSession):
    def __init__(self, workspace: SandboxSession, item: Item, executor: Executor, *, isolated_tools: bool):
        if item.predict_files is None or not item.output.staged:
            raise ValueError("staged workspaces require fit and predict inputs")
        self.workspace: SandboxSession | None = workspace
        self.item = item
        self.executor = executor
        self.isolated_tools = isolated_tools
        self.predict_files = item.predict_files
        self.script: str | None = None
        self.fit: str | None = None
        self.fit_matches = False
        self.outputs: dict[str, str] = {}
        self.denied: list[str] = []
        self.committed = False
        self.forbidden = {*_WITHHELD, FIT_STATE} | (self.predict_files.keys() - item.files.keys())
        visible = set(workspace.list_files())
        if visible != item.files.keys() or any(workspace.read_file(p) is not None for p in self.forbidden):
            raise SandboxInfraError("fit workspace does not contain exactly the contracted calibration inputs")
        mounts = {}
        for path, text in item.files.items():
            if workspace.read_file(path) != text:
                raise SandboxInfraError("fit workspace differs from the contracted calibration bytes")
            mounts[path] = script_digest(text)
        self.receipt = {
            "committed": False,
            "denied": self.denied,
            "split": item.split,
            "cuts": item.cuts,
            "fit_files_sha256": mounts,
            "canaries": dict.fromkeys(sorted(self.forbidden), "absent"),
        }

    def read_file(self, path: str) -> str | None:
        path = self._path(path)
        if path in _WITHHELD or (not self.committed and path in self.forbidden):
            self._deny(f"read:{path}", "that input is not available in this stage")
        if self.workspace is not None:
            return self.workspace.read_file(path)
        if path == SCRIPT_NAME:
            return self.script
        if path == FIT_STATE:
            return self.fit
        return self.outputs.get(path) if path.startswith(f"{OUT_DIR}/") else self.predict_files.get(path)

    def write_file(self, path: str, content: str) -> None:
        path = self._path(path)
        if self.workspace is None:
            self._deny(f"write:{path}" if path in (SCRIPT_NAME, FIT_STATE, _FIT_OUTPUT) else "write", "fit is sealed")
        if path in self.forbidden:
            self._deny(f"write:{path}", "that path is reserved")
        self.workspace.write_file(path, content)

    def list_files(self) -> list[str]:
        if self.workspace is not None:
            return self.workspace.list_files()
        return sorted([*self.predict_files, FIT_STATE, SCRIPT_NAME, *self.outputs])

    def run(self, code, *, stdin="", timeout=SANDBOX_DEFAULT_TIMEOUT, language="python", files=None) -> SandboxResult:
        if self.workspace is None:
            self._deny(f"run:{language}", "fit is sealed; use read_file or frozen prediction")
        if not self.isolated_tools:
            raise ValueError("staged shell and Python tools require a confined fit sandbox; use file tools")
        return self.workspace.run(code, stdin=stdin, timeout=timeout, language=language, files=files)

    def run_solution(self, stage: str, timeout: float) -> str:
        if self.receipt.get("commit_rejected"):
            return "Error: the fit commit was rejected; test inputs remain withheld."
        if stage not in ("fit", "predict"):
            raise ValueError("a staged solution requires fit, then predict")
        if not self.executor.confined:
            raise SandboxInfraError("staged solutions require a confined executor with read-only inputs")
        if stage == "fit":
            if self.workspace is None:
                self._deny("refit", "the fit and script are sealed")
            self.fit = self.script = None
            script = self.workspace.read_file(SCRIPT_NAME)
            if script is None:
                return f"Error: there is no {SCRIPT_NAME} in the workspace yet."
            run = self.executor.run(script, self.item.files, argv=(stage,), collect=(FIT,), timeout=timeout)
            if not run.ok:
                return self._failure(run)
            text = run.outputs.get(FIT)
            try:
                checked = check_fit(self.item, text)
            except ContractError as exc:
                return f"Error: {exc}"
            # Keep independent truth out of the editable phase: a commit decision cannot be retried.
            self.fit_matches = checked.status == PASS
            assert text is not None
            self.workspace.write_file(_FIT_OUTPUT, text)
            self.script, self.fit = script, text
            return f"Fit ready. Call predict to commit these bytes.\nout/ now holds: {_FIT_OUTPUT}"

        if not self.committed:
            if self.fit is None or self.script is None:
                self._deny("premature_predict", "run a valid fit before predict")
            assert self.workspace is not None
            if (
                self.workspace.read_file(SCRIPT_NAME) != self.script
                or self.workspace.read_file(_FIT_OUTPUT) != self.fit
            ):
                return "Error: script or fit changed; run fit again before committing."
            if not self.fit_matches:
                self.receipt["commit_rejected"] = True
                return "Error: the fit commit was rejected; test inputs remain withheld."
            self.close()
            self.receipt.update(
                committed=True,
                script_sha256=script_digest(self.script),
                fit=self.fit,
                fit_sha256=script_digest(self.fit),
                predict_files_sha256={p: script_digest(t) for p, t in self.predict_files.items()},
            )
            self.committed = True
        assert self.script is not None and self.fit is not None
        self.outputs.clear()
        run = self.executor.run(
            self.script,
            {**self.predict_files, FIT_STATE: self.fit},
            argv=(stage,),
            collect=self.item.output.collect(),
            timeout=timeout,
        )
        if not run.ok:
            failure = self._failure(run)
            self.receipt["predict_error"] = failure[:500]
            return failure
        self.receipt.pop("predict_error", None)
        self.outputs = {f"{OUT_DIR}/{p}": text for p, text in run.outputs.items()}
        self.receipt["predict_output_sha256"] = {p: script_digest(t) for p, t in self.outputs.items()}
        return f"Prediction used the sealed fit.\nout/ now holds: {', '.join(sorted(self.outputs)) or 'nothing'}"

    def close(self) -> None:
        if self.workspace is not None:
            self.workspace.close()
            self.workspace = None

    def _path(self, path: str) -> str:
        try:
            self.reject_unsafe_path(path)
        except ValueError:
            self._deny("unsafe_path", "use a workspace-relative file path")
        return str(PurePosixPath(path))

    def _deny(self, event: str, reason: str) -> NoReturn:
        self.denied.append(event)
        raise ValueError(reason)

    @staticmethod
    def _failure(run: RunResult) -> str:
        if run.infra_error:
            raise SandboxInfraError(run.infra_error)
        return f"Error: {run.failure()}"
