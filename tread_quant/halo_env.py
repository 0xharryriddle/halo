"""Halo workspace tools, staged holdout custody and binary executable grading for Tread-Quant.

An episode rebuilds one trusted manifest item. The final answer is graded in fresh replays of the saved script
or, on a staged item, the script and fit state sealed before prediction. Infrastructure faults void the episode.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Any

from halo.config_validation import require_bool, require_finite
from halo.env import env_str
from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.modal_sandbox import require_modal
from halo.environments.sandbox.repl import format_sandbox_repl_output
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from halo.environments.tools.toolsets import (
    build_session_bash_tools,
    build_session_code_tools,
    build_session_file_tools,
)
from tread_quant.families import get_family
from tread_quant.items import TRAIN, Item
from tread_quant.oracle_provenance import oracle_digest
from tread_quant.oracles import FAIL, PROBES, Grade, grade, grade_seed, stage_refusal_probe
from tread_quant.runner import MAX_SCRIPT_BYTES, SCRIPT_NAME, Executor, script_digest
from tread_quant.sandbox import BwrapExecutor, HaloSandboxExecutor, build_executor
from tread_quant.stages import StagedWorkspace
from tread_quant.store import Manifest

logger = logging.getLogger(__name__)

ITEM_ID_FIELD = "item_id"
ITEM_KEY = "tread_quant_item_id"
VERDICT_KEY = (
    "tread_quant_verdict"  # probe statuses, the reward and the variant: grader-side, never shown to the model
)

# Per episode, so concurrent episodes on one environment instance each work in their own session.
_ACTIVE_SESSION: ContextVar = ContextVar("tread_quant_active_session", default=None)

_DEFAULT_MAX_TURNS = 8
_DEFAULT_MAX_TOOL_CALLS_PER_TURN = 1
# One tool reply, in characters. Digit-dense CSV costs about one Qwen token per character, and the serving window is
# 20480 tokens, of which the prompt takes up to ~4k and the episode's generations up to 6912 (9216 for gpt-oss, whose
# tokenizer packs digits): Halo's default 16384 chars was one reply bigger than the whole window. 2048 keeps all eight
# replies of an episode inside the window.
_DEFAULT_MAX_OBSERVATION_CHARS = 2048
_SLICE_LINES = 20
_OMITTED = "\n…[{dropped} of {total} chars omitted.{hint}]\n"
# Only where a shell or interpreter is allowed: after a staged item's predict commit the workspace is sealed, and
# any run call there voids the episode's reward.
_PAGING_HINT = (
    " Read the rest in slices: run_bash_command with `sed -n {first},{last}p FILE`, or run_python on the file."
)


def _format_task_limits(max_turns: int, max_tool_calls_per_turn: int) -> str:
    turns = "turn" if max_turns == 1 else "turns"
    calls = "one tool call" if max_tool_calls_per_turn == 1 else f"at most {max_tool_calls_per_turn} tool calls"
    return f"You have at most {max_turns} {turns}, with {calls} per turn."


_DEFAULT_TASK_LIMITS = _format_task_limits(_DEFAULT_MAX_TURNS, _DEFAULT_MAX_TOOL_CALLS_PER_TURN)
SYSTEM_PROMPT = (
    """You are a quantitative research engineer. Each task gives you data files in your workspace and \
asks for a research script, `solution.py`, and a final answer.

Work in the workspace with the tools: read and write files, run shell commands and Python, and run your solution the \
way it will be graded with `run_solution`. The grader runs the `solution.py` saved in the workspace when you give \
your final answer, again, on fresh copies of the inputs, in a sandbox with no network, and checks its output files \
and your final answer. A solution that is not saved in the workspace earns nothing.

Follow the task's conventions exactly. When the data cannot support a requested result, say so in the final answer \
in the form the task gives instead of inventing a value."""
    + "\n\n"
    + _DEFAULT_TASK_LIMITS
)

# Runs solution.py as `python solution.py [stage]` from a clean out/, as the grader does. For the predict stage, the
# fit stage's out/fit.json is committed to state/fit.json first, as the grader commits it.
_LAUNCHER = """import os, runpy, shutil, sys
stage = {stage!r}
if stage == "predict":
    if not os.path.isfile("out/fit.json"):
        sys.exit("run the fit stage first: there is no out/fit.json to commit")
    os.makedirs("state", exist_ok=True)
    shutil.copyfile("out/fit.json", "state/fit.json")
shutil.rmtree("out", ignore_errors=True)
os.makedirs("out")
sys.argv = ["solution.py", *([stage] if stage else [])]
runpy.run_path("solution.py", run_name="__main__")
"""


def _bound_session() -> SandboxSession | None:
    bound = _ACTIVE_SESSION.get()
    if isinstance(bound, SandboxInfraError):
        raise bound
    return bound


def _session(getter) -> SandboxSession:
    session = getter()
    if session is None:
        raise SandboxInfraError("no active sandbox session for this episode")
    return session


def build_run_solution_tool(session_getter, timeout: float) -> NativeToolRegistry:
    def run_solution(stage: str = "") -> str:
        if stage not in ("", "fit", "predict"):
            raise ValueError(f"stage must be fit, predict or empty, not {stage!r}")
        session = _session(session_getter)
        if isinstance(session, StagedWorkspace):
            return session.run_solution(stage, timeout)
        if session.read_file(SCRIPT_NAME) is None:
            return f"Error: there is no {SCRIPT_NAME} in the workspace yet."
        result = session.run(_LAUNCHER.format(stage=stage), timeout=timeout, language="python")
        reply = format_sandbox_repl_output(result, timeout)
        outputs = sorted(name for name in session.list_files() if name.startswith("out/"))
        return f"{reply}\nout/ now holds: {', '.join(outputs) if outputs else 'nothing'}"

    registry = NativeToolRegistry()
    registry.register(
        NativeTool(
            name="run_solution",
            description=(
                f"Run the workspace's {SCRIPT_NAME} as `python {SCRIPT_NAME} [stage]` from an emptied out/ "
                "directory, the way the grader runs it, and list the files it wrote. Give a stage only for a "
                "task that names its stages; `predict` first commits out/fit.json to state/fit.json."
            ),
            parameters=[
                ToolParameter("stage", "string", "fit or predict for a staged task, else empty", required=False)
            ],
            handler=run_solution,
        )
    )
    return registry


class TreadQuantEnvironment(NativeToolUseEnvironment):
    """``manifest`` names one or more manifest JSONL files (:mod:`tread_quant.generate`). Without one the environment
    still builds, as the registry's checks build every environment from its defaults, but no episode starts: the
    first reset says the manifest is missing rather than falling back to any bundled items. ``grader_backend`` is
    ``auto`` (the unprivileged bubblewrap jail when it runs here, else a fresh session of the agent's sandbox backend
    when that backend isolates), ``sandbox`` (always use a fresh session of the agent's backend), ``bwrap``,
    ``halo:<backend>`` or ``local``. Unconfined grading is refused unless ``allow_unconfined_grader`` is set.
    The Modal workspace image includes NumPy and pandas unless an image is supplied in ``sandbox_options``.
    ``train_trajectory_dir`` optionally records structured trajectories of train items to absolute scratch storage."""

    DEFAULT_MAX_TURNS = _DEFAULT_MAX_TURNS
    DEFAULT_MAX_TOOL_CALLS_PER_TURN = _DEFAULT_MAX_TOOL_CALLS_PER_TURN
    # Per-tool shaping off: the episode's reward is the oracle verdict, exactly 0 or 1. Halo's default pays each
    # successful call, capped at one paid call per turn, which could out-earn a solved task here.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        manifest: str | list[str] | None = None,
        system_prompt: str | None = None,
        code_timeout: float = 60.0,
        grader_backend: str = "auto",
        grader_timeout: float = 60.0,
        allow_unconfined_grader: bool = False,
        sandbox: SandboxExecutor | None = None,
        sandbox_backend: str | None = None,
        sandbox_url: str | None = None,
        sandbox_options: dict | None = None,
        train_trajectory_dir: str | None = None,
        **kwargs,
    ):
        require_finite(type(self).__name__, gt=0, code_timeout=code_timeout, grader_timeout=grader_timeout)
        require_bool(type(self).__name__, allow_unconfined_grader=allow_unconfined_grader)
        self._manifest = None if manifest is None else self._load_manifest(manifest)
        launch_backend = env_str("HALO_SANDBOX_BACKEND")
        if sandbox_backend and launch_backend and sandbox_backend.lower() != launch_backend.lower():
            raise ValueError(
                f"sandbox_backend={sandbox_backend!r} conflicts with HALO_SANDBOX_BACKEND={launch_backend!r}; "
                "match them or unset the launch override (--halo-rollout-backend)."
            )
        backend = sandbox_backend or launch_backend
        options = dict(sandbox_options or {})
        if sandbox is None and (backend or "").lower() == "modal" and options.get("image") is None:
            # Halo's default Modal image has no NumPy/pandas; the workspace and fresh replay both need them.
            options["image"] = (
                require_modal().Image.debian_slim(python_version="3.12").pip_install("numpy==2.4.6", "pandas==2.3.3")
            )
        self.sandbox = sandbox or build_sandbox(backend=backend, url=sandbox_url, **options)
        self._owns_sandbox = sandbox is None
        warn_if_unisolated(self.sandbox, type(self).__name__)
        self.grader = self._build_grader(grader_backend, allow_unconfined_grader)
        self.grader_timeout = grader_timeout
        self._oracle_sha256 = oracle_digest()
        self._sessions: dict[int, SandboxSession] = {}
        self._trajectory_dir = Path(train_trajectory_dir) if train_trajectory_dir else None
        if self._trajectory_dir is not None and not self._trajectory_dir.is_absolute():
            raise ValueError("train_trajectory_dir must be an absolute scratch path")
        self._trajectory_file: Path | None = None
        self._trajectory_lock = Lock()

        kwargs.setdefault("max_tool_calls_per_turn", self.DEFAULT_MAX_TOOL_CALLS_PER_TURN)
        kwargs.setdefault("max_observation_chars", _DEFAULT_MAX_OBSERVATION_CHARS)
        super().__init__(tool_registry=build_tools(code_timeout), **kwargs)
        assert self.max_tool_calls_per_turn is not None
        actual_limit = _format_task_limits(self.max_turns, self.max_tool_calls_per_turn)
        prompt = system_prompt or SYSTEM_PROMPT
        if prompt.startswith(SYSTEM_PROMPT):
            # The eval launcher appends methodology to the default prompt verbatim.
            self.system_prompt = (
                SYSTEM_PROMPT.removesuffix(_DEFAULT_TASK_LIMITS) + actual_limit + prompt[len(SYSTEM_PROMPT) :]
            )
        else:
            self.system_prompt = f"{prompt}\n\n{actual_limit}"

    def _truncate_observation(self, content: str, limit: int | None = None) -> str:
        """Keeps the head and the tail (a file's first rows, a traceback's last line) and says how many characters went.
        Where a shell is allowed the notice also names the next line not shown, to read in a small window."""
        limit = self.max_observation_chars if limit is None else limit
        if not limit or len(content) <= limit:
            return content
        bound = _ACTIVE_SESSION.get()
        sealed = isinstance(bound, StagedWorkspace) and bound.workspace is None
        wide = len(content) + _SLICE_LINES  # widest digits any count or line number can have: the reply stays <= limit
        hint = "" if sealed else _PAGING_HINT.format(first=wide, last=wide)
        keep = limit - len(_OMITTED.format(dropped=wide, total=wide, hint=hint))
        if keep <= 0:
            return super()._truncate_observation(content, limit)
        tail = keep // 3
        head = content[: keep - tail]
        first = head.count("\n") + 1
        if not sealed:
            hint = _PAGING_HINT.format(first=first, last=first + _SLICE_LINES)
        notice = _OMITTED.format(dropped=len(content) - keep, total=len(content), hint=hint)
        return head + notice + content[len(content) - tail :]

    def _coerce_tool_calls(self, tool_calls_data: list[dict[str, Any]]):
        """Halo reads arguments that are not an object as no arguments. An engine or hosted API sometimes sends the
        bare source instead of ``{"code": ...}``; for a tool with exactly one required string parameter that string
        is that parameter, so the turn is not lost. Every arm and every training rollout decodes through here."""
        calls = super()._coerce_tool_calls(tool_calls_data)
        for call, data in zip(calls, tool_calls_data, strict=True):
            raw = (data.get("function") or {}).get("arguments") if isinstance(data.get("function"), dict) else None
            tool = self.registry.get(call.name)
            if call.arguments or tool is None or not isinstance(raw, str) or raw.lstrip().startswith("{"):
                continue
            required = [parameter for parameter in tool.parameters if parameter.required]
            if len(required) == 1 and required[0].type == "string" and raw.strip():
                call.arguments = {required[0].name: raw}
        return calls

    def _load_manifest(self, manifest: str | list[str]) -> Manifest:
        if isinstance(manifest, str):
            paths = [manifest]
        elif isinstance(manifest, list | tuple) and manifest and all(isinstance(p, str) for p in manifest):
            paths = list(manifest)
        else:
            raise ValueError(f"{type(self).__name__}: manifest must be a path or a list of paths, got {manifest!r}")
        loaded = Manifest.load(*paths)
        if not len(loaded):
            raise ValueError(f"{type(self).__name__}: the manifest {paths} holds no items")
        return loaded

    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            raise ValueError(
                f"{type(self).__name__} has no items: set the manifest environment kwarg to the manifest JSONL that "
                "python -m tread_quant.generate wrote"
            )
        return self._manifest

    def _build_grader(self, backend: str, allow_unconfined: bool) -> Executor:
        if backend == "auto":
            try:
                jail = BwrapExecutor()
                probe = jail.run("from pathlib import Path\nPath('out/ok').write_text('1')\n", {}, collect=("ok",))
                if probe.ok and probe.outputs.get("ok") == "1":
                    return jail
                reason = probe.failure()
            except RuntimeError as exc:
                reason = str(exc)
            if not self.sandbox.isolated:
                raise RuntimeError(
                    f"{type(self).__name__}: no confined grader. The bubblewrap jail does not run here ({reason}) and "
                    f"the agent's sandbox backend does not isolate. Set grader_backend to a confining halo:<backend>, "
                    f"or allow_unconfined_grader with grader_backend: local for trusted local runs only."
                )
            logger.warning("tread_quant: bubblewrap jail unavailable (%s); grading in the agent's backend", reason)
            return HaloSandboxExecutor(self.sandbox)
        grader = HaloSandboxExecutor(self.sandbox) if backend == "sandbox" else build_executor(backend)
        if not grader.confined and not allow_unconfined:
            raise ValueError(
                f"{type(self).__name__}: grader_backend {backend!r} is unconfined and would run model-written code on "
                "the host. Use auto, bwrap or a confining halo:<backend>, or set allow_unconfined_grader for trusted "
                "local runs."
            )
        return grader

    # --- episode lifecycle ---

    def _item_id(self, context: dict[str, Any] | None) -> str:
        item_id = (context or {}).get(ITEM_ID_FIELD)
        if not isinstance(item_id, str):
            raise ValueError(
                f"{type(self).__name__} needs the row's {ITEM_ID_FIELD!r} in its context: add it to context_fields"
            )
        return item_id

    def _item(self, trajectory: Trajectory) -> Item:
        item_id = trajectory.info.get(ITEM_KEY) or self._item_id(trajectory.info.get(CONTEXT_KEY))
        return self.manifest.item(item_id)

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        item = self.manifest.item(self._item_id(context))
        shown = (
            prompt
            if isinstance(prompt, str)
            else next((m.get("content") for m in reversed(prompt) if m.get("role") == "user"), None)
        )
        if not isinstance(shown, str) or shown.strip() != item.prompt.strip():
            raise ValueError(f"the row's prompt for {item.item_id} is not the item's: rebuild the dataset rows")
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[ITEM_KEY] = item.item_id
        # The trainer and the eval slice every rollout metric by these stamps.
        trajectory.info[EPISODE_SLICES_KEY] = {"family": item.family, "variant": item.variant}
        return trajectory

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            try:
                bound = self._session_for(trajectory)
            except SandboxInfraError as exc:
                if not self._item(trajectory).output.staged:
                    raise
                # Halo prices infrastructure failures inside the native tool handler, not its binding context.
                bound = exc
            token = _ACTIVE_SESSION.set(bound)
            try:
                yield
            finally:
                _ACTIVE_SESSION.reset(token)

    def _session_for(self, trajectory: Trajectory) -> SandboxSession:
        episode_id = trajectory.info["episode_id"]
        session = self._sessions.get(episode_id)
        if session is None:
            item = self._item(trajectory)
            open_session = self.sandbox.open_session
            if item.output.staged:
                open_session = getattr(self.sandbox, "open_private_session", open_session)
            session = open_session()
            try:
                for path, text in item.files.items():
                    session.write_file(path, text)
                if item.output.staged:
                    isolated = self.sandbox.isolated and not getattr(self.sandbox, "extra_ro_binds", ())
                    session = StagedWorkspace(session, item, self.grader, isolated_tools=isolated)
            except Exception:
                session.close()
                raise
            self._sessions[episode_id] = session
        return session

    def _release_episode(self, episode_id: int) -> None:
        session = self._sessions.pop(episode_id, None)
        if session is not None:
            session.close()

    def close(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
        if self._owns_sandbox:
            self.sandbox.close()
        super().close()

    # --- grading ---

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        item = self._item(trajectory)
        verdict: dict[str, Any] = {
            "variant": item.variant,
            "family": item.family,
            "reward": 0,
            "oracle_sha256": self._oracle_sha256,
        }
        session = self._sessions.get(trajectory.info["episode_id"])
        if item.output.staged:
            verdict["stage"] = (
                session.receipt if isinstance(session, StagedWorkspace) else {"committed": False, "denied": []}
            )
        trajectory.info[VERDICT_KEY] = verdict
        if self.objective_term is None or not trajectory.info.get(COMPLETED_KEY):
            verdict["solution"] = "not graded: the episode did not finish with a final answer"
            return EpisodeGrade(0.0)
        try:
            script = session.read_file(SCRIPT_NAME) if session is not None else None
        except Exception as exc:  # the workspace could not be read: no verdict on the agent
            return self._invalid_grade(trajectory, f"reading {SCRIPT_NAME} failed: {type(exc).__name__}: {exc}")
        if script is not None and len(script.encode()) <= MAX_SCRIPT_BYTES:
            verdict["script"] = script
        if item.output.staged and "predict_error" in verdict["stage"] and not verdict["stage"]["denied"]:
            verdict.update(
                solution=verdict["stage"]["script_sha256"],
                probes={"contract": FAIL},
                failed={"contract": verdict["stage"]["predict_error"]},
            )
            return EpisodeGrade(0.0)
        if item.output.staged and (not verdict["stage"]["committed"] or verdict["stage"]["denied"]):
            probe = stage_refusal_probe(verdict["stage"])
            verdict.update(
                solution=script_digest(script) if script is not None else "missing",
                probes={probe: FAIL},
                failed={probe: "missing fit commit or denied stage operation"},
            )
            return EpisodeGrade(0.0)
        if script is None:
            verdict["solution"] = "missing"
            return EpisodeGrade(0.0)
        result: Grade = grade(
            self.grader,
            script,
            item,
            get_family(item.family),
            message=trajectory.info.get("final_response") or "",
            seed=grade_seed(item.item_id),
            timeout=self.grader_timeout,
            committed_fit=session.fit if isinstance(session, StagedWorkspace) else None,
        )
        verdict.update(
            solution=result.script_sha256,
            probes={name: probe.status for name, probe in result.probes.items()},
            failed={name: result.probes[name].detail[:500] for name in result.failed()},
            witness=result.witness_status(),
            runs=result.runs,
            reward=result.reward,
        )
        if result.infra_error is not None:
            return self._invalid_grade(trajectory, f"grader infrastructure: {result.infra_error}")
        return EpisodeGrade(float(result.reward))

    @property
    def rollout_capture_run(self) -> str | None:
        return str(self._trajectory_dir) if self._trajectory_dir is not None else None

    def record_rollout(self, trajectory: Trajectory) -> None:
        directory = self._trajectory_dir
        if directory is None or not trajectory.done or self._item(trajectory).split != TRAIN:
            return
        episode = serialize_trajectory(trajectory, include_reasoning=True)
        for saved, message in zip(episode["messages"], trajectory.messages, strict=True):
            if message.untrainable or message.reasoning_capped or message.refused_call_ids:
                saved["untrainable"] = True
        with self._trajectory_lock:
            if self._trajectory_file is None:
                directory.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(
                    mode="w", suffix=".jsonl", prefix="rollout-", dir=directory, delete=False
                ) as f:
                    f.write(json.dumps({"type": "meta", "split": TRAIN, "env_type": "tread_quant"}) + "\n")
                    self._trajectory_file = Path(f.name)
            with self._trajectory_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "episode", "id": trajectory.info[ITEM_KEY], **episode}) + "\n")

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        if not trajectory.info.get("_defer_rollout_capture"):
            self.record_rollout(trajectory)
        verdict = trajectory.info.get(VERDICT_KEY) or {}
        probes = verdict.get("probes") or {}
        metrics[SOLVE_RATE_KEY] = float(verdict.get("reward", 0) == 1)
        # Turn- and token-cap ends train at 0.0 like any miss, so a policy can trade them for early wrong submissions.
        metrics["outcome/wrong_final_answer"] = float(
            bool(trajectory.info.get(COMPLETED_KEY)) and verdict.get("reward", 0) != 1
        )
        metrics["outcome/solution_graded"] = float(bool(probes))
        metrics["outcome/look_ahead_witnessed"] = float(probes.get("future_perturbation") == FAIL)
        for name in PROBES:
            metrics[f"outcome/probe_{name}_fail"] = float(probes.get(name) == FAIL)
        return metrics


def build_tools(code_timeout: float = 60.0) -> NativeToolRegistry:
    """The episode's tools, each resolving the active episode's session per call."""
    return NativeToolRegistry.combine(
        build_session_file_tools(_bound_session),
        build_session_bash_tools(_bound_session, timeout=code_timeout),
        build_session_code_tools(_bound_session, language="python", timeout=code_timeout, tool_name="run_python"),
        build_run_solution_tool(_bound_session, timeout=code_timeout),
    )


def tool_schemas(code_timeout: float = 60.0) -> list[dict[str, Any]]:
    """The OpenAI tool declarations an episode advertises, for rendering traces the way rollouts render them."""
    return build_tools(code_timeout).to_openai_tools()
