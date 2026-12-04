"""Halo native-tool environment for the general-capability retention panel."""

from threading import Lock
from typing import Any

from halo.config_validation import require_bool, require_finite, require_int
from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.sandbox.results import SandboxAgentFault, SandboxInfraError
from halo.rewards.terms import EnvironmentTerm
from tread_quant.general.graders import Grade, grade_instruction, grade_knowledge, grade_math, grade_repair
from tread_quant.general.items import DEFAULT_SEED, VERDICT_KEY, Item, load_panel, panel_digest
from tread_quant.general.tools import build_tools, grade_tools, parse_tool_call
from tread_quant.runner import Executor
from tread_quant.sandbox import HaloSandboxExecutor, build_executor

_ITEM_KEY = "tread_general_item_id"
_PROTOCOL_ERROR = "tread_general_protocol_error"
_SYSTEM_PROMPT = "Answer the user's task. Use a native lookup tool only when the task needs its data."


class TreadGeneralEnvironment(NativeToolUseEnvironment):
    """Grade the bundled split by item ID; repair tests run only through the configured executor."""

    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        panel_set: str = "dev",
        seed: int = DEFAULT_SEED,
        grader_backend: str = "bwrap",
        grader_timeout: float = 5.0,
        allow_unconfined_grader: bool = False,
        grader: Executor | None = None,
        **kwargs,
    ):
        require_bool(type(self).__name__, allow_unconfined_grader=allow_unconfined_grader)
        require_finite(type(self).__name__, gt=0, grader_timeout=grader_timeout)
        require_int(type(self).__name__, ge=0, seed=seed)
        if not (grader_backend in ("bwrap", "local") or grader_backend.startswith("halo:")):
            raise ValueError("grader_backend must be bwrap, local or halo:<backend>")
        if not allow_unconfined_grader and (grader_backend == "local" or (grader is not None and not grader.confined)):
            raise ValueError("unconfined grader: choose bwrap or a confined halo backend")
        self.panel_set, self.seed = panel_set, seed
        self.items = load_panel(panel_set)
        self.panel_sha256 = panel_digest()
        self.grader_backend, self.grader_timeout = grader_backend, grader_timeout
        self.allow_unconfined_grader = allow_unconfined_grader
        self.grader = grader
        self._grader_lock = Lock()
        super().__init__(tool_registry=build_tools(self._tool_item), system_prompt=_SYSTEM_PROMPT, **kwargs)
        if (
            self.reward_terms != (EnvironmentTerm(),)
            or self.requires_answer
            or any(
                (
                    self.tool_success_reward,
                    self.tool_error_penalty,
                    self.no_tool_use_penalty,
                    self.turn_overflow_penalty,
                    self.length_cutoff_penalty,
                )
            )
        ):
            raise ValueError("tread_general requires an unshaped binary environment reward and no answer column")

    def _executor(self) -> Executor:
        with self._grader_lock:
            if self.grader is None:
                grader = build_executor(self.grader_backend)
                if not grader.confined and not self.allow_unconfined_grader:
                    if isinstance(grader, HaloSandboxExecutor):
                        grader.sandbox.close()
                    raise ValueError(f"unconfined grader {self.grader_backend!r}")
                self.grader = grader
            return self.grader

    def verify_backend(self) -> None:
        # Fail before spending rollout requests if the configured sandbox cannot run even the trusted canary.
        super().verify_backend()
        canary = self._executor().run(
            "from pathlib import Path\nPath('out/canary').write_text('ok')",
            {},
            collect=("canary",),
            timeout=self.grader_timeout,
        )
        if not canary.ok or canary.outputs.get("canary") != "ok":
            raise SandboxInfraError(f"tread_general grader canary failed: {canary.failure()}")

    def close(self) -> None:
        if isinstance(self.grader, HaloSandboxExecutor):
            self.grader.sandbox.close()
        super().close()

    def _tool_item(self) -> Item:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("native lookup called outside an episode")
        return self.items[trajectory.info[_ITEM_KEY]]

    def _reset_single(self, prompt: str | list, context: dict[str, Any] | None = None) -> Trajectory:
        ident = (context or {}).get("item_id")
        if not isinstance(ident, str) or ident not in self.items:
            raise ValueError(f"tread_general needs a {self.panel_set!r} item_id in --context_fields item_id")
        item = self.items[ident]
        if prompt != item.prompt:
            raise ValueError(f"{ident} needs the exact panel prompt")
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[_ITEM_KEY] = ident
        trajectory.info[EPISODE_SLICES_KEY] = {
            "stratum": item.stratum,
            **({"component": item.component} if item.component else {}),
        }
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        calls = (context or {}).get("tool_calls") or []
        try:
            cap = self.max_tool_calls_per_turn
            if cap is not None and len(calls) > cap:
                raise ValueError("too many calls in one turn")
            if (context or {}).get("finish_reason") == "tool_calls" and not calls:
                raise ValueError("engine ended a tool turn without a parsed call")
            for call in calls:
                parse_tool_call(call)
        except (ValueError, KeyError, TypeError, RecursionError):
            trajectory.info[_PROTOCOL_ERROR] = True
            return StepOutcome(trajectory, 0.0, True, False, {})
        return super()._step_single(trajectory, action, context)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        item = self.items[trajectory.info[_ITEM_KEY]]
        answer = trajectory.info.get("final_response") if trajectory.info.get(COMPLETED_KEY) else None
        if trajectory.info.get(_PROTOCOL_ERROR):
            verdict = Grade(0, critical="protocol", details={"protocol_failure": 1})
        elif item.stratum == "tools":
            verdict = grade_tools(item, trajectory.messages, answer)
        elif answer is None or any(m.tool_calls or m.cut_tool_calls for m in trajectory.messages):
            details = grade_instruction("", item.grade["checks"]).details if item.stratum == "instruction" else {}
            verdict = Grade(0, critical="protocol", details=details)
        elif item.stratum == "python":
            try:
                verdict = grade_repair(answer, item.grade, self._executor(), self.grader_timeout)
            except SandboxAgentFault:
                verdict = Grade(0, critical="sandbox", details={"execution_failure": 1})
            except (RuntimeError, OSError) as exc:
                verdict = Grade(None, infra_error=f"{type(exc).__name__}: {exc}")
        elif item.stratum == "instruction":
            verdict = grade_instruction(answer, item.grade["checks"])
        else:
            grader = grade_math if item.component == "math" else grade_knowledge
            verdict = grader(answer, item.grade["answer"])
        trajectory.info[VERDICT_KEY] = {
            "item_id": item.item_id,
            "set": self.panel_set,
            "seed": self.seed,
            "panel_sha256": self.panel_sha256,
            "score": verdict.score,
            "infra_error": verdict.infra_error,
            "critical": verdict.critical,
            "details": verdict.details,
        }
        if verdict.score is None:
            return self._invalid_grade(trajectory, verdict.infra_error or "grader unavailable")
        return EpisodeGrade(float(verdict.score))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        verdict = trajectory.info.get(VERDICT_KEY)
        if verdict and verdict["score"] is not None:
            metrics[SOLVE_RATE_KEY] = float(verdict["score"])
        return metrics
