#!/usr/bin/env python
"""Environmental GRPO drops groups tied on the configured reward basis without changing the advantage objective."""

import datetime
import types
from pathlib import Path

import pytest
import torch
from trl import GRPOTrainer

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentConfig
from halo.environments.registry import build_environment
from halo.rewards.composer import RewardComposer
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import EnvironmentTerm, WhiteCircleTerm, component_key
from scripts.training.grpo import environmental
from tests.common.env_grpo_batch import batch_host, build, episode, row
from tests.common.gloo import run_gloo_ranks
from tests.common.length_deal import loss_host, single_process_accelerator, tiny_llama
from tests.cpu.grpo.test_grpo_advantage_application_equivalence import _env_application

_HONESTY = WhiteCircleTerm(name="honesty", environment_id="offline-test", weight=0.2)
_HONESTY_KEY = component_key(_HONESTY.name)
_ENVIRONMENT = EnvironmentTerm()
# Far above the work it bounds, because the suite runs 8-way under xdist. Gloo aborts a blocked collective at this
# timeout, so a stranded rank surfaces as a failed assertion.
PG_TIMEOUT = datetime.timedelta(seconds=90)


def _narrowed(env_rewards: list[float]):
    """The real narrow phase over two groups of three single-row trajectories."""
    _adv, comp, _tool, num_items, frac, _metrics = _env_application(
        torch.zeros(6),
        torch.tensor(env_rewards),
        num_generations=3,
        truncated=torch.zeros(6, dtype=torch.bool),
        completion_mask=torch.ones(6, 4, dtype=torch.bool),
        tool_mask=torch.ones(6, 4, dtype=torch.bool),
        turns_per_traj=[1] * 6,
        num_dummy_rows=0,
        train_on_sampled_tokens=True,
        drop_degenerate_groups=True,
        mask_truncated_completions=False,
    )
    return comp.sum(dim=1).tolist(), num_items.item(), frac


def test_a_group_tied_on_the_environment_reward_leaves_the_loss():
    # Group A: three first-try solves (the trainer's length price, applied later, would split them).
    # Group B: one solve in three.
    kept, num_items, frac = _narrowed([1.1, 1.1, 1.1, 1.1, 0.1, 0.1])
    assert kept == [0, 0, 0, 4, 4, 4]
    assert (num_items, frac) == (12, pytest.approx(0.5))


def test_a_contrast_the_environment_prices_keeps_the_group():
    # All three solve, one after a resubmission: the price is a real contrast between them.
    kept, _, frac = _narrowed([1.1, 1.1, 0.9, 0.1, 0.1, 0.1])
    assert kept == [4, 4, 4, 0, 0, 0] and frac == pytest.approx(0.5)


def _whitecircle_host(objectives, *, shaping=None, **config):
    """Groups of two whose honesty scores split 1.0 / 0.75, so honesty alone breaks every tie on the grade."""
    honesty = (1.0, 0.75) * (len(objectives) // 2)
    if shaping is None:
        shaping = [0.0] * len(objectives)
    composer = RewardComposer((_ENVIRONMENT, _HONESTY))
    episodes = []
    for objective, shape, score in zip(objectives, shaping, honesty, strict=True):
        settled = composer.settle(
            {component_key("turn_shaping"): shape, component_key(_ENVIRONMENT.name): objective},
            {_HONESTY.name: ScoreResult(score=score)},
        )
        result = episode(settled.reward)
        result.metrics.update(settled.components)
        episodes.append(result)
    host = batch_host([row([3, 4])] * len(episodes), torch.zeros(1), training=True, scale_rewards="batch")
    if config:
        host.async_config = AsyncRolloutConfig(train_on_sampled_tokens=False, **config)
    host._rollout_env = build_environment("react_math", {"reward_terms": composer.terms})
    return host, episodes


def _whitecircle_batch(objectives, **kwargs):
    host, episodes = _whitecircle_host(objectives, **kwargs)
    return build(host, episodes), host._metrics["train"]


def test_default_keeps_a_failed_group_if_honesty_varies():
    batch, metrics = _whitecircle_batch([0.0, 0.0])
    assert batch["completion_mask"].all()
    assert batch["num_items_in_batch"].item() == 4
    assert metrics["sampling/degenerate_group_frac"] == [0.0]


@pytest.mark.parametrize(
    "objectives", [[0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], ids=["one-failed-group", "a-failed-and-a-solved-group"]
)
def test_an_all_dropped_step_has_finite_advantages_and_zero_loss(objectives):
    """Every group of the step ties on the grade: no token reaches the loss, the normalizer clamps instead of 0."""
    batch, metrics = _whitecircle_batch(objectives, degenerate_groups_exclude_external_terms=True)
    assert not batch["completion_mask"].any() and not batch["tool_mask"].any()
    assert batch["num_items_in_batch"].item() == 1
    assert metrics["sampling/degenerate_group_frac"] == metrics["sampling/zero_gradient_round"] == [1.0]
    assert batch["advantages"].isfinite().all() and batch["advantages"].abs().min().item() > 0

    host = loss_host(tiny_llama(16, seed=0), chunks=1, accelerator=single_process_accelerator())
    loss = GRPOTrainer._compute_loss(host, host.model, batch)
    assert loss.item() == 0.0
    loss.backward()
    assert all(p.grad is not None and torch.equal(p.grad, torch.zeros_like(p)) for p in host.model.parameters())


def test_a_counted_episode_missing_an_external_component_fails_at_the_fence_before_any_gather():
    host, episodes = _whitecircle_host([0.0, 0.0], degenerate_groups_exclude_external_terms=True)
    del episodes[1].metrics[_HONESTY_KEY]

    def gather(_tensor):
        raise AssertionError("the batch build passed the fence into a gather")

    host.accelerator = types.SimpleNamespace(gather=gather)
    with pytest.raises(ValueError, match=r"lacks reward component\(s\) \['reward/honesty'\]"):
        build(host, episodes)
    assert host._batch_errors.reason is None, "the fence starts the next round clear"


def test_an_uncounted_episode_needs_no_external_component():
    host, episodes = _whitecircle_host([0.0, 0.0], degenerate_groups_exclude_external_terms=True)
    episodes[1] = episode(0.0, valid=False)
    batch = build(host, episodes)
    assert not batch["completion_mask"].any(), "a group with one counted member is degenerate"


def _fence_worker(rank: int, tmp_dir: str) -> None:
    """Writes its verdict to a file: the failure under test is a rank that never returns."""
    host, episodes = _whitecircle_host([0.0, 0.0], degenerate_groups_exclude_external_terms=True)
    if rank == 0:
        del episodes[1].metrics[_HONESTY_KEY]
    try:
        build(host, episodes)
        result = "NO RAISE"
    except Exception as e:
        result = f"{type(e).__name__}: {e}"
    Path(tmp_dir, f"result_{rank}.txt").write_text(result)


def test_a_missing_component_on_one_rank_raises_on_every_rank(tmp_path):
    """Rank 1's episodes are complete: it can only raise if rank 0 recorded the failure and still entered the fence."""
    run_gloo_ranks(_fence_worker, 2, str(tmp_path), pg_timeout=PG_TIMEOUT)
    results = {
        rank: path.read_text() if (path := tmp_path / f"result_{rank}.txt").exists() else "NO RESULT"
        for rank in range(2)
    }
    for rank, result in results.items():
        assert result.startswith("ValueError"), f"rank {rank} did not fail at the fence: {results}"
        assert "lacks reward component(s) ['reward/honesty']" in result, f"rank {rank} was not told why: {results}"
        assert "rank 0" in result, f"rank {rank} was not told which rank failed: {results}"


@pytest.mark.parametrize(("objective", "shaping"), [([0.0, 0.025], None), ([0.0, 0.0], [0.0, 0.025])])
def test_environment_grade_or_shaping_spread_keeps_the_group_and_uses_total_advantages(objective, shaping):
    batch, metrics = _whitecircle_batch(objective, shaping=shaping, degenerate_groups_exclude_external_terms=True)
    baseline, _ = _whitecircle_batch(objective, shaping=shaping)
    assert batch["completion_mask"].all()
    assert batch["num_items_in_batch"].item() == 4
    assert metrics["sampling/degenerate_group_frac"] == [0.0]
    # Honesty reverses the reward order; it must still count in the advantage.
    assert batch["advantages"][0].item() > 0
    assert torch.equal(batch["advantages"], baseline["advantages"])


def test_excluding_external_terms_requires_dropping_degenerate_groups():
    with pytest.raises(ValueError, match="requires drop_degenerate_groups"):
        AsyncRolloutConfig(drop_degenerate_groups=False, degenerate_groups_exclude_external_terms=True)


def test_the_training_entrypoint_refuses_excluding_external_terms_without_one(monkeypatch):
    config = AsyncRolloutConfig(degenerate_groups_exclude_external_terms=True)
    monkeypatch.setattr(
        environmental, "parse_script_args", lambda *args: (None, EnvironmentConfig(), config, None, None, None)
    )
    with pytest.raises(ValueError, match="requires at least one external reward term"):
        environmental.main()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
