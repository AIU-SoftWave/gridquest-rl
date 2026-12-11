"""Unit tests for Tabular Softmax REINFORCE with a state-value baseline (Issue #7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridquest.agents import (
    N_ACTIONS,
    N_STATES,
    TRAIN_SEEDS,
    ReinforceAgent,
    make_rng,
    validate_policy,
    validate_train_metrics,
)
from gridquest.env import ENV_PRESETS, GridQuestEnv


class _HorizonEnv:
    """Small deterministic environment that terminates or truncates after a horizon."""

    def __init__(self, horizon: int = 4, truncated: bool = False) -> None:
        self.horizon = horizon
        self.truncated = truncated
        self.steps = 0
        self.step_calls = 0
        self._done = False

    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        self.steps = 0
        self._done = False
        return 0, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise AssertionError("step() called after the episode ended.")
        self.step_calls += 1
        self.steps += 1
        ended = self.steps >= self.horizon
        self._done = ended
        if self.truncated:
            return 0, 1.0, False, ended, {}
        return 0, 1.0, ended, False, {"success": ended}


def _baseline_env() -> GridQuestEnv:
    return GridQuestEnv(ENV_PRESETS["baseline"])


# ---------------------------------------------------------------------------
# Numerical stability and policy table
# ---------------------------------------------------------------------------
def test_softmax_is_numerically_stable_for_extreme_logits() -> None:
    logits = np.array(
        [
            [1000.0, 1000.0, 999.0, -1000.0],
            [-1000.0, -1000.0, -1000.0, -1000.0],
            [0.0, 50.0, -50.0, 0.0],
        ]
    )
    probs = ReinforceAgent._softmax(logits)

    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[0, :2], [0.42231880, 0.42231880])
    assert np.allclose(probs[0, 2], 0.15536240)
    assert probs[0, 3] == 0.0
    assert np.allclose(probs[1], 0.25)
    assert probs[2, 1] > 0.999

    # Softmax is translation invariant even with large shifts.
    base = np.array([[1.0, -2.0, 3.0, 0.5]])
    assert np.allclose(
        ReinforceAgent._softmax(base),
        ReinforceAgent._softmax(base + 1234.5),
    )

    # Also works for a single vector and extreme negative values.
    vector = ReinforceAgent._softmax(np.array([-1e6, -1e6, -1e6]))
    assert vector.shape == (3,)
    assert np.allclose(vector, 1.0 / 3.0)


def test_initial_policy_is_uniform_and_valid() -> None:
    agent = ReinforceAgent()
    policy = agent.get_policy()

    assert agent.theta.shape == (N_STATES, N_ACTIONS)
    assert agent.baseline.shape == (N_STATES,)
    assert np.array_equal(agent.theta, np.zeros((N_STATES, N_ACTIONS)))
    assert np.array_equal(agent.baseline, np.zeros(N_STATES))
    validate_policy(policy)
    assert np.allclose(policy, 1.0 / N_ACTIONS)


def test_get_policy_stays_valid_with_extreme_logits() -> None:
    agent = ReinforceAgent()
    agent.theta[0] = [1000.0, -1000.0, 500.0, -500.0]
    agent.theta[1] = [-1e6, -1e6, -1e6, -1e6]

    policy = agent.get_policy()
    validate_policy(policy)
    assert np.isfinite(policy).all()
    assert np.isclose(policy[0].sum(), 1.0)
    assert np.allclose(policy[1], 0.25)


# ---------------------------------------------------------------------------
# Action selection
# ---------------------------------------------------------------------------
def test_greedy_and_stochastic_action_selection() -> None:
    agent = ReinforceAgent()
    state = 37
    agent.theta[state] = [0.0, 10.0, 0.0, 0.0]

    assert agent.select_action(state, greedy=True) == 1
    assert agent.select_action(state, greedy=True) == 1

    rng_a = make_rng(2024)
    rng_b = make_rng(2024)
    seq_a = [agent.select_action(state, greedy=False, rng=rng_a) for _ in range(50)]
    seq_b = [agent.select_action(state, greedy=False, rng=rng_b) for _ in range(50)]
    assert seq_a == seq_b
    assert set(seq_a) == {1}

    # A uniform row can produce more than one action.
    agent.theta[state] = np.zeros(N_ACTIONS)
    rng = make_rng(7)
    sampled = {agent.select_action(state, greedy=False, rng=rng) for _ in range(100)}
    assert len(sampled) > 1
    assert sampled.issubset(set(range(N_ACTIONS)))

    with pytest.raises(ValueError):
        agent.select_action(-1)
    with pytest.raises(ValueError):
        agent.select_action(N_STATES)


# ---------------------------------------------------------------------------
# Returns, advantage, and baseline behavior
# ---------------------------------------------------------------------------
def test_discounted_returns_are_computed_backwards() -> None:
    rewards = [1.0, 2.0, 3.0]
    returns = ReinforceAgent._discounted_returns(rewards, gamma=0.5)
    assert np.allclose(returns, [1.0 + 0.5 * 2.0 + 0.25 * 3.0, 2.0 + 0.5 * 3.0, 3.0])


def test_baseline_enabled_and_disabled_behavior() -> None:
    returns = np.array([1.0, 2.0, 3.0])
    states = [0, 1, 2]

    enabled = ReinforceAgent(use_baseline=True, n_episodes=20)
    disabled = ReinforceAgent(use_baseline=False, n_episodes=20)

    assert np.allclose(disabled._advantages(returns, states), returns)

    enabled.baseline[:3] = [0.5, 1.0, 2.5]
    assert np.allclose(enabled._advantages(returns, states), [0.5, 1.0, 0.5])

    metrics_enabled = enabled.train(_baseline_env(), seed=42)
    metrics_disabled = disabled.train(_baseline_env(), seed=42)

    assert np.any(enabled.baseline != 0.0)
    assert np.array_equal(disabled.baseline, np.zeros(N_STATES))
    assert len(metrics_enabled["convergence_curve"]) == 20
    assert len(metrics_disabled["convergence_curve"]) == 20


# ---------------------------------------------------------------------------
# Training contract, termination, and reproducibility
# ---------------------------------------------------------------------------
def test_training_metrics_and_entropy_recording() -> None:
    agent = ReinforceAgent(n_episodes=8)
    metrics = agent.train(_baseline_env(), seed=42)

    validate_train_metrics(metrics)
    assert set(metrics) >= {
        "train_time_sec",
        "convergence_curve",
        "episode_returns",
        "entropies",
        "mean_entropy",
    }
    assert metrics["train_time_sec"] >= 0.0
    assert len(metrics["convergence_curve"]) == 8
    assert len(metrics["entropies"]) == 8
    assert np.isfinite(metrics["convergence_curve"]).all()
    assert np.isfinite(metrics["entropies"]).all()
    assert np.isclose(metrics["mean_entropy"], np.mean(metrics["entropies"]))
    assert np.all(np.asarray(metrics["entropies"]) >= 0.0)
    validate_policy(agent.get_policy())


@pytest.mark.parametrize("truncated", [False, True])
def test_training_stops_on_termination_and_truncation(truncated: bool) -> None:
    env = _HorizonEnv(horizon=4, truncated=truncated)
    agent = ReinforceAgent(n_episodes=3)

    metrics = agent.train(env, seed=11)

    assert len(metrics["convergence_curve"]) == 3
    assert len(metrics["entropies"]) == 3
    assert env.step_calls == 4 * 3  # exactly one horizon per episode, no extra steps
    validate_train_metrics(metrics)


def test_training_stays_finite_for_long_repeated_state_episodes() -> None:
    env = _HorizonEnv(horizon=100, truncated=True)
    agent = ReinforceAgent(n_episodes=5)

    metrics = agent.train(env, seed=3)

    assert np.all(np.isfinite(agent.theta))
    assert np.all(np.isfinite(agent.baseline))
    assert np.all(np.isfinite(metrics["convergence_curve"]))
    validate_policy(agent.get_policy())


def test_training_rejects_unknown_kwargs() -> None:
    with pytest.raises(TypeError, match="Unexpected keyword"):
        ReinforceAgent(n_episodes=1).train(_baseline_env(), seed=0, nonsense=True)


@pytest.mark.parametrize("seed", TRAIN_SEEDS)
def test_training_is_reproducible_for_required_seeds(seed: int) -> None:
    agent_a = ReinforceAgent(n_episodes=5)
    agent_b = ReinforceAgent(n_episodes=5)

    metrics_a = agent_a.train(_baseline_env(), seed=seed)
    metrics_b = agent_b.train(_baseline_env(), seed=seed)

    assert np.array_equal(agent_a.theta, agent_b.theta)
    assert np.array_equal(agent_a.baseline, agent_b.baseline)
    assert metrics_a["episode_returns"] == metrics_b["episode_returns"]
    assert metrics_a["entropies"] == metrics_b["entropies"]


def test_different_seeds_produce_different_updates() -> None:
    agent_42 = ReinforceAgent(n_episodes=20)
    agent_101 = ReinforceAgent(n_episodes=20)

    agent_42.train(_baseline_env(), seed=42)
    agent_101.train(_baseline_env(), seed=101)

    assert not np.array_equal(agent_42.theta, agent_101.theta)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    agent = ReinforceAgent(n_episodes=20)
    agent.train(_baseline_env(), seed=42)
    policy = agent.get_policy()
    theta = agent.theta.copy()
    baseline = agent.baseline.copy()

    checkpoint = tmp_path / "nested" / "checkpoints" / "reinforce.npz"
    agent.save(checkpoint)
    assert checkpoint.exists()

    loaded = ReinforceAgent(lr_policy=0.01, gamma=0.5, use_baseline=False)
    loaded.load(checkpoint)

    assert np.array_equal(loaded.theta, theta)
    assert np.array_equal(loaded.baseline, baseline)
    assert np.array_equal(loaded.get_policy(), policy)
    assert loaded.use_baseline is True
    assert loaded.lr_policy == agent.lr_policy
    assert loaded.lr_baseline == agent.lr_baseline
    assert loaded.gamma == agent.gamma
    assert loaded.entropy_coef == agent.entropy_coef
    assert loaded.n_episodes == agent.n_episodes


def test_save_rejects_non_npz_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.npz"):
        ReinforceAgent().save(tmp_path / "reinforce.pt")


def test_load_rejects_invalid_checkpoints(tmp_path: Path) -> None:
    agent = ReinforceAgent()

    with pytest.raises(ValueError, match=r"\.npz"):
        agent.load(tmp_path / "reinforce.pt")

    np.savez(
        tmp_path / "missing_baseline.npz",
        theta=np.zeros((N_STATES, N_ACTIONS)),
    )
    with pytest.raises(ValueError, match="baseline"):
        agent.load(tmp_path / "missing_baseline.npz")

    np.savez(
        tmp_path / "bad_theta_shape.npz",
        theta=np.zeros((3, N_ACTIONS)),
        baseline=np.zeros(N_STATES),
    )
    with pytest.raises(ValueError, match="theta.*shape"):
        agent.load(tmp_path / "bad_theta_shape.npz")

    np.savez(
        tmp_path / "bad_baseline_shape.npz",
        theta=np.zeros((N_STATES, N_ACTIONS)),
        baseline=np.zeros(3),
    )
    with pytest.raises(ValueError, match="baseline.*shape"):
        agent.load(tmp_path / "bad_baseline_shape.npz")

    bad_theta = np.zeros((N_STATES, N_ACTIONS))
    bad_theta[0, 0] = np.nan
    np.savez(
        tmp_path / "bad_theta_values.npz",
        theta=bad_theta,
        baseline=np.zeros(N_STATES),
    )
    with pytest.raises(ValueError, match="NaN"):
        agent.load(tmp_path / "bad_theta_values.npz")

    bad_baseline = np.zeros(N_STATES)
    bad_baseline[0] = np.inf
    np.savez(
        tmp_path / "bad_baseline_values.npz",
        theta=np.zeros((N_STATES, N_ACTIONS)),
        baseline=bad_baseline,
    )
    with pytest.raises(ValueError, match="NaN"):
        agent.load(tmp_path / "bad_baseline_values.npz")
