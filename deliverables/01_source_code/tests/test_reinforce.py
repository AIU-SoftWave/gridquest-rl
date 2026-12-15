"""Unit tests for Tabular Softmax REINFORCE with a state-value baseline (Issue #7)."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridquest.agents import (
    EVAL_EPISODES_PER_SEED,
    N_ACTIONS,
    N_STATES,
    TRAIN_SEEDS,
    ExperimentConfig,
    ReinforceAgent,
    make_eval_seed,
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


def test_default_gamma_matches_experiment_config() -> None:
    agent = ReinforceAgent()
    config = ExperimentConfig()

    assert agent.gamma == config.gamma == 0.99


@pytest.mark.parametrize("seed", TRAIN_SEEDS)
def test_default_baseline_meets_held_out_greedy_success_target(seed: int) -> None:
    agent = ReinforceAgent()
    env = _baseline_env()
    metrics = agent.train(env, seed=seed)
    theta_before_evaluation = agent.theta.copy()
    baseline_before_evaluation = agent.baseline.copy()

    successes = 0
    for episode_idx in range(EVAL_EPISODES_PER_SEED):
        state, _ = env.reset(seed=make_eval_seed(seed, episode_idx))
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        while not (terminated or truncated):
            action = agent.select_action(state, greedy=True)
            state, _, terminated, truncated, info = env.step(action)
        successes += int(bool(info["success"]))

    if successes < 95:
        theta_digest = hashlib.sha256(agent.theta.tobytes()).hexdigest()
        pytest.fail(
            f"seed={seed}: {successes}/{EVAL_EPISODES_PER_SEED} held-out successes; "
            f"tail_train_mean={np.mean(metrics['episode_returns'][-100:]):.6f}; "
            f"theta_sha256={theta_digest}; numpy={np.__version__}; "
            f"platform={platform.platform()}"
        )
    assert np.array_equal(agent.theta, theta_before_evaluation)
    assert np.array_equal(agent.baseline, baseline_before_evaluation)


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


def test_inverse_cdf_sampler_selects_cdf_intervals_and_boundaries() -> None:
    agent = ReinforceAgent()
    probs = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    draws = iter([0.0, 0.099, 0.1, 0.299, 0.30000000000000004, 0.599, 0.6, 0.999])

    def next_draw() -> float:
        return next(draws)

    actions = [agent._sample_action(probs, next_draw) for _ in range(8)]

    assert actions == [0, 0, 1, 1, 2, 2, 3, 3]


def test_inverse_cdf_sampler_never_selects_zero_probability_actions() -> None:
    agent = ReinforceAgent()
    probs = np.array([0.0, 0.5, 0.0, 0.5], dtype=np.float64)
    draws = iter([0.0, 0.49999999999999994, 0.5, 0.75, 0.9999999999999999])

    def next_draw() -> float:
        return next(draws)

    actions = [agent._sample_action(probs, next_draw) for _ in range(5)]

    assert actions == [1, 1, 3, 3, 3]
    assert 0 not in actions
    assert 2 not in actions


# ---------------------------------------------------------------------------
# Returns, advantage, and baseline behavior
# ---------------------------------------------------------------------------
def test_discounted_returns_are_computed_backwards() -> None:
    rewards = [1.0, 2.0, 3.0]
    returns = ReinforceAgent._discounted_returns(rewards, gamma=0.5)
    assert np.allclose(returns, [1.0 + 0.5 * 2.0 + 0.25 * 3.0, 2.0 + 0.5 * 3.0, 3.0])


def test_policy_gradient_applies_gamma_power_to_each_timestep() -> None:
    agent = ReinforceAgent(gamma=0.5)
    states = [0, 1, 2]
    actions = [0, 1, 2]
    returns = np.array([1.0, 2.0, 3.0])

    grad_theta = agent._episode_gradients(
        states,
        actions,
        returns,
        gamma=0.5,
        lr_baseline=0.1,
        entropy_coef=0.0,
        use_baseline=False,
    )

    # theta starts at zero, so every policy row is uniform 0.25.
    score_0 = np.full(N_ACTIONS, -0.25)
    score_0[0] += 1.0
    score_1 = np.full(N_ACTIONS, -0.25)
    score_1[1] += 1.0
    score_2 = np.full(N_ACTIONS, -0.25)
    score_2[2] += 1.0

    expected = np.zeros_like(agent.theta)
    expected[0] = (0.5**0) * returns[0] * score_0
    expected[1] = (0.5**1) * returns[1] * score_1
    expected[2] = (0.5**2) * returns[2] * score_2

    assert np.allclose(grad_theta, expected)
    # Baseline updates are disabled, so the table must remain untouched.
    assert np.array_equal(agent.baseline, np.zeros(N_STATES))


def test_repeated_state_visits_accumulate_without_rescaling() -> None:
    agent = ReinforceAgent()
    states = [0, 0]
    actions = [0, 1]
    returns = np.array([1.0, 2.0])

    grad_theta = agent._episode_gradients(
        states,
        actions,
        returns,
        gamma=1.0,
        lr_baseline=0.1,
        entropy_coef=0.0,
        use_baseline=False,
    )

    score_0 = np.full(N_ACTIONS, -0.25)
    score_0[0] += 1.0
    score_1 = np.full(N_ACTIONS, -0.25)
    score_1[1] += 1.0
    expected_row = 1.0 * returns[0] * score_0 + 1.0 * returns[1] * score_1

    assert np.allclose(grad_theta[0], expected_row)
    assert np.allclose(grad_theta[0], [0.25, 1.25, -0.75, -0.75])
    assert not np.any(grad_theta[1:])


def test_entropy_coef_schedule_is_linear_and_endpoint_inclusive() -> None:
    coefs = [ReinforceAgent._entropy_coef_at(i, 5, 0.03, 0.001) for i in range(5)]
    assert np.allclose(coefs, [0.03, 0.02275, 0.0155, 0.00825, 0.001])


def test_entropy_coef_schedule_is_constant_when_disabled() -> None:
    assert all(
        ReinforceAgent._entropy_coef_at(i, 10, 0.01, None) == 0.01 for i in range(10)
    )
    assert all(
        ReinforceAgent._entropy_coef_at(i, 10, 0.01, 0.01) == 0.01 for i in range(10)
    )
    # A one-episode run cannot interpolate, so it starts at the initial value.
    assert ReinforceAgent._entropy_coef_at(0, 1, 0.03, 0.001) == 0.03


def test_entropy_coef_end_must_be_non_negative() -> None:
    with pytest.raises(ValueError, match="entropy_coef_end"):
        ReinforceAgent(entropy_coef_end=-0.1)


def test_training_anneals_entropy_coefficient_per_episode() -> None:
    class _RecordingAgent(ReinforceAgent):
        def __init__(self) -> None:
            super().__init__(entropy_coef=0.03, entropy_coef_end=0.001, n_episodes=5)
            self.recorded_coefs: list[float] = []

        def _episode_gradients(self, *args: Any, **kwargs: Any) -> np.ndarray:
            self.recorded_coefs.append(float(kwargs["entropy_coef"]))
            return super()._episode_gradients(*args, **kwargs)

    agent = _RecordingAgent()
    agent.train(_baseline_env(), seed=42)

    expected = [ReinforceAgent._entropy_coef_at(i, 5, 0.03, 0.001) for i in range(5)]
    assert np.allclose(agent.recorded_coefs, expected)
    assert np.isclose(agent.recorded_coefs[0], 0.03)
    assert np.isclose(agent.recorded_coefs[-1], 0.001)


def test_episode_gradients_include_entropy_regularization() -> None:
    agent = ReinforceAgent()
    agent.theta[0] = [1.0, 0.0, -0.5, 0.25]
    probs = agent._softmax(agent.theta[0])
    entropy = agent._entropy(probs)

    grad_theta = agent._episode_gradients(
        [0],
        [0],
        np.array([0.0]),
        gamma=1.0,
        lr_baseline=0.1,
        entropy_coef=1.0,
        use_baseline=False,
    )

    expected = -probs * (np.log(probs) + entropy)
    assert np.allclose(grad_theta[0], expected)


def test_episode_gradients_use_baseline_advantage() -> None:
    agent = ReinforceAgent(lr_baseline=0.5)
    agent.baseline[0] = 0.5

    grad_theta = agent._episode_gradients(
        [0],
        [0],
        np.array([2.0]),
        gamma=1.0,
        lr_baseline=0.5,
        entropy_coef=0.0,
        use_baseline=True,
    )

    score_0 = np.full(N_ACTIONS, -0.25)
    score_0[0] += 1.0
    assert np.allclose(grad_theta[0], (2.0 - 0.5) * score_0)
    # The advantage above used the old value; the baseline now moves online.
    assert agent.baseline[0] == pytest.approx(0.5 + 0.5 * (2.0 - 0.5))
    assert agent.baseline[1:].sum() == pytest.approx(0.0)


def test_online_baseline_repeated_visits_apply_sequential_updates() -> None:
    agent = ReinforceAgent(lr_baseline=0.5)
    agent._episode_gradients(
        [0, 0],
        [0, 1],
        np.array([1.0, 2.0]),
        gamma=1.0,
        lr_baseline=0.5,
        entropy_coef=0.0,
        use_baseline=True,
    )

    # Visit 1: b = 0 + 0.5 * (1 - 0) = 0.5
    # Visit 2: b = 0.5 + 0.5 * (2 - 0.5) = 1.25 (not a batch mean of 0.75)
    assert agent.baseline[0] == pytest.approx(1.25)


def test_online_baseline_later_advantage_uses_updated_value() -> None:
    agent = ReinforceAgent(lr_baseline=0.5)
    grad_theta = agent._episode_gradients(
        [0, 0],
        [0, 1],
        np.array([1.0, 2.0]),
        gamma=1.0,
        lr_baseline=0.5,
        entropy_coef=0.0,
        use_baseline=True,
    )

    score_0 = np.full(N_ACTIONS, -0.25)
    score_0[0] += 1.0
    score_1 = np.full(N_ACTIONS, -0.25)
    score_1[1] += 1.0

    # t=1 must use b=0.5 from the first visit, not the initial b=0.
    expected = 1.0 * (1.0 - 0.0) * score_0 + 1.0 * (2.0 - 0.5) * score_1
    stale = 1.0 * (1.0 - 0.0) * score_0 + 1.0 * (2.0 - 0.0) * score_1

    assert np.allclose(grad_theta[0], expected)
    assert not np.allclose(grad_theta[0], stale)
    assert agent.baseline[0] == pytest.approx(1.25)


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


def test_retraining_resets_tables_and_matches_a_fresh_agent() -> None:
    class _RecordingAgent(ReinforceAgent):
        def __init__(self) -> None:
            super().__init__(n_episodes=5)
            self.training_start_tables: list[tuple[np.ndarray, np.ndarray]] = []

        def _collect_episode(
            self,
            env: GridQuestEnv,
            rng: np.random.Generator,
            seed: int,
            episode_idx: int,
        ) -> tuple[list[int], list[int], list[float], list[float]]:
            if episode_idx == 0:
                self.training_start_tables.append((self.theta.copy(), self.baseline.copy()))
            return super()._collect_episode(env, rng, seed, episode_idx)

    seed = 42
    agent = _RecordingAgent()
    first_metrics = agent.train(_baseline_env(), seed=seed)
    first_theta_array = agent.theta
    first_baseline_array = agent.baseline
    first_theta = agent.theta.copy()
    first_baseline = agent.baseline.copy()

    assert np.any(first_theta != 0.0)
    assert np.any(first_baseline != 0.0)

    second_metrics = agent.train(_baseline_env(), seed=seed)
    fresh_agent = ReinforceAgent(n_episodes=5)
    fresh_metrics = fresh_agent.train(_baseline_env(), seed=seed)

    zero_theta = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
    zero_baseline = np.zeros(N_STATES, dtype=np.float64)
    assert len(agent.training_start_tables) == 2
    for theta_at_start, baseline_at_start in agent.training_start_tables:
        assert np.array_equal(theta_at_start, zero_theta)
        assert np.array_equal(baseline_at_start, zero_baseline)

    assert agent.theta is not first_theta_array
    assert agent.baseline is not first_baseline_array
    assert np.array_equal(agent.theta, fresh_agent.theta)
    assert np.array_equal(agent.baseline, fresh_agent.baseline)
    for metric in ("convergence_curve", "episode_returns", "entropies", "mean_entropy"):
        assert second_metrics[metric] == fresh_metrics[metric]
    assert first_metrics["episode_returns"] == second_metrics["episode_returns"]


def test_invalid_training_parameters_preserve_learned_tables() -> None:
    agent = ReinforceAgent(n_episodes=5)
    agent.train(_baseline_env(), seed=42)
    theta_before = agent.theta.copy()
    baseline_before = agent.baseline.copy()

    with pytest.raises(ValueError, match="n_episodes must be positive"):
        agent.train(_baseline_env(), seed=101, n_episodes=0)

    assert np.array_equal(agent.theta, theta_before)
    assert np.array_equal(agent.baseline, baseline_before)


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
    agent = ReinforceAgent(n_episodes=1)
    with pytest.raises(TypeError, match="Unexpected keyword"):
        agent.train(_baseline_env(), seed=0, nonsense=True)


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
def _write_checkpoint(
    path: Path, **metadata: np.ndarray
) -> Path:
    payload: dict[str, Any] = {
        "theta": np.full((N_STATES, N_ACTIONS), 0.25, dtype=np.float64),
        "baseline": np.full(N_STATES, -0.5, dtype=np.float64),
        "use_baseline": np.asarray(True),
        "lr_policy": np.asarray(0.02),
        "lr_baseline": np.asarray(0.10),
        "gamma": np.asarray(0.99),
        "entropy_coef": np.asarray(0.03),
        "entropy_coef_end": np.asarray(0.001),
        "n_episodes": np.asarray(10000),
    }
    payload.update(metadata)
    np.savez(path, **payload)
    return path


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
    assert loaded.entropy_coef_end == agent.entropy_coef_end
    assert loaded.n_episodes == agent.n_episodes


def test_save_load_preserves_disabled_entropy_schedule(tmp_path: Path) -> None:
    agent = ReinforceAgent(entropy_coef_end=None, n_episodes=3)
    checkpoint = tmp_path / "constant_entropy.npz"
    agent.save(checkpoint)

    loaded = ReinforceAgent()
    loaded.load(checkpoint)
    assert loaded.entropy_coef_end is None


def test_load_without_optional_metadata_preserves_configuration(tmp_path: Path) -> None:
    checkpoint = tmp_path / "tables_only.npz"
    np.savez(
        checkpoint,
        theta=np.full((N_STATES, N_ACTIONS), 0.25),
        baseline=np.full(N_STATES, -0.5),
    )
    loaded = ReinforceAgent(
        lr_policy=0.04,
        lr_baseline=0.2,
        gamma=0.8,
        entropy_coef=0.05,
        entropy_coef_end=None,
        use_baseline=False,
        n_episodes=25,
    )

    loaded.load(checkpoint)

    assert np.all(loaded.theta == 0.25)
    assert np.all(loaded.baseline == -0.5)
    assert (
        loaded.lr_policy,
        loaded.lr_baseline,
        loaded.gamma,
        loaded.entropy_coef,
        loaded.entropy_coef_end,
        loaded.use_baseline,
        loaded.n_episodes,
    ) == (0.04, 0.2, 0.8, 0.05, None, False, 25)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("use_baseline", np.asarray(1)),
        ("lr_policy", np.asarray("0.02")),
        ("gamma", np.asarray([0.99])),
        ("n_episodes", np.asarray(3.0)),
        ("lr_policy", np.asarray(0.0)),
        ("lr_baseline", np.asarray(-0.1)),
        ("gamma", np.asarray(0.0)),
        ("gamma", np.asarray(1.01)),
        ("gamma", np.asarray(np.nan)),
        ("entropy_coef", np.asarray(-0.1)),
        ("entropy_coef", np.asarray(np.inf)),
        ("entropy_coef_end", np.asarray(-0.1)),
        ("entropy_coef_end", np.asarray(np.inf)),
        ("n_episodes", np.asarray(0)),
    ],
)
def test_load_rejects_invalid_optional_metadata_atomically(
    tmp_path: Path, field: str, value: np.ndarray
) -> None:
    checkpoint = _write_checkpoint(tmp_path / "invalid_metadata.npz", **{field: value})
    agent = ReinforceAgent(
        lr_policy=0.04,
        lr_baseline=0.2,
        gamma=0.8,
        entropy_coef=0.05,
        entropy_coef_end=None,
        use_baseline=False,
        n_episodes=25,
    )
    agent.theta[0] = [1.0, 2.0, 3.0, 4.0]
    agent.baseline[0] = 5.0
    theta_before = agent.theta.copy()
    baseline_before = agent.baseline.copy()
    config_before = (
        agent.lr_policy,
        agent.lr_baseline,
        agent.gamma,
        agent.entropy_coef,
        agent.entropy_coef_end,
        agent.use_baseline,
        agent.n_episodes,
    )

    with pytest.raises(ValueError, match=f"Checkpoint {field}"):
        agent.load(checkpoint)

    assert np.array_equal(agent.theta, theta_before)
    assert np.array_equal(agent.baseline, baseline_before)
    assert (
        agent.lr_policy,
        agent.lr_baseline,
        agent.gamma,
        agent.entropy_coef,
        agent.entropy_coef_end,
        agent.use_baseline,
        agent.n_episodes,
    ) == config_before


def test_failed_load_keeps_trained_agent_unchanged(tmp_path: Path) -> None:
    agent = ReinforceAgent(n_episodes=5)
    agent.train(_baseline_env(), seed=42)
    theta_before = agent.theta.copy()
    baseline_before = agent.baseline.copy()
    config_before = (
        agent.lr_policy,
        agent.lr_baseline,
        agent.gamma,
        agent.entropy_coef,
        agent.entropy_coef_end,
        agent.use_baseline,
        agent.n_episodes,
    )
    checkpoint = _write_checkpoint(
        tmp_path / "invalid_late_metadata.npz",
        lr_policy=np.asarray(0.04),
        gamma=np.asarray(0.8),
        n_episodes=np.asarray(0),
    )

    with pytest.raises(ValueError, match="Checkpoint n_episodes"):
        agent.load(checkpoint)

    assert np.array_equal(agent.theta, theta_before)
    assert np.array_equal(agent.baseline, baseline_before)
    assert (
        agent.lr_policy,
        agent.lr_baseline,
        agent.gamma,
        agent.entropy_coef,
        agent.entropy_coef_end,
        agent.use_baseline,
        agent.n_episodes,
    ) == config_before


def test_load_missing_checkpoint_does_not_create_parent_directory(tmp_path: Path) -> None:
    checkpoint = tmp_path / "missing" / "reinforce.npz"
    assert not checkpoint.parent.exists()

    with pytest.raises(FileNotFoundError):
        ReinforceAgent().load(checkpoint)

    assert not checkpoint.parent.exists()


def test_save_rejects_non_npz_path(tmp_path: Path) -> None:
    agent = ReinforceAgent()
    with pytest.raises(ValueError, match=r"\.npz"):
        agent.save(tmp_path / "reinforce.pt")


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


def test_train_overrides_are_persisted_in_checkpoint(tmp_path: Path) -> None:
    agent = ReinforceAgent(n_episodes=50)
    agent.train(_baseline_env(), seed=42, n_episodes=3, lr_policy=0.05, use_baseline=False)

    assert agent.n_episodes == 3
    assert agent.lr_policy == 0.05
    assert agent.use_baseline is False

    agent.save(tmp_path / "pg.npz")
    loaded = ReinforceAgent()
    loaded.load(tmp_path / "pg.npz")
    assert loaded.n_episodes == 3
    assert loaded.lr_policy == 0.05
    assert loaded.use_baseline is False
