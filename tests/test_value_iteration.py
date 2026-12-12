"""Unit tests for the Value Iteration agent (Issue #5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gridquest.agents import (
    N_ACTIONS,
    N_STATES,
    ExperimentConfig,
    validate_policy,
    validate_train_metrics,
)
from gridquest.agents.value_iteration import ValueIterationAgent
from gridquest.env import (
    ACTION_DOWN,
    ENV_PRESETS,
    GridQuestEnv,
    encode_state,
)


def _bellman_residual(agent: ValueIterationAgent, env: GridQuestEnv) -> float:
    """Max |V(s) - max_a sum p [r + gamma V(s') (1 - done)]| over non-terminal states."""
    P = env.get_transition_model()
    worst = 0.0
    for s, P_s in P.items():
        best = max(
            sum(p * (r + agent.gamma * agent.V[s2] * (1.0 - float(d))) for p, s2, r, d in outs)
            for outs in P_s.values()
        )
        worst = max(worst, abs(best - agent.V[s]))
    return worst


@pytest.fixture(scope="module")
def baseline_agent() -> ValueIterationAgent:
    agent = ValueIterationAgent()
    agent.train(GridQuestEnv(ENV_PRESETS["baseline"]), seed=42)
    return agent


# ---------------------------------------------------------------- contract
def test_train_returns_valid_metrics() -> None:
    metrics = ValueIterationAgent().train(GridQuestEnv(), seed=42)
    validate_train_metrics(metrics)
    assert metrics["converged"] is True
    assert metrics["n_iterations"] == len(metrics["convergence_curve"])
    assert metrics["convergence_curve"][-1] < 1e-8


def test_policy_is_valid_one_hot_on_non_terminal_states(
    baseline_agent: ValueIterationAgent,
) -> None:
    policy = baseline_agent.get_policy()
    validate_policy(policy)  # all 288 rows sum to 1
    for s in GridQuestEnv().non_terminal_states:
        assert np.count_nonzero(policy[s]) == 1
        assert baseline_agent.select_action(s) == int(np.argmax(policy[s]))


def test_get_policy_returns_a_copy(baseline_agent: ValueIterationAgent) -> None:
    policy = baseline_agent.get_policy()
    policy[:] = 0.0
    validate_policy(baseline_agent.get_policy())


def test_select_action_stochastic_uses_rng(baseline_agent: ValueIterationAgent) -> None:
    s = encode_state(0, 0, 0)
    rng = np.random.default_rng(0)
    # One-hot policy: sampling must return the greedy action every time.
    assert {baseline_agent.select_action(s, greedy=False, rng=rng) for _ in range(20)} == {
        baseline_agent.select_action(s)
    }


@pytest.mark.parametrize(
    "kwargs", [{"gamma": 0.0}, {"gamma": 1.5}, {"theta": 0.0}, {"max_iters": 0}]
)
def test_invalid_hyperparameters_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ValueIterationAgent(**kwargs)


# ------------------------------------------------------------- correctness
@pytest.mark.parametrize("preset", list(ENV_PRESETS))
def test_converged_values_satisfy_bellman_optimality(preset: str) -> None:
    env = GridQuestEnv(ENV_PRESETS[preset])
    agent = ValueIterationAgent()
    agent.train(env, seed=0)
    assert _bellman_residual(agent, env) < 1e-6


def test_terminal_and_wall_states_keep_zero_value(baseline_agent: ValueIterationAgent) -> None:
    non_terminal = set(GridQuestEnv().non_terminal_states)
    others = [s for s in range(N_STATES) if s not in non_terminal]
    assert len(others) == N_STATES - 216
    assert np.all(baseline_agent.V[others] == 0.0)


def test_hand_computed_value_next_to_goal(baseline_agent: ValueIterationAgent) -> None:
    # (4,5) with every coin collected: stepping DOWN reaches the goal at once.
    # V = step_penalty + goal_reward = -0.2 + 10 = 9.8 and nothing beats it.
    s = encode_state(4, 5, 0b111)
    assert baseline_agent.V[s] == pytest.approx(9.8)
    assert baseline_agent.select_action(s) == ACTION_DOWN


def test_baseline_greedy_rollout_collects_all_coins_and_reaches_goal(
    baseline_agent: ValueIterationAgent,
) -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    state, _ = env.reset(seed=0)
    done, info = False, {}
    while not done:
        state, _, terminated, truncated, info = env.step(baseline_agent.select_action(state))
        done = terminated or truncated
    assert info["success"] is True
    assert info["coin_mask"] == 0b111


def test_default_gamma_matches_experiment_config() -> None:
    # Team standard: every agent uses the shared ExperimentConfig discount factor.
    assert ValueIterationAgent().gamma == ExperimentConfig().gamma


@pytest.mark.parametrize(
    ("preset", "gamma", "expected"),
    [
        ("baseline", 0.99, 13.570462),  # docs/mdp_specification.md §5.2 (all 3 coins, L=18)
        ("baseline", 0.95, 9.610218),  # §5.1 (C2 + C3 only, L=10)
        ("variant_reward_shift", 0.99, 7.607130),  # §5.3 (project gamma)
        ("variant_reward_shift", 0.95, 5.024960),  # §5.3
    ],
)
def test_start_value_matches_spec_ground_truth(preset: str, gamma: float, expected: float) -> None:
    agent = ValueIterationAgent(gamma=gamma)
    agent.train(GridQuestEnv(ENV_PRESETS[preset]), seed=0)
    # Start cell (0, 0) with no coins collected yet (coin_mask = 0).
    assert agent.V[encode_state(0, 0, 0)] == pytest.approx(expected, abs=1e-6)


def test_slip_lowers_start_value(baseline_agent: ValueIterationAgent) -> None:
    slip = ValueIterationAgent()
    slip.train(GridQuestEnv(ENV_PRESETS["variant_slip_shift"]), seed=0)
    start = encode_state(0, 0, 0)
    assert slip.V[start] < baseline_agent.V[start]


def test_training_is_deterministic_across_seeds() -> None:
    a, b = ValueIterationAgent(), ValueIterationAgent()
    a.train(GridQuestEnv(), seed=1)
    b.train(GridQuestEnv(), seed=999)
    np.testing.assert_array_equal(a.V, b.V)
    np.testing.assert_array_equal(a.get_policy(), b.get_policy())


def test_max_iters_cap_reports_not_converged() -> None:
    metrics = ValueIterationAgent(max_iters=2).train(GridQuestEnv(), seed=0)
    assert metrics["converged"] is False
    assert metrics["n_iterations"] == 2


def test_residuals_eventually_shrink_geometrically() -> None:
    curve = ValueIterationAgent(gamma=0.9).train(
        GridQuestEnv(ENV_PRESETS["variant_slip_shift"]), seed=0
    )["convergence_curve"]
    # Bellman backup is a gamma-contraction: each sweep shrinks the residual by <= gamma.
    tail = np.asarray(curve[-20:])
    assert np.all(tail[1:] <= 0.9 * tail[:-1] + 1e-12)


# --------------------------------------------------------------- save/load
def test_save_load_roundtrip(baseline_agent: ValueIterationAgent, tmp_path: Path) -> None:
    path = tmp_path / "ckpt" / "vi.npz"
    baseline_agent.save(path)
    restored = ValueIterationAgent(gamma=0.5)
    restored.load(path)
    np.testing.assert_array_equal(restored.V, baseline_agent.V)
    np.testing.assert_array_equal(restored.Q, baseline_agent.Q)
    np.testing.assert_array_equal(restored.get_policy(), baseline_agent.get_policy())
    assert restored.gamma == baseline_agent.gamma
    assert restored.Q.shape == (N_STATES, N_ACTIONS)


def test_save_rejects_non_npz(baseline_agent: ValueIterationAgent, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        baseline_agent.save(tmp_path / "vi.pkl")
