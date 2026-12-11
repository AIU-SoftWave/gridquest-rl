from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gridquest.agents.base import (
    N_ACTIONS,
    N_STATES,
    validate_policy,
    validate_train_metrics,
)
from gridquest.agents.q_learning import QLearningAgent
from gridquest.env.gridworld import ENV_PRESETS, GridQuestEnv


def _run_greedy_episode(env: GridQuestEnv, agent: QLearningAgent, seed: int = 0) -> tuple[float, bool]:
    state, _ = env.reset(seed=seed)
    total_reward = 0.0
    success = False
    while True:
        action = agent.select_action(state, greedy=True)
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        state = next_state
        if terminated or truncated:
            success = bool(info["success"])
            break
    return total_reward, success


def test_q_learning_single_update_matches_bellman_td() -> None:
    agent = QLearningAgent(alpha=0.5, gamma=0.95)
    agent.q_table[5, 2] = 4.0

    td_error = agent.update(state=0, action=1, reward=2.0, next_state=5, terminated=False)
    expected_target = 2.0 + 0.95 * 4.0
    assert np.isclose(td_error, expected_target)
    assert np.isclose(agent.q_table[0, 1], 0.5 * expected_target)

    td_error_term = agent.update(state=1, action=0, reward=10.0, next_state=5, terminated=True)
    assert np.isclose(td_error_term, 10.0)
    assert np.isclose(agent.q_table[1, 0], 5.0)


def test_q_learning_converges_on_baseline() -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    agent = QLearningAgent(alpha=0.2, gamma=0.95, epsilon_decay=0.995, n_episodes=2000)
    metrics = agent.train(env, seed=42)

    validate_train_metrics(metrics)
    policy = agent.get_policy()
    validate_policy(policy, n_states=N_STATES, n_actions=N_ACTIONS)

    assert len(metrics["episode_returns"]) == 2000
    assert len(metrics["td_errors"]) == 2000
    assert np.all(np.isfinite(metrics["td_errors"]))

    greedy_return, success = _run_greedy_episode(env, agent, seed=0)
    assert success is True
    assert greedy_return > 10.0


def test_q_learning_greedy_evaluation_is_deterministic() -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    agent = QLearningAgent(n_episodes=1500)
    agent.train(env, seed=42)

    actions_first = [agent.select_action(s, greedy=True) for s in range(N_STATES)]
    actions_second = [agent.select_action(s, greedy=True) for s in range(N_STATES)]
    assert actions_first == actions_second

    ret_a, succ_a = _run_greedy_episode(env, agent, seed=7)
    ret_b, succ_b = _run_greedy_episode(env, agent, seed=7)
    assert ret_a == ret_b
    assert succ_a == succ_b


def test_q_learning_save_load_npz_parity(tmp_path: Path) -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    agent = QLearningAgent(alpha=0.25, gamma=0.95, epsilon_decay=0.995, n_episodes=1000)
    agent.train(env, seed=101)

    ckpt_path = tmp_path / "q_learning_seed101.npz"
    agent.save(ckpt_path)
    assert ckpt_path.exists()

    loaded = QLearningAgent()
    loaded.load(ckpt_path)

    assert np.array_equal(agent.q_table, loaded.q_table)
    assert np.array_equal(agent.get_policy(), loaded.get_policy())
    assert loaded.alpha == agent.alpha
    assert loaded.gamma == agent.gamma
    assert loaded.epsilon == agent.epsilon

    ret_orig, succ_orig = _run_greedy_episode(env, agent, seed=0)
    ret_loaded, succ_loaded = _run_greedy_episode(env, loaded, seed=0)
    assert ret_orig == ret_loaded
    assert succ_orig == succ_loaded


def test_q_learning_invalid_save_suffix_raises(tmp_path: Path) -> None:
    agent = QLearningAgent()
    with pytest.raises(ValueError, match=r"\.npz"):
        agent.save(tmp_path / "model.npy")
