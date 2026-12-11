from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from gridquest.agents.base import (
    N_ACTIONS,
    N_STATES,
    BaseAgent,
    make_rng,
    validate_train_metrics,
)
from gridquest.env.gridworld import GridQuestEnv


class QLearningAgent(BaseAgent):
    name: str = "q_learning"

    @staticmethod
    def _validate_hyperparams(
        alpha: float,
        gamma: float,
        epsilon_start: float,
        epsilon_end: float,
        epsilon_decay: float,
        n_episodes: int,
        q_init: float = 15.0,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0.0, 1.0], got {alpha}.")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0.0, 1.0], got {gamma}.")
        if not (0.0 <= epsilon_end <= epsilon_start <= 1.0):
            raise ValueError("Expected 0.0 <= epsilon_end <= epsilon_start <= 1.0.")
        if not (0.0 < epsilon_decay <= 1.0):
            raise ValueError(f"epsilon_decay must be in (0.0, 1.0], got {epsilon_decay}.")
        if n_episodes <= 0:
            raise ValueError(f"n_episodes must be positive, got {n_episodes}.")
        if not np.isfinite(q_init):
            raise ValueError(f"q_init must be finite, got {q_init}.")

    def __init__(
        self,
        n_states: int = N_STATES,
        n_actions: int = N_ACTIONS,
        alpha: float = 0.2,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.9985,
        n_episodes: int = 5000,
        q_init: float = 15.0,
    ) -> None:
        if n_states <= 0 or n_actions <= 0:
            raise ValueError("n_states and n_actions must be positive.")
        self._validate_hyperparams(
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            n_episodes=n_episodes,
            q_init=q_init,
        )

        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon = float(epsilon_start)
        self.n_episodes = int(n_episodes)
        self.q_init = float(q_init)
        self.q_table = np.full((n_states, n_actions), self.q_init, dtype=np.float64)
        self._rng = make_rng(0)

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        if not (0 <= state < self.n_states):
            raise ValueError(f"state must be in [0, {self.n_states - 1}], got {state}.")
        q = self.q_table[state]
        if greedy:
            return int(np.argmax(q))
        gen = rng if rng is not None else self._rng
        if float(gen.random()) < self.epsilon:
            return int(gen.integers(0, self.n_actions))
        max_q = float(q.max())
        candidates = np.flatnonzero(np.isclose(q, max_q))
        return int(gen.choice(candidates))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> float:
        best_next = 0.0 if terminated else float(np.max(self.q_table[next_state]))
        target = reward + self.gamma * best_next
        td_error = target - float(self.q_table[state, action])
        self.q_table[state, action] += self.alpha * td_error
        return td_error

    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        n_episodes = int(kwargs.get("n_episodes", self.n_episodes))
        alpha = float(kwargs.get("alpha", self.alpha))
        gamma = float(kwargs.get("gamma", self.gamma))
        epsilon_start = float(kwargs.get("epsilon_start", self.epsilon_start))
        epsilon_end = float(kwargs.get("epsilon_end", self.epsilon_end))
        epsilon_decay = float(kwargs.get("epsilon_decay", self.epsilon_decay))
        q_init = float(kwargs.get("q_init", self.q_init))

        self._validate_hyperparams(
            alpha=alpha,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            n_episodes=n_episodes,
            q_init=q_init,
        )

        self.n_episodes = n_episodes
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.q_init = q_init
        self.q_table = np.full((self.n_states, self.n_actions), self.q_init, dtype=np.float64)
        self._rng = make_rng(seed)

        episode_returns: list[float] = []
        td_errors: list[float] = []
        epsilons: list[float] = []
        episode_steps: list[int] = []
        success_flags: list[bool] = []

        start_time = time.perf_counter()

        for _ in range(n_episodes):
            ep_seed = int(self._rng.integers(0, 2**31 - 1))
            state, _ = env.reset(seed=ep_seed)
            total_reward = 0.0
            ep_td_errors: list[float] = []
            steps = 0
            success = False

            while True:
                action = self.select_action(state, greedy=False, rng=self._rng)
                next_state, reward, terminated, truncated, info = env.step(action)
                td_err = self.update(state, action, reward, next_state, terminated)
                total_reward += reward
                ep_td_errors.append(abs(td_err))
                steps += 1
                state = next_state
                if terminated or truncated:
                    success = bool(info.get("success", False))
                    break

            episode_returns.append(float(total_reward))
            td_errors.append(float(np.mean(ep_td_errors)) if ep_td_errors else 0.0)
            epsilons.append(float(self.epsilon))
            episode_steps.append(steps)
            success_flags.append(success)

            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        train_time_sec = time.perf_counter() - start_time

        metrics: dict[str, Any] = {
            "train_time_sec": float(train_time_sec),
            "convergence_curve": episode_returns,
            "episode_returns": episode_returns,
            "td_errors": td_errors,
            "epsilons": epsilons,
            "episode_steps": episode_steps,
            "success_flags": success_flags,
        }
        validate_train_metrics(metrics)
        return metrics

    def get_policy(self) -> np.ndarray:
        policy = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        best_actions = np.argmax(self.q_table, axis=1)
        policy[np.arange(self.n_states), best_actions] = 1.0
        return policy

    def save(self, path: Path) -> None:
        resolved = self._prepare_save_path(path)
        np.savez(
            resolved,
            q_table=self.q_table,
            n_states=np.array(self.n_states, dtype=np.int64),
            n_actions=np.array(self.n_actions, dtype=np.int64),
            alpha=np.array(self.alpha, dtype=np.float64),
            gamma=np.array(self.gamma, dtype=np.float64),
            epsilon=np.array(self.epsilon, dtype=np.float64),
            epsilon_start=np.array(self.epsilon_start, dtype=np.float64),
            epsilon_end=np.array(self.epsilon_end, dtype=np.float64),
            epsilon_decay=np.array(self.epsilon_decay, dtype=np.float64),
            n_episodes=np.array(self.n_episodes, dtype=np.int64),
            q_init=np.array(self.q_init, dtype=np.float64),
        )

    def load(self, path: Path) -> None:
        resolved = Path(path)
        with np.load(resolved) as data:
            self.q_table = np.array(data["q_table"], dtype=np.float64)
            self.n_states = int(data["n_states"])
            self.n_actions = int(data["n_actions"])
            self.alpha = float(data["alpha"])
            self.gamma = float(data["gamma"])
            self.epsilon = float(data["epsilon"])
            self.epsilon_start = float(data["epsilon_start"])
            self.epsilon_end = float(data["epsilon_end"])
            self.epsilon_decay = float(data["epsilon_decay"])
            self.n_episodes = int(data["n_episodes"])
            self.q_init = float(data["q_init"]) if "q_init" in data else 0.0
