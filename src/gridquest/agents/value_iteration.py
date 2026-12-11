"""Value Iteration (Dynamic Programming) agent for GridQuest.

Uses the exact transition model ``env.get_transition_model()`` and repeatedly
applies the Bellman optimality backup until the value function stops changing:

    V(s) <- max_a  sum_{(p, s', r, done)}  p * [ r + gamma * V(s') * (1 - done) ]

The greedy policy is then read off the converged values.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from gridquest.agents.base import N_ACTIONS, N_STATES, BaseAgent, make_rng, validate_train_metrics

if TYPE_CHECKING:
    from gridquest.env.gridworld import GridQuestEnv


class ValueIterationAgent(BaseAgent):
    """Model-based planner: synchronous Value Iteration over all non-terminal states."""

    name = "value_iteration"

    def __init__(self, gamma: float = 0.99, theta: float = 1e-8, max_iters: int = 10_000) -> None:
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}.")
        if theta <= 0.0:
            raise ValueError(f"theta must be positive, got {theta}.")
        if max_iters <= 0:
            raise ValueError(f"max_iters must be positive, got {max_iters}.")

        self.gamma = gamma
        self.theta = theta
        self.max_iters = max_iters

        # V(s) for all 288 state IDs. Terminal / wall IDs stay 0 forever.
        self.V = np.zeros(N_STATES, dtype=np.float64)
        # Q(s, a), kept so plots and tests can inspect action values.
        self.Q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        # Start uniform so every row is a valid distribution (contract of get_policy).
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS)

    # ------------------------------------------------------------------ helpers
    def _q_values(
        self, P_s: dict[int, list[tuple[float, int, float, bool]]], V: np.ndarray
    ) -> np.ndarray:
        """Return the 4 action values of one state, using value table ``V``."""
        q = np.zeros(N_ACTIONS, dtype=np.float64)
        for a, outcomes in P_s.items():
            for prob, next_s, reward, done in outcomes:
                # If done, there is no future: the (1 - done) factor drops V(s').
                q[a] += prob * (reward + self.gamma * V[next_s] * (1.0 - float(done)))
        return q

    # -------------------------------------------------------------------- train
    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        """Plan with the exact model. ``seed`` is unused: VI is deterministic."""
        start = time.perf_counter()
        P = env.get_transition_model()

        V = np.zeros(N_STATES, dtype=np.float64)
        deltas: list[float] = []
        converged = False

        for _ in range(self.max_iters):
            # Synchronous update: every state reads the OLD V (like the 3-cell example).
            V_new = V.copy()
            for s, P_s in P.items():
                V_new[s] = np.max(self._q_values(P_s, V))

            delta = float(np.max(np.abs(V_new - V)))
            deltas.append(delta)
            V = V_new
            if delta < self.theta:
                converged = True
                break

        # Policy extraction: one-hot on the best action (argmax -> lowest index wins ties).
        self.V = V
        self.Q = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS)
        for s, P_s in P.items():
            self.Q[s] = self._q_values(P_s, V)
            self._policy[s] = 0.0
            self._policy[s, int(np.argmax(self.Q[s]))] = 1.0

        metrics: dict[str, Any] = {
            "train_time_sec": time.perf_counter() - start,
            "convergence_curve": deltas,  # max |V_new - V_old| per sweep
            "n_iterations": len(deltas),
            "converged": converged,
        }
        validate_train_metrics(metrics)
        return metrics

    # ------------------------------------------------------------ act / policy
    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        if greedy:
            return int(np.argmax(self._policy[state]))
        gen = rng if rng is not None else make_rng()
        return int(gen.choice(N_ACTIONS, p=self._policy[state]))

    def get_policy(self) -> np.ndarray:
        return self._policy.copy()

    # --------------------------------------------------------------- save/load
    def save(self, path: Path) -> None:
        target = self._prepare_save_path(path)
        np.savez(target, V=self.V, Q=self.Q, policy=self._policy, gamma=self.gamma)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            self.V = np.array(data["V"], dtype=np.float64)
            self.Q = np.array(data["Q"], dtype=np.float64)
            self._policy = np.array(data["policy"], dtype=np.float64)
            self.gamma = float(data["gamma"])
