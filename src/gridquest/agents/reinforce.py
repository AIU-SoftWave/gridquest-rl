"""Tabular Softmax REINFORCE with an optional state-value baseline.

The agent parameterizes a stochastic policy with a ``(N_STATES, N_ACTIONS)``
logit table ``theta`` and optionally learns a tabular state-value baseline
``V(s)``.  Complete Monte Carlo episodes are collected with the current policy;
discounted returns are computed backwards, and the resulting policy-gradient
(plus entropy-regularization) terms are accumulated before a single update per
episode.  All math is implemented directly with NumPy.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from gridquest.agents.base import (
    N_ACTIONS,
    N_STATES,
    BaseAgent,
    make_rng,
    validate_policy,
    validate_train_metrics,
)

if TYPE_CHECKING:
    from gridquest.env.gridworld import GridQuestEnv

# Keep logits bounded to avoid runaway softmax inputs after many updates.
_LOGIT_CLIP: float = 20.0
# Floor used only for logarithms of (possibly underflowed) probabilities.
_LOG_EPS: float = 1e-12
# Cap repeated-visit gradient amplification within a single episode. Without a
# cap, a state visited k times receives an effective policy step of k * lr and
# long looping episodes can lock the greedy policy into an oscillating loop.
_MAX_STATE_REPEAT_MULTIPLIER: float = 2.0


class ReinforceAgent(BaseAgent):
    """Tabular Softmax REINFORCE agent with an optional state-value baseline.

    Parameters
    ----------
    lr_policy:
        Learning rate for the policy logits.
    lr_baseline:
        Learning rate for the state-value baseline.
    gamma:
        Discount factor used by REINFORCE (kept local; the shared project
        default in :class:`~gridquest.agents.base.ExperimentConfig` is unchanged).
    entropy_coef:
        Strength of the entropy bonus that discourages premature collapse.
    use_baseline:
        If ``True``, use ``G_t - V(s_t)`` as the policy-gradient advantage;
        otherwise use the raw Monte Carlo return ``G_t``.
    n_episodes:
        Default number of training episodes.
    """

    name = "reinforce"

    def __init__(
        self,
        lr_policy: float = 0.05,
        lr_baseline: float = 0.10,
        gamma: float = 0.95,
        entropy_coef: float = 0.01,
        use_baseline: bool = True,
        n_episodes: int = 5000,
    ) -> None:
        if not np.isfinite(lr_policy) or lr_policy <= 0.0:
            raise ValueError(f"lr_policy must be a positive finite number, got {lr_policy!r}.")
        if not np.isfinite(lr_baseline) or lr_baseline < 0.0:
            raise ValueError(
                f"lr_baseline must be a non-negative finite number, got {lr_baseline!r}."
            )
        if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0.0, 1.0], got {gamma!r}.")
        if not np.isfinite(entropy_coef) or entropy_coef < 0.0:
            raise ValueError(
                f"entropy_coef must be a non-negative finite number, got {entropy_coef!r}."
            )
        if isinstance(n_episodes, bool) or not isinstance(n_episodes, (int, np.integer)):
            raise ValueError(f"n_episodes must be a positive integer, got {n_episodes!r}.")
        if int(n_episodes) <= 0:
            raise ValueError(f"n_episodes must be a positive integer, got {n_episodes!r}.")

        self.lr_policy = float(lr_policy)
        self.lr_baseline = float(lr_baseline)
        self.gamma = float(gamma)
        self.entropy_coef = float(entropy_coef)
        self.use_baseline = bool(use_baseline)
        self.n_episodes = int(n_episodes)

        # Uniform initial policy: softmax(zeros) == 1 / N_ACTIONS for every row.
        self.theta = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.baseline = np.zeros(N_STATES, dtype=np.float64)

    # ------------------------------------------------------------------
    # Numerical helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        """Return a numerically stable softmax along the last axis.

        Subtracting the per-row maximum before exponentiation prevents overflow
        (and therefore ``NaN``/``inf``), even for very large logits.
        """
        values = np.asarray(logits, dtype=np.float64)
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exp_values = np.exp(shifted)
        return exp_values / np.sum(exp_values, axis=-1, keepdims=True)

    @staticmethod
    def _entropy(probs: np.ndarray) -> float:
        """Return the entropy ``H(pi(.))`` of a probability vector."""
        probabilities = np.asarray(probs, dtype=np.float64)
        log_probs = np.log(np.clip(probabilities, _LOG_EPS, 1.0))
        return float(-np.sum(probabilities * log_probs))

    @staticmethod
    def _discounted_returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
        """Compute Monte Carlo discounted returns backwards from the episode end."""
        rewards_array = np.asarray(rewards, dtype=np.float64)
        returns = np.zeros_like(rewards_array)
        running_return = 0.0
        for t in range(rewards_array.size - 1, -1, -1):
            running_return = float(rewards_array[t]) + gamma * running_return
            returns[t] = running_return
        return returns

    def _advantages(
        self,
        returns: np.ndarray,
        states: Sequence[int],
        use_baseline: bool | None = None,
    ) -> np.ndarray:
        """Return ``G_t - V(s_t)`` (baseline on) or raw ``G_t`` (baseline off)."""
        returns_array = np.asarray(returns, dtype=np.float64)
        enabled = self.use_baseline if use_baseline is None else bool(use_baseline)
        if not enabled:
            return returns_array.copy()
        state_indices = np.asarray(states, dtype=np.intp)
        return returns_array - self.baseline[state_indices]

    # ------------------------------------------------------------------
    # BaseAgent contract
    # ------------------------------------------------------------------
    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        """Train on ``env`` with a full-episode REINFORCE update.

        Supported keyword overrides: ``n_episodes``, ``lr_policy``,
        ``lr_baseline``, ``gamma``, ``entropy_coef``, and ``use_baseline``.
        """
        n_episodes = int(kwargs.pop("n_episodes", self.n_episodes))
        lr_policy = float(kwargs.pop("lr_policy", self.lr_policy))
        lr_baseline = float(kwargs.pop("lr_baseline", self.lr_baseline))
        gamma = float(kwargs.pop("gamma", self.gamma))
        entropy_coef = float(kwargs.pop("entropy_coef", self.entropy_coef))
        use_baseline = bool(kwargs.pop("use_baseline", self.use_baseline))
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected keyword argument(s): {unexpected}.")
        if n_episodes <= 0:
            raise ValueError(f"n_episodes must be positive, got {n_episodes}.")
        if not np.isfinite(lr_policy) or lr_policy <= 0.0:
            raise ValueError(f"lr_policy must be a positive finite number, got {lr_policy!r}.")
        if not np.isfinite(lr_baseline) or lr_baseline < 0.0:
            raise ValueError(
                f"lr_baseline must be a non-negative finite number, got {lr_baseline!r}."
            )
        if not np.isfinite(gamma) or not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0.0, 1.0], got {gamma!r}.")
        if not np.isfinite(entropy_coef) or entropy_coef < 0.0:
            raise ValueError(
                f"entropy_coef must be a non-negative finite number, got {entropy_coef!r}."
            )

        rng = make_rng(seed)
        start_time = time.perf_counter()
        episode_returns: list[float] = []
        episode_entropies: list[float] = []

        for episode_idx in range(n_episodes):
            # Seed the environment's private RNG once, then let it advance.
            state, _ = env.reset(seed=seed if episode_idx == 0 else None)

            states: list[int] = []
            actions: list[int] = []
            rewards: list[float] = []
            step_entropies: list[float] = []

            done = False
            while not done:
                probs = self._softmax(self.theta[state])
                action = int(rng.choice(N_ACTIONS, p=probs))

                states.append(int(state))
                actions.append(action)
                step_entropies.append(self._entropy(probs))

                state, reward, terminated, truncated, _ = env.step(action)
                rewards.append(float(reward))
                done = bool(terminated or truncated)

            returns = self._discounted_returns(rewards, gamma)
            advantages = self._advantages(returns, states, use_baseline=use_baseline)

            grad_theta = np.zeros_like(self.theta)
            grad_baseline = np.zeros_like(self.baseline)
            state_counts = np.bincount(
                np.asarray(states, dtype=np.intp), minlength=N_STATES
            ).astype(np.float64)

            for t, (state_t, action_t) in enumerate(zip(states, actions, strict=True)):
                probs = self._softmax(self.theta[state_t])
                log_probs = np.log(np.clip(probs, _LOG_EPS, 1.0))
                entropy = float(-np.sum(probs * log_probs))

                one_hot = np.zeros(N_ACTIONS, dtype=np.float64)
                one_hot[action_t] = 1.0

                # Score-function gradient: e_a - pi(.|s). Maximizing entropy
                # adds -pi * (log pi + H) to the logit gradient.
                grad_theta[state_t] += advantages[t] * (one_hot - probs)
                grad_theta[state_t] += entropy_coef * (-probs * (log_probs + entropy))

                if use_baseline:
                    grad_baseline[state_t] += returns[t] - self.baseline[state_t]

            # Average updates for states revisited within an episode, with a
            # small cap so long looping episodes cannot dominate the update.
            repeat_scale = np.minimum(
                np.maximum(state_counts[:, None], 1.0),
                _MAX_STATE_REPEAT_MULTIPLIER,
            )
            self.theta += lr_policy * grad_theta / repeat_scale
            np.clip(self.theta, -_LOGIT_CLIP, _LOGIT_CLIP, out=self.theta)
            if use_baseline:
                # Average the per-visit baseline errors so frequently visited
                # states do not receive an oversized update (k * lr > 1 would
                # otherwise make the tabular baseline oscillate and diverge).
                grad_baseline /= np.maximum(state_counts, 1.0)
                self.baseline += lr_baseline * grad_baseline

            episode_returns.append(float(np.sum(rewards)))
            episode_entropies.append(
                float(np.mean(step_entropies)) if step_entropies else 0.0
            )

        elapsed = float(time.perf_counter() - start_time)
        metrics: dict[str, Any] = {
            "train_time_sec": elapsed,
            "convergence_curve": episode_returns,
            "episode_returns": list(episode_returns),
            "entropies": episode_entropies,
            "mean_entropy": (
                float(np.mean(episode_entropies)) if episode_entropies else 0.0
            ),
        }
        validate_train_metrics(metrics)
        return metrics

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select an action, deterministically when ``greedy`` is ``True``."""
        if isinstance(state, bool) or not isinstance(state, (int, np.integer)):
            raise ValueError(f"state must be an integer, got {state!r}.")
        if not (0 <= int(state) < N_STATES):
            raise ValueError(f"state must be in [0, {N_STATES - 1}], got {state!r}.")
        state_idx = int(state)

        if greedy:
            return int(np.argmax(self.theta[state_idx]))

        generator = rng if rng is not None else make_rng()
        probs = self._softmax(self.theta[state_idx])
        return int(generator.choice(N_ACTIONS, p=probs))

    def get_policy(self) -> np.ndarray:
        """Return the full ``(N_STATES, N_ACTIONS)`` softmax policy."""
        policy = self._softmax(self.theta)
        validate_policy(policy)
        return policy

    def save(self, path: Path) -> None:
        """Save logits, baseline, and hyperparameters to a ``.npz`` checkpoint."""
        target = self._prepare_save_path(path)
        np.savez(
            target,
            theta=self.theta,
            baseline=self.baseline,
            use_baseline=np.asarray(self.use_baseline),
            lr_policy=np.asarray(self.lr_policy),
            lr_baseline=np.asarray(self.lr_baseline),
            gamma=np.asarray(self.gamma),
            entropy_coef=np.asarray(self.entropy_coef),
            n_episodes=np.asarray(self.n_episodes),
        )

    def load(self, path: Path) -> None:
        """Load and validate a checkpoint produced by :meth:`save`."""
        target = self._prepare_save_path(path)
        with np.load(target, allow_pickle=False) as data:
            files = set(data.files)
            missing = {"theta", "baseline"} - files
            if missing:
                raise ValueError(
                    f"Checkpoint is missing required array(s): {', '.join(sorted(missing))}."
                )

            theta = np.asarray(data["theta"], dtype=np.float64)
            baseline = np.asarray(data["baseline"], dtype=np.float64)

            if theta.shape != (N_STATES, N_ACTIONS):
                raise ValueError(
                    f"Checkpoint theta must have shape {(N_STATES, N_ACTIONS)}, "
                    f"got {theta.shape}."
                )
            if baseline.shape != (N_STATES,):
                raise ValueError(
                    f"Checkpoint baseline must have shape {(N_STATES,)}, got {baseline.shape}."
                )
            if not np.all(np.isfinite(theta)):
                raise ValueError("Checkpoint theta contains NaN or infinite values.")
            if not np.all(np.isfinite(baseline)):
                raise ValueError("Checkpoint baseline contains NaN or infinite values.")

            self.theta = theta.copy()
            self.baseline = baseline.copy()

            if "use_baseline" in files:
                self.use_baseline = bool(np.asarray(data["use_baseline"]).item())
            if "lr_policy" in files:
                self.lr_policy = float(np.asarray(data["lr_policy"]).item())
            if "lr_baseline" in files:
                self.lr_baseline = float(np.asarray(data["lr_baseline"]).item())
            if "gamma" in files:
                self.gamma = float(np.asarray(data["gamma"]).item())
            if "entropy_coef" in files:
                self.entropy_coef = float(np.asarray(data["entropy_coef"]).item())
            if "n_episodes" in files:
                self.n_episodes = int(np.asarray(data["n_episodes"]).item())
