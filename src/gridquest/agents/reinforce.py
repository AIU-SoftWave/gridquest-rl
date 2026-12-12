"""Tabular Softmax REINFORCE with an optional state-value baseline.

The agent parameterizes a stochastic policy with a ``(N_STATES, N_ACTIONS)``
logit table ``theta`` and optionally learns a tabular state-value baseline
``V(s)``.  Complete Monte Carlo episodes are collected with the current policy;
discounted returns are computed backwards, and the resulting policy-gradient
(plus entropy-regularization) terms are accumulated before a single update per
episode. The entropy coefficient anneals linearly from a high initial value to
a small final value over training, leaving the Issue #7 policy-gradient and
online-baseline equations unchanged. All math is implemented directly with
NumPy.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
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
        Initial (and, when ``entropy_coef_end`` is ``None``, constant) strength
        of the entropy bonus that discourages premature collapse.
    entropy_coef_end:
        If set, the entropy coefficient anneals linearly from ``entropy_coef``
        at episode 0 to ``entropy_coef_end`` at the final training episode.
        Annealing keeps exploration alive early and lets the policy commit late;
        ``None`` disables the schedule and uses a constant coefficient.
    use_baseline:
        If ``True``, use ``G_t - V(s_t)`` as the policy-gradient advantage;
        otherwise use the raw Monte Carlo return ``G_t``.
    n_episodes:
        Default number of training episodes. Sparse-reward REINFORCE needs a
        long on-policy exploration window: 10,000 episodes let the annealed
        coefficient decay fully only after goal-reaching trajectories have
        been discovered, instead of locking in a short policy cycle.
    """

    name = "reinforce"

    def __init__(
        self,
        lr_policy: float = 0.02,
        lr_baseline: float = 0.10,
        gamma: float = 0.99,
        entropy_coef: float = 0.03,
        entropy_coef_end: float | None = 0.001,
        use_baseline: bool = True,
        n_episodes: int = 10000,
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
        if entropy_coef_end is not None and (
            not np.isfinite(entropy_coef_end) or entropy_coef_end < 0.0
        ):
            raise ValueError(
                "entropy_coef_end must be None or a non-negative finite number, "
                f"got {entropy_coef_end!r}."
            )
        if isinstance(n_episodes, bool) or not isinstance(n_episodes, (int, np.integer)):
            raise ValueError(f"n_episodes must be a positive integer, got {n_episodes!r}.")
        if int(n_episodes) <= 0:
            raise ValueError(f"n_episodes must be a positive integer, got {n_episodes!r}.")

        self.lr_policy = float(lr_policy)
        self.lr_baseline = float(lr_baseline)
        self.gamma = float(gamma)
        self.entropy_coef = float(entropy_coef)
        self.entropy_coef_end = (
            None if entropy_coef_end is None else float(entropy_coef_end)
        )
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

        For finite logits, subtracting the per-row maximum preserves the
        probabilities and prevents exponentiation overflow. It does not
        sanitize NaN or infinite inputs.
        """
        values = np.asarray(logits, dtype=np.float64)
        shifted = values - np.max(values, axis=-1, keepdims=True)
        flat_shifted = shifted.reshape(-1, shifted.shape[-1])
        flat_probs = np.empty_like(flat_shifted)
        for row_idx, row in enumerate(flat_shifted):
            exp_values = [math.exp(float(value)) for value in row]
            denominator = math.fsum(exp_values)
            flat_probs[row_idx] = [value / denominator for value in exp_values]
        return flat_probs.reshape(values.shape)

    @staticmethod
    def _sample_action(probs: np.ndarray, random: Callable[[], float]) -> int:
        """Sample one action with an explicit inverse-CDF draw.

        Using the project's generator for exactly one uniform draw keeps the
        categorical probabilities explicit instead of relying on NumPy's
        weighted ``choice`` implementation.
        """
        weights = [float(probability) for probability in probs]
        draw = float(random()) * math.fsum(weights)
        cumulative: list[float] = []
        for action, weight in enumerate(weights):
            cumulative.append(weight)
            if draw < math.fsum(cumulative):
                return action
        # Rounding at the final cumulative boundary assigns the residual to the last action.
        return len(weights) - 1

    @staticmethod
    def _entropy(probs: np.ndarray) -> float:
        """Return the entropy ``H(pi(.))`` of a probability vector."""
        probabilities = np.asarray(probs, dtype=np.float64)
        return -math.fsum(
            float(probability) * math.log(float(np.clip(probability, _LOG_EPS, 1.0)))
            for probability in probabilities
        )

    @staticmethod
    def _entropy_coef_at(
        episode_idx: int,
        n_episodes: int,
        coef_start: float,
        coef_end: float | None,
    ) -> float:
        """Return the entropy coefficient for ``episode_idx``.

        When ``coef_end`` is set and differs from ``coef_start``, the coefficient
        decreases linearly and endpoint-inclusively from ``coef_start`` at
        episode 0 to ``coef_end`` at episode ``n_episodes - 1``. A single-episode
        run, a ``None`` end, or an unchanged coefficient keeps ``coef_start``.
        """
        if coef_end is None or coef_end == coef_start or n_episodes <= 1:
            return float(coef_start)
        fraction = episode_idx / (n_episodes - 1)
        return float(coef_start + (coef_end - coef_start) * fraction)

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

    def _episode_gradients(
        self,
        states: Sequence[int],
        actions: Sequence[int],
        returns: np.ndarray,
        *,
        gamma: float,
        lr_baseline: float,
        entropy_coef: float,
        use_baseline: bool,
    ) -> np.ndarray:
        """Accumulate the policy gradient and update the baseline online.

        Timesteps are processed in chronological order. For each timestep the
        advantage is formed from the baseline value *before* that timestep's
        update, the policy term follows Issue #7 exactly,

        ``sum_t gamma**t * A_t * (e_{a_t} - pi(.|s_t))``,

        and the baseline is then updated immediately with the Issue equation::

            baseline[s_t] += lr_baseline * (G_t - baseline[s_t])

        A later visit to the same state therefore sees the already-updated
        baseline. The entropy gradient is added unchanged, and repeated visits
        simply accumulate their own per-timestep policy contributions (no
        visit-count rescaling). Only the accumulated policy gradient is
        returned; ``self.baseline`` is updated in place.
        """
        grad_theta = np.zeros_like(self.theta)
        returns_array = np.asarray(returns, dtype=np.float64)

        for t, (state_t, action_t) in enumerate(zip(states, actions, strict=True)):
            probs = self._softmax(self.theta[state_t])
            log_probs = np.asarray(
                [math.log(float(np.clip(probability, _LOG_EPS, 1.0))) for probability in probs]
            )
            entropy = self._entropy(probs)

            one_hot = np.zeros(N_ACTIONS, dtype=np.float64)
            one_hot[action_t] = 1.0

            # Read the current baseline first so this timestep's advantage uses
            # the value that existed before the online update below.
            if use_baseline:
                advantage = float(returns_array[t]) - self.baseline[state_t]
            else:
                advantage = float(returns_array[t])

            # Score-function contribution with the Issue #7 gamma**t weight.
            grad_theta[state_t] += (gamma**t) * advantage * (one_hot - probs)
            # Maximizing entropy adds -pi * (log pi + H) to the logit gradient.
            grad_theta[state_t] += entropy_coef * (-probs * (log_probs + entropy))

            if use_baseline:
                # Issue #7 online baseline update, applied immediately.
                self.baseline[state_t] += lr_baseline * (
                    returns_array[t] - self.baseline[state_t]
                )

        return grad_theta

    def _resolve_training_parameters(
        self, kwargs: dict[str, Any]
    ) -> tuple[int, float, float, float, float, float | None, bool]:
        """Pop supported training overrides and validate the resolved values."""
        n_episodes = int(kwargs.pop("n_episodes", self.n_episodes))
        lr_policy = float(kwargs.pop("lr_policy", self.lr_policy))
        lr_baseline = float(kwargs.pop("lr_baseline", self.lr_baseline))
        gamma = float(kwargs.pop("gamma", self.gamma))
        entropy_coef = float(kwargs.pop("entropy_coef", self.entropy_coef))
        entropy_coef_end = kwargs.pop("entropy_coef_end", self.entropy_coef_end)
        if entropy_coef_end is not None:
            entropy_coef_end = float(entropy_coef_end)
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
        if entropy_coef_end is not None and (
            not np.isfinite(entropy_coef_end) or entropy_coef_end < 0.0
        ):
            raise ValueError(
                "entropy_coef_end must be None or a non-negative finite number, "
                f"got {entropy_coef_end!r}."
            )
        return (
            n_episodes,
            lr_policy,
            lr_baseline,
            gamma,
            entropy_coef,
            entropy_coef_end,
            use_baseline,
        )

    def _collect_episode(
        self,
        env: GridQuestEnv,
        rng: np.random.Generator,
        seed: int,
        episode_idx: int,
    ) -> tuple[list[int], list[int], list[float], list[float]]:
        """Collect states, actions, rewards, and entropies for one episode."""
        # Seed the environment's private RNG once, then let it advance.
        state, _ = env.reset(seed=seed if episode_idx == 0 else None)

        states: list[int] = []
        actions: list[int] = []
        rewards: list[float] = []
        step_entropies: list[float] = []

        done = False
        while not done:
            probs = self._softmax(self.theta[state])
            action = self._sample_action(probs, rng.random)

            states.append(int(state))
            actions.append(action)
            step_entropies.append(self._entropy(probs))

            state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            done = bool(terminated or truncated)

        return states, actions, rewards, step_entropies

    def _train_episode(
        self,
        env: GridQuestEnv,
        rng: np.random.Generator,
        seed: int,
        episode_idx: int,
        n_episodes: int,
        lr_policy: float,
        lr_baseline: float,
        gamma: float,
        entropy_coef: float,
        entropy_coef_end: float | None,
        use_baseline: bool,
    ) -> tuple[float, float]:
        """Collect one episode, apply its policy update, and return its metrics."""
        entropy_coef_t = self._entropy_coef_at(
            episode_idx, n_episodes, entropy_coef, entropy_coef_end
        )
        states, actions, rewards, step_entropies = self._collect_episode(
            env, rng, seed, episode_idx
        )
        returns = self._discounted_returns(rewards, gamma)
        grad_theta = self._episode_gradients(
            states,
            actions,
            returns,
            gamma=gamma,
            lr_baseline=lr_baseline,
            entropy_coef=entropy_coef_t,
            use_baseline=use_baseline,
        )

        self.theta += lr_policy * grad_theta
        np.clip(self.theta, -_LOGIT_CLIP, _LOGIT_CLIP, out=self.theta)

        episode_return = float(np.sum(rewards))
        episode_entropy = float(np.mean(step_entropies)) if step_entropies else 0.0
        return episode_return, episode_entropy

    # ------------------------------------------------------------------
    # BaseAgent contract
    # ------------------------------------------------------------------
    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        """Train on ``env`` with a full-episode REINFORCE update.

        Supported keyword overrides: ``n_episodes``, ``lr_policy``,
        ``lr_baseline``, ``gamma``, ``entropy_coef``, ``entropy_coef_end``, and
        ``use_baseline``.

        The entropy coefficient follows
        :meth:`_entropy_coef_at`: it anneals linearly from ``entropy_coef`` to
        ``entropy_coef_end`` across the requested episode budget, or stays fixed
        when ``entropy_coef_end`` is ``None``.
        """
        (
            n_episodes,
            lr_policy,
            lr_baseline,
            gamma,
            entropy_coef,
            entropy_coef_end,
            use_baseline,
        ) = self._resolve_training_parameters(kwargs)

        # Persist the resolved values so save() records what was actually trained.
        self.n_episodes = n_episodes
        self.lr_policy = lr_policy
        self.lr_baseline = lr_baseline
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.entropy_coef_end = entropy_coef_end
        self.use_baseline = use_baseline

        self.theta = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.baseline = np.zeros(N_STATES, dtype=np.float64)

        rng = make_rng(seed)
        start_time = time.perf_counter()
        episode_returns: list[float] = []
        episode_entropies: list[float] = []

        for episode_idx in range(n_episodes):
            episode_return, episode_entropy = self._train_episode(
                env,
                rng,
                seed,
                episode_idx,
                n_episodes,
                lr_policy,
                lr_baseline,
                gamma,
                entropy_coef,
                entropy_coef_end,
                use_baseline,
            )
            episode_returns.append(episode_return)
            episode_entropies.append(episode_entropy)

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
        return self._sample_action(probs, generator.random)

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
            entropy_coef_end=np.asarray(
                np.nan if self.entropy_coef_end is None else self.entropy_coef_end
            ),
            n_episodes=np.asarray(self.n_episodes),
        )

    def load(self, path: Path) -> None:
        """Load and validate a checkpoint produced by :meth:`save`."""
        target = Path(path)
        if target.suffix != ".npz":
            raise ValueError(f"Checkpoint path must end with '.npz', got {target!r}.")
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

            use_baseline = self.use_baseline
            lr_policy = self.lr_policy
            lr_baseline = self.lr_baseline
            gamma = self.gamma
            entropy_coef = self.entropy_coef
            entropy_coef_end = self.entropy_coef_end
            n_episodes = self.n_episodes

            def read_scalar(name: str, kinds: str) -> Any:
                value = np.asarray(data[name])
                if value.ndim != 0 or value.dtype.kind not in kinds:
                    raise ValueError(
                        f"Checkpoint {name} must be a scalar with a supported type, "
                        f"got shape {value.shape} and dtype {value.dtype}."
                    )
                return value.item()

            def read_numeric(name: str) -> float:
                value = float(read_scalar(name, "iuf"))
                if not np.isfinite(value):
                    raise ValueError(f"Checkpoint {name} must be finite.")
                return value

            if "use_baseline" in files:
                use_baseline = bool(read_scalar("use_baseline", "b"))
            if "lr_policy" in files:
                lr_policy = read_numeric("lr_policy")
                if lr_policy <= 0.0:
                    raise ValueError("Checkpoint lr_policy must be positive and finite.")
            if "lr_baseline" in files:
                lr_baseline = read_numeric("lr_baseline")
                if lr_baseline < 0.0:
                    raise ValueError(
                        "Checkpoint lr_baseline must be non-negative and finite."
                    )
            if "gamma" in files:
                gamma = read_numeric("gamma")
                if not (0.0 < gamma <= 1.0):
                    raise ValueError("Checkpoint gamma must be in (0.0, 1.0].")
            if "entropy_coef" in files:
                entropy_coef = read_numeric("entropy_coef")
                if entropy_coef < 0.0:
                    raise ValueError(
                        "Checkpoint entropy_coef must be non-negative and finite."
                    )
            if "entropy_coef_end" in files:
                saved_entropy_end = float(read_scalar("entropy_coef_end", "iuf"))
                if np.isnan(saved_entropy_end):
                    entropy_coef_end = None
                elif not np.isfinite(saved_entropy_end) or saved_entropy_end < 0.0:
                    raise ValueError(
                        "Checkpoint entropy_coef_end must be None or a "
                        "non-negative finite number."
                    )
                else:
                    entropy_coef_end = saved_entropy_end
            if "n_episodes" in files:
                n_episodes = int(read_scalar("n_episodes", "iu"))
                if n_episodes <= 0:
                    raise ValueError("Checkpoint n_episodes must be a positive integer.")

        loaded_theta = theta.copy()
        loaded_baseline = baseline.copy()
        self.theta = loaded_theta
        self.baseline = loaded_baseline
        self.use_baseline = use_baseline
        self.lr_policy = lr_policy
        self.lr_baseline = lr_baseline
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.entropy_coef_end = entropy_coef_end
        self.n_episodes = n_episodes
