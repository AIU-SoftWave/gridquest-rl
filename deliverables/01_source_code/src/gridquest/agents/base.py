"""Shared BaseAgent contract, canonical seeding utilities, and experiment config schema.

All three RL agent families (Value Iteration, Q-Learning, and Tabular Softmax
REINFORCE with Baseline) implement ``BaseAgent`` so the evaluation and
frozen-policy robustness suites can run interchangeably across algorithms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from gridquest.env.gridworld import GridQuestEnv

# Canonical MDP shape defaults matching docs/architecture.md
N_STATES: int = 288
N_ACTIONS: int = 4

# Canonical training seeds (>= 5 required for bonus) and held-out eval protocol
TRAIN_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)
EVAL_EPISODES_PER_SEED: int = 100
DEFAULT_CONDITIONS: tuple[str, ...] = (
    "baseline",
    "variant_start_shift",
    "variant_slip_shift",
    "variant_reward_shift",
)


def make_eval_seed(train_seed: int, episode_idx: int) -> int:
    """Derive a deterministic, non-overlapping evaluation seed.

    Uses ``10_000 + train_seed * 100 + episode_idx`` and enforces
    ``train_seed >= 0`` and ``0 <= episode_idx < EVAL_EPISODES_PER_SEED`` so
    evaluation streams never collide across seeds or overlap ``TRAIN_SEEDS``.
    """
    if isinstance(train_seed, bool) or not isinstance(train_seed, int) or train_seed < 0:
        raise ValueError(f"train_seed must be a non-negative int, got {train_seed!r}.")
    if (
        isinstance(episode_idx, bool)
        or not isinstance(episode_idx, int)
        or not (0 <= episode_idx < EVAL_EPISODES_PER_SEED)
    ):
        raise ValueError(
            f"episode_idx must be an int in [0, {EVAL_EPISODES_PER_SEED - 1}], "
            f"got {episode_idx!r}."
        )
    return 10_000 + train_seed * 100 + episode_idx


def make_rng(seed: int | None = None) -> np.random.Generator:
    """Create a reproducible NumPy random generator."""
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable configuration schema for multi-seed training and robustness evaluation."""

    train_seeds: tuple[int, ...] = TRAIN_SEEDS
    eval_episodes_per_seed: int = EVAL_EPISODES_PER_SEED
    gamma: float = 0.99
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS
    output_dir: Path = Path("experiments")

    def __post_init__(self) -> None:
        if not self.train_seeds:
            raise ValueError("train_seeds must be non-empty.")
        if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in self.train_seeds):
            raise ValueError("All train_seeds must be non-negative integers.")
        if len(set(self.train_seeds)) != len(self.train_seeds):
            raise ValueError("train_seeds must not contain duplicates.")
        if not (1 <= self.eval_episodes_per_seed <= EVAL_EPISODES_PER_SEED):
            raise ValueError(
                f"eval_episodes_per_seed must be in [1, {EVAL_EPISODES_PER_SEED}], "
                f"got {self.eval_episodes_per_seed}."
            )
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0.0, 1.0], got {self.gamma}.")
        if not self.conditions:
            raise ValueError("conditions must be non-empty.")


def _is_real_number(value: Any) -> bool:
    """Return True for Python/NumPy real numeric scalars, excluding booleans."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.number))


def validate_policy(
    policy: np.ndarray,
    n_states: int = N_STATES,
    n_actions: int = N_ACTIONS,
    atol: float = 1e-6,
    states: Sequence[int] | None = None,
) -> None:
    """Validate that ``policy`` is a valid ``(n_states, n_actions)`` probability table.

    By default, validates all ``n_states`` rows (288), including the 72
    unreachable wall/terminal states (which agents should initialize to a valid
    distribution such as uniform ``0.25`` or a one-hot action so the full
    matrix remains row-stochastic). Pass ``states=env.non_terminal_states`` to
    restrict row-sum checks to a specific subset of state indices.
    """
    if not isinstance(policy, np.ndarray):
        raise TypeError(f"policy must be a numpy.ndarray, got {type(policy).__name__}.")
    expected_shape = (n_states, n_actions)
    if policy.shape != expected_shape:
        raise ValueError(f"policy must have shape {expected_shape}, got {policy.shape}.")
    if not np.all(np.isfinite(policy)):
        raise ValueError("policy must not contain NaN or infinite values.")
    if np.any(policy < 0.0):
        raise ValueError("policy probabilities must be non-negative.")

    rows = policy if states is None else policy[list(states)]
    row_sums = rows.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=0.0, atol=atol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"Each validated row of policy must sum to 1.0 within exact atol={atol} "
            f"(max error: {max_err:.3e})."
        )


def validate_train_metrics(metrics: dict[str, Any]) -> None:
    """Validate that a ``train()`` return dict satisfies the ``BaseAgent`` contract."""
    if not isinstance(metrics, dict):
        raise TypeError(f"metrics must be a dict, got {type(metrics).__name__}.")

    if "train_time_sec" not in metrics:
        raise ValueError("metrics must contain 'train_time_sec'.")
    train_time = metrics["train_time_sec"]
    if not _is_real_number(train_time) or not np.isfinite(train_time) or float(train_time) < 0.0:
        raise ValueError(
            f"'train_time_sec' must be a finite non-negative number, got {train_time!r}."
        )

    if "convergence_curve" not in metrics:
        raise ValueError("metrics must contain 'convergence_curve'.")
    curve = metrics["convergence_curve"]
    if isinstance(curve, np.ndarray):
        if curve.ndim != 1:
            raise ValueError(
                f"'convergence_curve' array must be 1D, got shape {curve.shape}."
            )
        if curve.size == 0:
            raise ValueError("'convergence_curve' must be non-empty.")
        if np.issubdtype(curve.dtype, np.bool_) or not np.issubdtype(curve.dtype, np.number):
            raise ValueError(
                f"'convergence_curve' array must have numeric dtype, got {curve.dtype}."
            )
        if not np.all(np.isfinite(curve)):
            raise ValueError("'convergence_curve' must not contain NaN or infinite values.")
        return

    if isinstance(curve, (str, bytes)) or not isinstance(curve, Sequence):
        raise ValueError(
            "'convergence_curve' must be a non-empty sequence or 1D numpy.ndarray of finite numbers."
        )
    if len(curve) == 0:
        raise ValueError("'convergence_curve' must be non-empty.")
    for idx, val in enumerate(curve):
        if not _is_real_number(val) or not np.isfinite(val):
            raise ValueError(
                f"'convergence_curve[{idx}]' must be a finite number, got {val!r}."
            )


class BaseAgent(ABC):
    """Abstract interface implemented by all GridQuest-RL agents."""

    name: str

    @abstractmethod
    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        """Train on ``env`` using ``seed``.

        Must return a metrics dict containing at least:
        - ``'train_time_sec'``: float
        - ``'convergence_curve'``: list[float]
        """

    @abstractmethod
    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select an action in ``{0, 1, 2, 3}`` for ``state``.

        Frozen evaluation contract (all 3 RL families, including stochastic
        Policy Gradient agents):
        - ``greedy=True``: deterministically pick the highest-probability /
          highest-value action (``int(np.argmax(...))`` with deterministic
          tie-breaking) so frozen evaluation is bit-for-bit reproducible.
        - ``greedy=False``: sample stochastically (e.g., epsilon-greedy or
          ``a ~ pi(.|s)``) using the provided ``rng``.
        """

    @abstractmethod
    def get_policy(self) -> np.ndarray:
        """Return array of shape ``(N_STATES, N_ACTIONS)`` representing ``pi(a | s)``."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist frozen learned parameters to disk (``.npz``)."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load frozen learned parameters from disk (``.npz``)."""

    @staticmethod
    def _prepare_save_path(path: Path | str) -> Path:
        """Validate ``.npz`` suffix and ensure parent directories exist before saving."""
        resolved = Path(path)
        if resolved.suffix != ".npz":
            raise ValueError(f"Checkpoint path must end with '.npz', got {resolved!r}.")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved
