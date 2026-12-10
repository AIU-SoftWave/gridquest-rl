# 02 — Shared `BaseAgent` Contract & Reproducible Seeding (Complete Code & RL Guide)

> **Who is this for?** Anyone — even if you have **never studied Machine Learning, Reinforcement Learning, or Python OOP before**. This guide walks through **every single code block** in [`src/gridquest/agents/base.py`](../../src/gridquest/agents/base.py) and explains both the RL idea and the exact Python lines so you can understand and present it with confidence.

---

## 1. Big Picture: What Is an "Agent" in Reinforcement Learning?

In [Guide 01 (`01-gridworld-mdp.md`)](./01-gridworld-mdp.md), we built the **game board** (`GridQuestEnv`).
An **Agent** is the **AI player** that learns how to win that game.

In GridQuest-RL, we compare **three completely different AI algorithms**:
1. **Value Iteration (Dynamic Programming)** — reads the complete probability table `get_transition_model()` and calculates the exact optimal score from every square.
2. **Q-Learning (Temporal-Difference)** — plays thousands of games by trial and error, updating a score table `Q[state, action]`.
3. **Tabular Softmax REINFORCE (Policy Gradient)** — directly nudges action probabilities up or down based on whether an entire episode scored better or worse than expected.

Even though their *internal learning math* is completely different, from the **outside** every AI player does the exact same 5 things: `train`, `select_action`, `get_policy`, `save`, and `load`.

Think of `BaseAgent` like a **universal electrical plug**: a toaster, a lamp, and a laptop charger have completely different insides, but because they all use the same plug, they all work in the same wall socket (our evaluation & robustness scripts in `#8` and `#9`).

---

## 2. Imports & Canonical Constants (`base.py` Lines 1–32)

```python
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
```

### Plain-English Explanation
- **`from __future__ import annotations` + `if TYPE_CHECKING:`**: This is a smart Python trick to prevent **circular imports**. Type checkers (like mypy/IDE) can still see that `env` has type `GridQuestEnv`, but Python does **not** actually import `gridquest.env.gridworld` at runtime. That means `agents/base.py` works completely independently even before `env/gridworld.py` is merged!
- **`N_STATES = 288`, `N_ACTIONS = 4`**: Our 6×6 grid × 8 coin combinations = `288` states, and `4` directions (`UP`, `RIGHT`, `DOWN`, `LEFT`).
- **`TRAIN_SEEDS = (42, 101, 202, 303, 404)`**: A **random seed** is a starting number that makes a computer's "random" choices 100% repeatable. We train every algorithm **5 separate times** (once per seed) so we can report average performance ± standard deviation instead of relying on one lucky run.
- **`EVAL_EPISODES_PER_SEED = 100`**: After training each of the 5 seeds, we test the frozen agent on `100` fresh episodes (`5 × 100 = 500` evaluation episodes per condition).
- **`DEFAULT_CONDITIONS`**: The 4 test worlds (`baseline` + 3 shifted worlds). Notice everything uses `tuple` instead of `list` so nobody can accidentally `.append()` or modify these shared constants!

---

## 3. Reproducible, Leakage-Free Seeding (`make_eval_seed` & `make_rng`)

```python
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
```

### Plain-English Explanation
- **Why separate training seeds from evaluation seeds?** Imagine giving a student the exact same practice questions on the final exam — they could memorize answers instead of truly learning. Separating seeds guarantees the `100` test episodes were **never seen during training**.
- **The formula `10_000 + train_seed * 100 + episode_idx`**:
  - For `train_seed = 42`, episodes `0..99` get seeds `14_200 .. 14_299`.
  - For `train_seed = 101`, episodes `0..99` get seeds `20_100 .. 20_199`.
  - Every eval seed is `>= 10_000`, so it can **never** equal any training seed (`42..404`).
- **Why check `0 <= episode_idx < 100`?** Without that guard, `(train_seed=42, episode_idx=100)` would give `14_300` — colliding with `(train_seed=43, episode_idx=0)`!
- **Why check `isinstance(..., bool)`?** In Python, `bool` is a subclass of `int` (`True == 1`, `False == 0`). Rejecting booleans catches accidental bugs like passing `make_eval_seed(True, 0)`.
- **Why `make_rng(seed)` instead of `np.random.seed(seed)`?** Global `np.random.seed()` is shared across the entire program, so one function calling random numbers can silently scramble another function's randomness. `np.random.default_rng(seed)` creates a **private, isolated** random stream.

---

## 4. Immutable Experiment Configuration (`ExperimentConfig`)

```python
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
```

### Plain-English Explanation
- **`@dataclass(frozen=True)`**: Automatically generates `__init__`, `__repr__`, and `__eq__`, and makes every field **read-only** (`frozen=True`). If any script tries to overwrite `cfg.gamma = 0.5` halfway through an experiment, Python immediately raises `FrozenInstanceError`.
- **`gamma = 0.99` (Discount Factor $\gamma$)**: In RL, a reward 1 step from now is worth $0.99 \times r$, 2 steps from now is worth $0.99^2 \times r$, etc. Setting `0.0 < gamma <= 1.0` ensures the math stays valid and the agent cares strongly about future rewards (coins + goal).
- **`__post_init__`**: Runs automatically right after creating `ExperimentConfig(...)` to fail fast if someone passes duplicate seeds, empty conditions, or an invalid `gamma` like `1.5`.

---

## 5. Runtime Contract Validators (`validate_policy` & `validate_train_metrics`)

```python
def validate_policy(
    policy: np.ndarray,
    n_states: int = N_STATES,
    n_actions: int = N_ACTIONS,
    atol: float = 1e-6,
) -> None:
    """Validate that ``policy`` is a valid ``(n_states, n_actions)`` probability table."""
    if not isinstance(policy, np.ndarray):
        raise TypeError(f"policy must be a numpy.ndarray, got {type(policy).__name__}.")
    expected_shape = (n_states, n_actions)
    if policy.shape != expected_shape:
        raise ValueError(f"policy must have shape {expected_shape}, got {policy.shape}.")
    if not np.all(np.isfinite(policy)):
        raise ValueError("policy must not contain NaN or infinite values.")
    if np.any(policy < 0.0):
        raise ValueError("policy probabilities must be non-negative.")
    row_sums = policy.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"Each row of policy must sum to 1.0 within atol={atol} (max error: {max_err:.3e})."
        )
```

### Plain-English Explanation of `validate_policy`
A **policy** $\pi(a \mid s)$ is a `288 × 4` table where row `s` gives the probability of picking each of the 4 actions in state `s`:
- Even for a deterministic agent (like Value Iteration or greedy Q-Learning), row `s` is simply a **one-hot vector** like `[0.0, 1.0, 0.0, 0.0]` (100% chance of pressing `RIGHT`).
- `validate_policy` checks 5 things so broken math (like softmax overflow producing `NaN`) is caught immediately:
  1. It is a NumPy array (`np.ndarray`).
  2. Its shape is `(288, 4)`.
  3. Every number is finite (`np.all(np.isfinite(policy))` — no `NaN` or `Inf`).
  4. No negative probabilities (`policy >= 0.0`).
- **5. Every validated row sums to `1.0` strictly within `atol=1e-6` (`rtol=0.0`)**: By default all `288` rows — including the `72` unreachable wall/terminal states (which agents should initialize to uniform `0.25` or a one-hot row) — are checked; callers can also pass `states=env.non_terminal_states` to restrict row-sum checks to active states.

```python
def validate_train_metrics(metrics: dict[str, Any]) -> None:
    """Validate that a ``train()`` return dict satisfies the ``BaseAgent`` contract."""
    if not isinstance(metrics, dict):
        raise TypeError(f"metrics must be a dict, got {type(metrics).__name__}.")

    if "train_time_sec" not in metrics:
        raise ValueError("metrics must contain 'train_time_sec'.")
    train_time = metrics["train_time_sec"]
    if (
        isinstance(train_time, bool)
        or not isinstance(train_time, (int, float))
        or not np.isfinite(train_time)
        or train_time < 0.0
    ):
        raise ValueError(
            f"'train_time_sec' must be a finite non-negative number, got {train_time!r}."
        )

    if "convergence_curve" not in metrics:
        raise ValueError("metrics must contain 'convergence_curve'.")
    curve = metrics["convergence_curve"]
    if isinstance(curve, (str, bytes)) or not isinstance(curve, Sequence):
        raise ValueError("'convergence_curve' must be a sequence of finite numbers.")
    for idx, val in enumerate(curve):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
            raise ValueError(
                f"'convergence_curve[{idx}]' must be a finite number, got {val!r}."
            )
```

### Plain-English Explanation of `validate_train_metrics`
Every agent's `train()` method must return a dictionary containing at least:
- `'train_time_sec'`: how many seconds training took (finite Python or NumPy numeric scalar `>= 0`, rejecting `bool`/`np.bool_`).
- `'convergence_curve'`: a **non-empty** Python sequence or 1D `np.ndarray` of finite numeric values showing learning progress over time (e.g., Bellman residuals for Value Iteration, or episode returns for Q-Learning and REINFORCE). Notice we reject empty curves, 2D arrays, and `str`/`bytes`.

---

## 6. The Abstract Base Class (`BaseAgent`)

```python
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
        """Select an action for ``state``. When ``greedy=True``, use the frozen evaluation policy."""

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
```

### Plain-English Explanation
- **`class BaseAgent(ABC):` + `@abstractmethod`**: Tells Python *"This is a blueprint, not a finished player."* Anyone who subclasses `BaseAgent` **must** implement all 5 methods (`train`, `select_action`, `get_policy`, `save`, `load`) or Python refuses to instantiate their class.
- **`select_action(state, greedy=True, rng=None)`**:
  - During **training**, an agent may explore randomly (`greedy=False`, sampling with the provided `rng`).
  - During **frozen evaluation**, we pass `greedy=True` so **all 3 RL families** (including stochastic REINFORCE) deterministically pick the `argmax` action for bit-for-bit reproducible evaluation.
- **`save(path)` & `load(path)` + `_prepare_save_path(path)`**:
  - `.npz` is NumPy's built-in compressed file format for saving arrays (like a Q-table or policy matrix) to disk.
  - A super common bug is calling `np.savez("experiments/checkpoints/q_seed42.npz", ...)` when `experiments/checkpoints/` doesn't exist yet — which crashes! Calling `self._prepare_save_path(path)` automatically checks that the filename ends in `.npz` and runs `mkdir(parents=True, exist_ok=True)` to create any missing folders first.

---

## 7. How to Explain This in 60 Seconds (Presentation Cheat Sheet)

> *"In Issue #2, we built the shared `BaseAgent` contract and reproducibility foundation in `src/gridquest/agents/base.py`. Even though Value Iteration, Q-Learning, and Softmax REINFORCE learn in completely different ways, they all subclass `BaseAgent` and implement the exact same 5 methods (`train`, `select_action`, `get_policy`, `save`, `load`), returning a unified `(288, 4)` policy probability matrix verified by `validate_policy()`. To prevent train–test leakage and guarantee 100% reproducibility, we separate our 5 canonical `TRAIN_SEEDS` from 500 collision-free held-out evaluation seeds via `10_000 + train_seed * 100 + episode_idx`, validate metrics with `validate_train_metrics()`, and lock shared settings in an immutable `ExperimentConfig`."*
