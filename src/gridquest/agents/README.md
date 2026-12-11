# `gridquest.agents` — Shared Agent Contract & Seeding Utilities

This package defines the shared interface (`BaseAgent`), canonical seeding helpers, experiment configuration schema, and runtime validators used by all three RL agent families and the evaluation/robustness suite:

> **New to Reinforcement Learning?** Read the beginner-friendly walkthrough in [`docs/explanations/02-base-agent-and-seeding.md`](../../../docs/explanations/02-base-agent-and-seeding.md) for a zero-prerequisites explanation of RL agents, policy matrices, reproducible train/eval seeding, and every helper in `base.py`.

- **Dynamic Programming (Value Iteration)** — Issue `#5` (`@yomnaElmenawy`)
- **Temporal-Difference (Q-Learning)** — Issue `#6` (`@Abdullrahmanalkady-cmd`)
- **Policy Gradient (Tabular Softmax REINFORCE w/ Baseline)** — Issue `#7` (`@Mostafa-abozead`)
- **Unified Evaluation & Robustness Benchmark** — Issues `#8`, `#9` (`@Omaral-Mukhtar`)

---

## Files in This Folder

| File | Purpose |
| :--- | :--- |
| `__init__.py` | Public exports so callers can import directly from `gridquest.agents`. |
| `base.py` | `BaseAgent` ABC, `ExperimentConfig`, canonical seed constants/helpers, and contract validators. |
| `value_iteration.py` | `ValueIterationAgent`: Dynamic Programming planner on the exact transition model (Issue `#5`). See [`docs/explanations/05-value-iteration.md`](../../../docs/explanations/05-value-iteration.md). |

---

## Key Exports (`from gridquest.agents import ...`)

### 1. `BaseAgent` (Abstract Base Class)
Every agent must subclass `BaseAgent`, set a class attribute `name: str`, and implement **all 5 abstract methods**:

| Method | Signature | Contract |
| :--- | :--- | :--- |
| `train` | `train(self, env, seed, **kwargs) -> dict[str, Any]` | Trains on `env` using `seed`. Must return a dict with at least `'train_time_sec'` (`float >= 0`) and `'convergence_curve'` (`list[float]`). |
| `select_action` | `select_action(self, state, greedy=True, rng=None) -> int` | Returns action `0..3`. When `greedy=True` (frozen evaluation across all 3 families, including stochastic REINFORCE), deterministically picks `argmax`; when `greedy=False`, samples using `rng`. |
| `get_policy` | `get_policy(self) -> np.ndarray` | Returns a `(288, 4)` probability matrix $\pi(a \mid s)$ where all 288 rows (including the 72 unreachable wall/terminal states, e.g., uniform `0.25` or one-hot) are non-negative and sum to `1.0`. |
| `save` | `save(self, path: Path) -> None` | Saves frozen learned parameters to a `.npz` file. Call `self._prepare_save_path(path)` first to validate the `.npz` suffix and auto-create parent directories. |
| `load` | `load(self, path: Path) -> None` | Reloads frozen parameters from a `.npz` checkpoint bit-for-bit. |

### 2. Canonical Seeding & RNG Utilities
To guarantee 100% reproducibility and **zero leakage** between training and held-out evaluation:

- `TRAIN_SEEDS = (42, 101, 202, 303, 404)`
- `EVAL_EPISODES_PER_SEED = 100`
- `make_eval_seed(train_seed, episode_idx) -> int`: Computes `10_000 + train_seed * 100 + episode_idx` and validates `train_seed >= 0` and `0 <= episode_idx < 100` so all `5 × 100 = 500` evaluation seeds are pairwise unique and disjoint from `TRAIN_SEEDS`.
- `make_rng(seed=None) -> np.random.Generator`: Creates an isolated NumPy RNG stream (never use global `np.random.seed()`).

### 3. `ExperimentConfig` (Frozen Dataclass)
Immutable config schema shared across training and evaluation scripts:
- `train_seeds`: `tuple[int, ...] = TRAIN_SEEDS`
- `eval_episodes_per_seed`: `int = 100`
- `gamma`: `float = 0.99`
- `conditions`: `tuple[str, ...] = ("baseline", "variant_start_shift", "variant_slip_shift", "variant_reward_shift")`
- `output_dir`: `Path = Path("experiments")`

### 4. Contract Validators
Use these in your unit tests and evaluation scripts to catch silent bugs early:
- `validate_policy(policy, states=None)`: Checks `np.ndarray`, shape `(288, 4)`, no NaNs/Infs, non-negative, and every validated row sums to `1.0` within exact `atol=1e-6` (`rtol=0.0`). Validates all 288 rows by default (including the 72 unreachable states), or pass `states=env.non_terminal_states` to restrict row-sum checks.
- `validate_train_metrics(metrics)`: Checks `'train_time_sec'` is a finite non-negative Python/NumPy number and `'convergence_curve'` is a **non-empty** sequence or 1D `np.ndarray` of finite Python/NumPy numbers.

---

## Quick Example: Implementing a New Agent

```python
from pathlib import Path
from typing import Any
import numpy as np

from gridquest.agents import (
    N_ACTIONS,
    N_STATES,
    BaseAgent,
    make_rng,
    validate_policy,
    validate_train_metrics,
)


class MyAgent(BaseAgent):
    name = "my_agent"

    def __init__(self) -> None:
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS)

    def train(self, env: Any, seed: int, **kwargs: Any) -> dict[str, Any]:
        rng = make_rng(seed)
        # ... learning loop ...
        metrics = {"train_time_sec": 0.12, "convergence_curve": [-2.0, 5.0, 12.0]}
        validate_train_metrics(metrics)
        return metrics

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
        validate_policy(self._policy)
        return self._policy.copy()

    def save(self, path: Path) -> None:
        target = self._prepare_save_path(path)
        np.savez(target, policy=self._policy)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            self._policy = np.array(data["policy"], dtype=np.float64)
```

---

## Running Tests

```bash
ruff check .
pytest tests/test_base_agent.py -v
```
