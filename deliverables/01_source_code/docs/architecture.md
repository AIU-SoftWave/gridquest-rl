# GridQuest-RL Technical Architecture & Interface Contract

This document locks the shared MDP formulation, `GridQuestEnv` API, `BaseAgent` contract, and 4-condition robustness protocol so all 5 team members can build in parallel and merge cleanly without interface mismatches.

---

## 1. Environment Specification: 6×6 Treasure-Hunt Gridworld (`GridQuestEnv`)

### Grid Map

```text
  Col:  0   1   2   3   4   5
Row 0: [S] [.] [.] [#] [C1][.]
Row 1: [.] [#] [.] [.] [.] [.]
Row 2: [.] [C2][H1][.] [#] [.]
Row 3: [.] [.] [.] [.] [H2][.]
Row 4: [#] [.] [#] [C3][.] [.]
Row 5: [.] [.] [.] [.] [H3][G]
```

| Tile | Symbol | Coordinates `(row, col)` | Count | Role in MDP |
| :--- | :---: | :--- | :---: | :--- |
| Baseline Start | `S` | `(0, 0)` | 1 | Default reset cell in `baseline` |
| Solid Walls | `#` | `(0, 3)`, `(1, 1)`, `(2, 4)`, `(4, 0)`, `(4, 2)` | 5 | Impassable obstacles (collision keeps agent in place) |
| Hazard Pits | `H1..H3` | `(2, 2)`, `(3, 4)`, `(5, 4)` | 3 | Terminal negative obstacles (`-10.0`, `success=False`) |
| Collectible Coins | `C1..C3` | `C1=(0, 4)` (bit 0), `C2=(2, 1)` (bit 1), `C3=(4, 3)` (bit 2) | 3 | One-time collectible rewards (`+3.0` baseline) |
| Goal Exit | `G` | `(5, 5)` | 1 | Terminal goal endpoint (`+10.0`, `success=True`) |
| Walkable Floor | `.` | Remaining 23 cells | 23 | Free movement cells |

* **Non-terminal walkable cells:** `36 - 5 walls - 3 hazards - 1 goal = 27` cells (100% mutually reachable without touching any hazard).

### State & Action Encoding

* **State representation:** `(row, col, coin_mask)` where `coin_mask ∈ {0..7}` is a 3-bit mask (`bit 0 = C1`, `bit 1 = C2`, `bit 2 = C3`).
* **Integer state ID (`0..287`):**
  ```python
  def encode_state(row: int, col: int, coin_mask: int) -> int:
      return ((row * 6 + col) << 3) | coin_mask

  def decode_state(state_id: int) -> tuple[int, int, int]:
      cell_idx = state_id >> 3
      row, col = divmod(cell_idx, 6)
      coin_mask = state_id & 0b111
      return row, col, coin_mask
  ```
* **Constants:** `N_ROWS = 6`, `N_COLS = 6`, `N_COINS = 3`, `N_STATES = 288`, `N_ACTIONS = 4`.
* **Actions:**
  * `0`: `UP` `(-1, 0)`
  * `1`: `RIGHT` `(0, +1)`
  * `2`: `DOWN` `(+1, 0)`
  * `3`: `LEFT` `(0, -1)`

### Transition Dynamics & Rewards

* **Stochastic Slip Model (`slip_prob`):**
  * Intended action occurs with probability `1.0 - slip_prob`.
  * Left-perpendicular action `(action - 1) % 4` occurs with probability `slip_prob / 2`.
  * Right-perpendicular action `(action + 1) % 4` occurs with probability `slip_prob / 2`.
* **Wall / Boundary Handling:** If the executed direction moves off-grid or into a `#` wall cell, the agent remains at `(row, col)` and still incurs `step_penalty`.
* **Coin Collection:** Entering a coin cell `C_i` when bit `i` of `coin_mask` is `0` flips bit `i` to `1` and adds `coin_reward` on top of `step_penalty`. Re-visiting an already collected coin yields only `step_penalty`.
* **Baseline Reward Schedule:**
  * `step_penalty = -0.2`
  * `coin_reward = +3.0`
  * `goal_reward = +10.0` (added to `step_penalty` or terminal reward — **locked convention:** total step reward on entering `G` is `step_penalty + goal_reward = +9.8`, and on entering `H` is `step_penalty + hazard_penalty = -10.2`, keeping every transition additive and consistent across `step()` and `get_transition_model()`).
  * `hazard_penalty = -10.0`
  * `max_steps = 60` (`truncated = True`, `info["success"] = False`).

### Required `GridQuestEnv` Interface (`src/gridquest/env/gridworld.py`)

```python
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class EnvConfig:
    name: str = "baseline"
    start_mode: str = "fixed"        # "fixed" -> (0, 0) | "random_valid" -> uniform over 27 non-terminal cells
    slip_prob: float = 0.0           # 0.0 baseline | 0.25 variant_slip_shift
    coin_reward: float = 3.0         # 3.0 baseline | 0.2 variant_reward_shift
    step_penalty: float = -0.2
    goal_reward: float = 10.0
    hazard_penalty: float = -10.0
    max_steps: int = 60

class GridQuestEnv:
    def __init__(self, config: EnvConfig | None = None) -> None: ...
    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]: ...
    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]: ...
    def get_transition_model(self) -> dict[int, dict[int, list[tuple[float, int, float, bool]]]]: ...
    @property
    def non_terminal_states(self) -> list[int]: ...
    @property
    def valid_start_cells(self) -> list[tuple[int, int]]: ...
```

`info` returned by `step()` MUST contain:
`{"row": int, "col": int, "coin_mask": int, "steps": int, "success": bool, "hit_hazard": bool, "collected_coin": bool}`.

---

## 2. Shared `BaseAgent` Contract (`src/gridquest/agents/base.py`)

All three RL agents (**Value Iteration**, **Q-Learning**, **Tabular Softmax REINFORCE with Baseline**) must implement this exact interface so evaluation and frozen-policy robustness scripts work interchangeably:

```python
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import numpy as np

class BaseAgent(ABC):
    name: str

    @abstractmethod
    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        """Train on `env` using `seed`. Must return metrics dict containing at least:
        - 'train_time_sec': float
        - 'convergence_curve': list[float]  (episode returns for TD/PG, or Bellman residuals / eval returns for DP)
        """

    @abstractmethod
    def select_action(self, state: int, greedy: bool = True, rng: np.random.Generator | None = None) -> int:
        """Select an action for `state`. When `greedy=True`, use the frozen evaluation policy."""

    @abstractmethod
    def get_policy(self) -> np.ndarray:
        """Return array of shape (N_STATES, N_ACTIONS) representing action probabilities pi(a|s)."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist frozen learned parameters to disk (.npz)."""

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load frozen learned parameters from disk (.npz)."""
```

---

## 3. Canonical Seeds & 4-Condition Evaluation Protocol

* **Training Seeds (≥ 5 required for Bonus):** `TRAIN_SEEDS = [42, 101, 202, 303, 404]`
* **Held-Out Evaluation Episodes:** `EVAL_EPISODES_PER_SEED = 100` (500 episodes per agent per condition; distinct evaluation RNG stream derived from `10_000 + seed * 100 + ep_idx`).
* **Frozen Policy Rule:** After `agent.train(baseline_env, seed)`, the policy is **frozen**. No retraining, fine-tuning, or re-planning is permitted on any test variant.
* **Named Preset Configs (`ENV_PRESETS`):**
  1. `"baseline"`: `EnvConfig(name="baseline", start_mode="fixed", slip_prob=0.0, coin_reward=3.0)`
  2. `"variant_start_shift"`: `EnvConfig(name="variant_start_shift", start_mode="random_valid", slip_prob=0.0, coin_reward=3.0)`
  3. `"variant_slip_shift"`: `EnvConfig(name="variant_slip_shift", start_mode="fixed", slip_prob=0.25, coin_reward=3.0)`
  4. `"variant_reward_shift"`: `EnvConfig(name="variant_reward_shift", start_mode="fixed", slip_prob=0.0, coin_reward=0.2)`

---

## 4. Visualization Contracts

* **`src/gridquest/viz/renderer.py` (`@Omaral-Mukhtar`):**
  * Pure Matplotlib 2D grid renderer (`MPLBACKEND=Agg` headless-safe).
  * Renders grid tiles, walls, hazards, remaining coins, goal, agent marker, and step/return HUD.
  * Exports animated trajectory `.gif` files via `matplotlib.animation` + `PillowWriter`.
* **`src/gridquest/viz/plots.py` (`@yomnaElmenawy`):**
  * Value-function heatmap $V(r, c \mid \text{coin\_mask})$ with greedy policy arrow overlays.
  * Bellman residual curve (DP) and multi-seed mean ± std episode return learning curves (TD, PG).
  * Robustness grouped bar / 95% CI comparison plots across the 4 conditions.
