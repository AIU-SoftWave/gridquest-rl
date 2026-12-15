# 01 — GridQuest World & Markov Decision Processes (Complete Code & RL Guide)

> **Who is this for?** Anyone — even if you have **never studied Machine Learning or Reinforcement Learning before**. This guide walks through **every single code block** in [`src/gridquest/env/gridworld.py`](../../src/gridquest/env/gridworld.py), explaining both the RL math and every Python line in plain English so you can understand and present it confidently.

---

## 1. Big Picture: What Is Reinforcement Learning (RL)?

Imagine learning to play a brand-new video game with no instructions:
1. You look at the screen (**State** — where you are and which coins are left).
2. You press a button (**Action** — `UP`, `RIGHT`, `DOWN`, or `LEFT`).
3. The game updates the screen (**Next State**) and changes your score (**Reward** — `+3` for a coin, `+10` for the goal, `-10` for a hazard, `-0.2` per step).
4. Over many tries, you learn a strategy (**Policy**) that maximizes your total score.

```mermaid
flowchart LR
    Agent["Agent (The AI Player)"] -- "Action (0=UP, 1=RIGHT, 2=DOWN, 3=LEFT)" --> Env["Environment (GridQuestEnv)"]
    Env -- "Next State + Reward + Done?" --> Agent
```

**Issue #1 builds the right-hand box: the game board and rules (`GridQuestEnv`).** No AI is learning inside `gridworld.py` yet — it defines the exact 6×6 Markov Decision Process $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ that Value Iteration, Q-Learning, and REINFORCE will play.

### The 6×6 Treasure-Hunt Map

```text
  Col:  0   1   2   3   4   5
Row 0: [S] [.] [.] [#] [C1][.]
Row 1: [.] [#] [.] [.] [.] [.]
Row 2: [.] [C2][H1][.] [#] [.]
Row 3: [.] [.] [.] [.] [H2][.]
Row 4: [#] [.] [#] [C3][.] [.]
Row 5: [.] [.] [.] [.] [H3][G]
```

---

## 2. Grid Dimensions, Actions, and Board Layout (`gridworld.py` Lines 1–43)

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Grid & MDP dimensions
N_ROWS: int = 6
N_COLS: int = 6
N_COINS: int = 3
N_COIN_MASKS: int = 1 << N_COINS  # 8 possible 3-bit coin masks (0..7)
N_STATES: int = N_ROWS * N_COLS * N_COIN_MASKS  # 288 total encoded states
N_ACTIONS: int = 4

# Action indices and movement deltas (dr, dc)
ACTION_UP: int = 0
ACTION_RIGHT: int = 1
ACTION_DOWN: int = 2
ACTION_LEFT: int = 3

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    ACTION_UP: (-1, 0),
    ACTION_RIGHT: (0, 1),
    ACTION_DOWN: (1, 0),
    ACTION_LEFT: (0, -1),
}

ACTION_NAMES: dict[int, str] = {
    ACTION_UP: "UP",
    ACTION_RIGHT: "RIGHT",
    ACTION_DOWN: "DOWN",
    ACTION_LEFT: "LEFT",
}

# Fixed 6x6 board layout
START_CELL: tuple[int, int] = (0, 0)
GOAL_CELL: tuple[int, int] = (5, 5)
WALLS: frozenset[tuple[int, int]] = frozenset({(0, 3), (1, 1), (2, 4), (4, 0), (4, 2)})
HAZARDS: frozenset[tuple[int, int]] = frozenset({(2, 2), (3, 4), (5, 4)})
COINS: dict[tuple[int, int], int] = {(0, 4): 0, (2, 1): 1, (4, 3): 2}
```

### Plain-English Explanation
- **`1 << N_COINS`**: Bit-shifting `1` left by `3` equals $2^3 = 8$. Why 8? Because each of the 3 coins can be either uncollected (`0`) or collected (`1`), giving `2 × 2 × 2 = 8` possible coin combinations (`000` through `111`).
- **`N_STATES = 6 * 6 * 8 = 288`**: Every square (`36`) paired with every possible coin checklist (`8`).
- **`ACTION_DELTAS`**: Maps each button (`0..3`) to `(change_in_row, change_in_col)`. Notice rows increase going **down** (Row 0 is the top, Row 5 is the bottom), so `UP` is `(-1, 0)` and `DOWN` is `(+1, 0)`.
- **Why clockwise numbering `0=UP, 1=RIGHT, 2=DOWN, 3=LEFT`?** Because rotating 90° left is simply `(action - 1) % 4` and rotating 90° right is `(action + 1) % 4`! That makes our icy-slip math super clean.
- **`WALLS` & `HAZARDS` as `frozenset`**: A `frozenset` is a read-only set with instant $O(1)$ lookup (`(nr, nc) in WALLS`), and nobody can accidentally add or remove a wall at runtime.
- **`COINS = {(0, 4): 0, (2, 1): 1, (4, 3): 2}`**: Maps each coin's `(row, col)` to its bit position (`0`, `1`, or `2`) in the 3-bit `coin_mask`.

---

## 3. State Encoding & The Markov Property (`encode_state` & `decode_state`)

```python
def encode_state(row: int, col: int, coin_mask: int) -> int:
    """Encode ``(row, col, coin_mask)`` into a compact integer in ``0..287``."""
    if not (0 <= row < N_ROWS):
        raise ValueError(f"row must be in [0, {N_ROWS - 1}], got {row}.")
    if not (0 <= col < N_COLS):
        raise ValueError(f"col must be in [0, {N_COLS - 1}], got {col}.")
    if not (0 <= coin_mask < N_COIN_MASKS):
        raise ValueError(f"coin_mask must be in [0, {N_COIN_MASKS - 1}], got {coin_mask}.")
    return ((row * N_COLS + col) << N_COINS) | coin_mask


def decode_state(state_id: int) -> tuple[int, int, int]:
    """Decode an integer ``state_id`` in ``0..287`` into ``(row, col, coin_mask)``."""
    if not (0 <= state_id < N_STATES):
        raise ValueError(f"state_id must be in [0, {N_STATES - 1}], got {state_id}.")
    cell_idx = state_id >> N_COINS
    row, col = divmod(cell_idx, N_COLS)
    coin_mask = state_id & (N_COIN_MASKS - 1)
    return row, col, coin_mask
```

### Plain-English Explanation
- **Why include `coin_mask`?** The **Markov Property** requires that the current state alone tells you everything needed to predict future rewards — without remembering past history. If the state were only `(row, col)`, standing on `(0, 4)` wouldn't tell you whether coin `C1` was already picked up! Adding `coin_mask` (`0..7`) restores the Markov Property.
- **How `encode_state` works (concrete example):**
  Suppose the player is at `row=2, col=1` and has collected only `C2` (`coin_mask = 0b010 = 2`):
  1. `row * 6 + col = 2 * 6 + 1 = 13` (cell index `0..35`).
  2. `13 << 3 = 13 * 8 = 104` (makes 3 empty bits at the right end).
  3. `104 | 2 = 106` (packs the 3 coin bits in).
- **How `decode_state(106)` reverses it:**
  1. `cell_idx = 106 >> 3 = 13` (drops the last 3 bits).
  2. `divmod(13, 6)` returns `(quotient=2, remainder=1)` → `row=2, col=1`.
  3. `106 & 0b111` (bitwise AND with `7`) extracts only the last 3 bits → `coin_mask = 2`.
- **Bijection guarantee:** Every `(row, col, coin_mask)` maps to a unique integer `0..287`, and `encode_state(*decode_state(s)) == s` for all `288` states.

---

## 4. Configuration & The 4 Evaluation Presets (`EnvConfig` & `ENV_PRESETS`)

```python
@dataclass(frozen=True)
class EnvConfig:
    """Immutable configuration for a ``GridQuestEnv`` condition."""

    name: str = "baseline"
    start_mode: str = "fixed"  # "fixed" -> (0, 0) | "random_valid" -> uniform over 27 cells
    slip_prob: float = 0.0  # 0.0 baseline | 0.25 variant_slip_shift
    coin_reward: float = 3.0  # 3.0 baseline | 0.2 variant_reward_shift
    step_penalty: float = -0.2
    goal_reward: float = 10.0
    hazard_penalty: float = -10.0
    max_steps: int = 60

    def __post_init__(self) -> None:
        if self.start_mode not in {"fixed", "random_valid"}:
            raise ValueError(
                f"Invalid start_mode={self.start_mode!r}; expected 'fixed' or 'random_valid'."
            )
        if not (0.0 <= self.slip_prob <= 1.0):
            raise ValueError(f"slip_prob must be in [0.0, 1.0], got {self.slip_prob}.")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}.")


ENV_PRESETS: dict[str, EnvConfig] = {
    "baseline": EnvConfig(
        name="baseline",
        start_mode="fixed",
        slip_prob=0.0,
        coin_reward=3.0,
    ),
    "variant_start_shift": EnvConfig(
        name="variant_start_shift",
        start_mode="random_valid",
        slip_prob=0.0,
        coin_reward=3.0,
    ),
    "variant_slip_shift": EnvConfig(
        name="variant_slip_shift",
        start_mode="fixed",
        slip_prob=0.25,
        coin_reward=3.0,
    ),
    "variant_reward_shift": EnvConfig(
        name="variant_reward_shift",
        start_mode="fixed",
        slip_prob=0.0,
        coin_reward=0.2,
    ),
}
```

### Plain-English Explanation
- **`@dataclass(frozen=True)`**: Makes `EnvConfig` read-only so no agent can accidentally alter `slip_prob` or `coin_reward` mid-run.
- **Why 4 presets?** We train all 3 AI algorithms **only on `baseline`**, freeze their learned brains, and test how well they survive 3 surprise shifts:
  1. **`variant_start_shift`**: Starts the player on a random safe square instead of `(0, 0)`. Tests whether the AI actually learned the whole map or only memorized one path from `(0, 0)`!
  2. **`variant_slip_shift`**: Makes the floor 25% slippery. Tests whether the AI falls into hazards `H2=(3,4)` and `H3=(5,4)` flanking `(4,4)` right before the Goal!
  3. **`variant_reward_shift`**: Drops coin value from `+3.0` to `+0.2` (barely canceling the `-0.2` step cost). Tests whether frozen policies stubbornly waste steps chasing almost-worthless coins.

---

## 5. Initializing `GridQuestEnv` (`__init__` & Properties)

```python
class GridQuestEnv:
    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config: EnvConfig = config if config is not None else ENV_PRESETS["baseline"]
        self._rng: np.random.Generator = np.random.default_rng(0)
        self._state: int | None = None
        self._steps: int = 0
        self._done: bool = False

        self._valid_start_cells: list[tuple[int, int]] = [
            (r, c)
            for r in range(N_ROWS)
            for c in range(N_COLS)
            if (r, c) not in WALLS and (r, c) not in HAZARDS and (r, c) != GOAL_CELL
        ]
        self._non_terminal_states: list[int] = [
            encode_state(r, c, mask)
            for r, c in self._valid_start_cells
            for mask in range(N_COIN_MASKS)
        ]

    @property
    def valid_start_cells(self) -> list[tuple[int, int]]:
        """All 27 non-terminal walkable cells (excluding walls, hazards, and goal)."""
        return list(self._valid_start_cells)

    @property
    def non_terminal_states(self) -> list[int]:
        """All 216 non-terminal state IDs (27 walkable cells x 8 coin masks)."""
        return list(self._non_terminal_states)
```

### Plain-English Explanation
- **`self._valid_start_cells`**: Loops over all 36 squares and keeps only those that are **not** walls (5), **not** hazards (3), and **not** the goal (1) → `36 - 5 - 3 - 1 = 27` safe walkable cells.
- **`self._non_terminal_states`**: Pairs all `27` safe cells with all `8` coin masks → `27 × 8 = 216` states where the game is still active.
- **Why return `list(self._valid_start_cells)` in the `@property`?** Returning a fresh copy prevents external code from accidentally mutating the environment's internal list!

---

## 6. The Single Source of Truth (`_resolve_deterministic_move`)

```python
    def _resolve_deterministic_move(
        self,
        row: int,
        col: int,
        coin_mask: int,
        exec_action: int,
    ) -> tuple[int, float, bool, bool, bool, bool]:
        """Single source of truth for executing one deterministic move."""
        dr, dc = ACTION_DELTAS[exec_action]
        nr, nc = row + dr, col + dc

        # Out-of-bounds or wall collision keeps the agent in place
        if not (0 <= nr < N_ROWS and 0 <= nc < N_COLS) or (nr, nc) in WALLS:
            nr, nc = row, col

        reward = self.config.step_penalty
        new_mask = coin_mask
        collected_coin = False

        # One-time coin pickup on entering an uncollected coin cell
        if (nr, nc) in COINS:
            bit = COINS[(nr, nc)]
            if (new_mask & (1 << bit)) == 0:
                new_mask |= 1 << bit
                reward += self.config.coin_reward
                collected_coin = True

        # Terminal checks (additive with step_penalty)
        terminated = False
        success = False
        hit_hazard = False

        if (nr, nc) == GOAL_CELL:
            reward += self.config.goal_reward
            terminated = True
            success = True
        elif (nr, nc) in HAZARDS:
            reward += self.config.hazard_penalty
            terminated = True
            hit_hazard = True

        next_state = encode_state(nr, nc, new_mask)
        return next_state, reward, terminated, success, hit_hazard, collected_coin
```

### Plain-English Explanation
This is the **heart of the entire file**. Given where you are and the **actual** direction moved (`exec_action`), it computes the exact next state and reward in 4 clean steps:
1. **Wall / boundary check**: Computes candidate `(nr, nc)`. If it's off the 6×6 board or inside `WALLS`, resets `(nr, nc)` back to `(row, col)`.
2. **Base step cost**: Starts every move with `reward = -0.2` (`step_penalty`), which encourages the AI to find short paths instead of wandering forever.
3. **One-time coin pickup (bitmask check)**:
   - `(new_mask & (1 << bit)) == 0` checks whether bit `bit` is currently `0` (coin still on the floor).
   - If so, `new_mask |= 1 << bit` flips that bit to `1`, adds `+3.0` (`+2.8` net), and sets `collected_coin = True`.
   - If the player walks back onto the same square later, that bit is already `1`, so **no double-counting**!
4. **Additive terminal check**:
   - Entering `G=(5,5)` adds `+10.0` → total reward `+9.8`, `terminated=True`, `success=True`.
   - Entering any `H` adds `-10.0` → total reward `-10.2`, `terminated=True`, `hit_hazard=True`.

**Why is this shared helper so important?** Both `get_transition_model()` (for Value Iteration) and `step()` (for Q-Learning & REINFORCE) call `_resolve_deterministic_move()`. That guarantees **zero simulator–model drift** — all 3 algorithms play the exact same game!

---

## 7. Exact Transition Table (`get_transition_model`)

```python
    def get_transition_model(self) -> dict[int, dict[int, list[tuple[float, int, float, bool]]]]:
        """Build exact transition table ``P[s][a] -> [(prob, next_s, reward, terminated), ...]``."""
        p_slip = self.config.slip_prob
        model: dict[int, dict[int, list[tuple[float, int, float, bool]]]] = {}

        for s in self._non_terminal_states:
            row, col, mask = decode_state(s)
            action_map: dict[int, list[tuple[float, int, float, bool]]] = {}

            for a in range(N_ACTIONS):
                branches = (
                    (a, 1.0 - p_slip),
                    ((a - 1) % N_ACTIONS, p_slip / 2.0),
                    ((a + 1) % N_ACTIONS, p_slip / 2.0),
                )
                merged: dict[tuple[int, float, bool], float] = {}
                for exec_action, prob in branches:
                    if prob <= 0.0:
                        continue
                    next_s, reward, terminated, *_ = self._resolve_deterministic_move(
                        row, col, mask, exec_action
                    )
                    key = (next_s, reward, terminated)
                    merged[key] = merged.get(key, 0.0) + prob

                action_map[a] = [
                    (prob, next_s, reward, terminated)
                    for (next_s, reward, terminated), prob in merged.items()
                ]

            model[s] = action_map

        return model
```

### Plain-English Explanation
Dynamic Programming (Value Iteration) needs the complete probability table $P(s', r \mid s, a)$:
- For every one of the `216` non-terminal states `s` and every one of the `4` actions `a`, it evaluates the 3 possible slip branches:
  - Intended direction `a` with probability `1.0 - p_slip`
  - Left-perpendicular `(a - 1) % 4` with probability `p_slip / 2`
  - Right-perpendicular `(a + 1) % 4` with probability `p_slip / 2`
- **`if prob <= 0.0: continue`**: On `baseline` (`p_slip = 0.0`), the two slip branches have probability `0.0` and are skipped, leaving one clean `(1.0, next_s, reward, terminated)` entry.
- **`merged[key] = merged.get(key, 0.0) + prob` (Wall-Bounce Merging)**: Imagine standing at corner `(0, 0)` on ice (`p_slip = 0.25`) and pressing `UP`. Both intended `UP` (`0.75`) and slipped `LEFT` (`0.125`) hit boundaries and leave you at `(0, 0)` with reward `-0.2`. Merging sums their probabilities into a single `0.875` entry (plus `0.125` for slipping `RIGHT` to `(0, 1)`), so every `P[s][a]` has unique outcomes summing strictly to `1.0`.

---

## 8. Playing Episodes (`reset` & `step`)

```python
    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        """Reset episode state and return ``(state_id, info)``."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self.config.start_mode == "fixed":
            row, col = START_CELL
        else:
            idx = int(self._rng.integers(0, len(self._valid_start_cells)))
            row, col = self._valid_start_cells[idx]

        coin_mask = 0
        self._state = encode_state(row, col, coin_mask)
        self._steps = 0
        self._done = False

        info: dict[str, Any] = {
            "row": row,
            "col": col,
            "coin_mask": coin_mask,
            "steps": self._steps,
            "success": False,
            "hit_hazard": False,
            "collected_coin": False,
        }
        return self._state, info
```

```python
    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Execute one step in the environment and return ``(s', r, terminated, truncated, info)``."""
        if self._state is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError(
                "Episode has ended (terminated or truncated); call reset() before step()."
            )
        if action not in ACTION_DELTAS:
            raise ValueError(f"Invalid action={action!r}; expected one of 0, 1, 2, 3.")

        row, col, mask = decode_state(self._state)

        p_slip = self.config.slip_prob
        if p_slip <= 0.0:
            exec_action = action
        else:
            u = float(self._rng.random())
            if u < 1.0 - p_slip:
                exec_action = action
            elif u < 1.0 - p_slip / 2.0:
                exec_action = (action - 1) % N_ACTIONS
            else:
                exec_action = (action + 1) % N_ACTIONS

        (
            next_state,
            reward,
            terminated,
            success,
            hit_hazard,
            collected_coin,
        ) = self._resolve_deterministic_move(row, col, mask, exec_action)

        self._steps += 1
        truncated = (not terminated) and (self._steps >= self.config.max_steps)
        self._done = terminated or truncated
        self._state = next_state

        nr, nc, new_mask = decode_state(next_state)
        info: dict[str, Any] = {
            "row": nr,
            "col": nc,
            "coin_mask": new_mask,
            "steps": self._steps,
            "success": success,
            "hit_hazard": hit_hazard,
            "collected_coin": collected_coin,
        }
        return next_state, reward, terminated, truncated, info
```

### Plain-English Explanation
- **`reset(seed)`**:
  - When `seed` is given, creates a fresh `np.random.default_rng(seed)` so the episode is 100% repeatable. When `seed=None`, keeps advancing the existing RNG stream.
  - Picks `(0, 0)` on `baseline` or a uniform random cell from all `27` safe cells on `variant_start_shift`, always starting with `coin_mask = 0` (coins are only collected upon *entering* a coin cell via `step()`).
- **`step(action)`**:
  - **Lifecycle guards**: Raises `RuntimeError` if someone calls `step()` before `reset()` or keeps stepping after the episode already ended — catching subtle RL training bugs immediately!
  - **Slip sampling**: Draws a uniform random number `u ∈ [0, 1)`:
    - `[0, 1 - p_slip)` → intended `action` (width `1 - p_slip` = 75%)
    - `[1 - p_slip, 1 - p_slip/2)` → left-perpendicular (width `p_slip / 2` = 12.5%)
    - `[1 - p_slip/2, 1)` → right-perpendicular (width `p_slip / 2` = 12.5%)
  - **`terminated` vs. `truncated`** (standard Gymnasium RL convention):
    - `terminated = True`: the episode ended naturally because the agent reached Goal `G` or fell into Hazard `H`.
    - `truncated = True`: the agent ran out of time (`self._steps >= 60`) without terminating. Separating these two flags is crucial in RL so Q-Learning still bootstraps future value on time-outs, but stops bootstrapping on true terminal states!

---

## 9. How to Explain This in 60 Seconds (Presentation Cheat Sheet)

> *"In Issue #1, we formalized our 6×6 Treasure-Hunt game as a finite Markov Decision Process in `src/gridquest/env/gridworld.py`. Because coins can only be collected once, `(row, col)` alone isn't Markov — so `encode_state` packs a 3-bit `coin_mask` into an integer `0..287` (`216` non-terminal states). To guarantee zero simulator–model drift between Value Iteration and our model-free agents (Q-Learning and REINFORCE), both `step()` and `get_transition_model()` call one shared `_resolve_deterministic_move()` helper, and `get_transition_model()` merges duplicate wall-bounce probabilities so every distribution sums strictly to `1.0`. Finally, we locked four immutable `ENV_PRESETS` (`baseline`, `start_shift`, `slip_shift`, `reward_shift`) for our frozen-policy robustness benchmark."*
