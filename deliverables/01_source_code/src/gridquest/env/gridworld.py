"""6x6 Treasure-Hunt Gridworld MDP environment (GridQuestEnv).

Implements the exact state/action encoding, deterministic and stochastic slip
transition dynamics, and 4 named evaluation presets defined in
``docs/architecture.md``.
"""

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


class GridQuestEnv:
    """6x6 Treasure-Hunt Gridworld environment with exact MDP transition model.

    Both ``step()`` and ``get_transition_model()`` delegate to
    ``_resolve_deterministic_move()``, guaranteeing zero drift between the
    simulator experienced by model-free agents (Q-Learning, REINFORCE) and the
    exact transition table used by Dynamic Programming (Value Iteration).
    """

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

    def _resolve_deterministic_move(
        self,
        row: int,
        col: int,
        coin_mask: int,
        exec_action: int,
    ) -> tuple[int, float, bool, bool, bool, bool]:
        """Single source of truth for executing one deterministic move.

        Returns
        -------
        tuple
            ``(next_state, reward, terminated, success, hit_hazard, collected_coin)``
        """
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

    def get_transition_model(self) -> dict[int, dict[int, list[tuple[float, int, float, bool]]]]:
        """Build exact transition table ``P[s][a] -> [(prob, next_s, reward, terminated), ...]``.

        Duplicate ``(next_s, reward, terminated)`` outcomes (e.g., when two slip
        directions bounce off walls into the same state) are merged by summing
        their probabilities. Zero-probability branches are omitted.
        """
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

    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        """Reset episode state and return ``(state_id, info)``.

        In ``variant_start_shift`` (``start_mode == 'random_valid'``), the
        starting cell is sampled uniformly from all 27 ``valid_start_cells``
        with ``coin_mask = 0`` (coins are only collected upon entering a coin
        cell via ``step()``).
        """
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
