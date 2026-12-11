"""Headless unit tests for the 2D Matplotlib renderer and GIF exporter (Issue #4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image

from gridquest.agents import N_ACTIONS, N_STATES, BaseAgent
from gridquest.env import (
    ACTION_DOWN,
    ACTION_RIGHT,
    ACTION_UP,
    ENV_PRESETS,
    GOAL_CELL,
    EnvConfig,
    GridQuestEnv,
    decode_state,
    encode_state,
)
from gridquest.viz import record_episode_gif, render_frame, rollout_trajectory


class _ScriptedAgent(BaseAgent):
    """Minimal concrete BaseAgent that plays a fixed action sequence."""

    name = "scripted_dummy"

    def __init__(self, actions: list[int]) -> None:
        self._actions = list(actions)
        self._cursor = 0
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)

    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        return {"train_time_sec": 0.0, "convergence_curve": [0.0]}

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        idx = min(self._cursor, len(self._actions) - 1)
        self._cursor += 1
        return self._actions[idx]

    def get_policy(self) -> np.ndarray:
        return self._policy.copy()

    def save(self, path: Path) -> None:
        target = self._prepare_save_path(path)
        np.savez(target, policy=self._policy)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            self._policy = np.array(data["policy"], dtype=np.float64)


def _count_coin_patches(ax: Axes) -> int:
    """Count rendered uncollected coin Circle patches on ``ax``."""
    return sum(
        1
        for patch in ax.patches
        if isinstance(patch, Circle) and (patch.get_gid() or "").startswith("coin_")
    )


def test_render_frame_orientation_hud_and_coin_visibility() -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    start_state = encode_state(0, 0, 0b000)

    fig, ax = render_frame(env, start_state, step=0, total_reward=0.0, title="")
    try:
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)

        # Matrix orientation: (0, 0) at top-left -> y_top < y_bottom after invert_yaxis()
        y_bottom, y_top = ax.get_ylim()
        assert y_top < y_bottom

        hud = ax.get_title()
        assert not hud.startswith("|")
        assert "Step: 0/60" in hud
        assert "Coins: 0/3" in hud
        assert "Return: +0.00" in hud
        assert _count_coin_patches(ax) == 3

        # Re-render onto the same axes with C2 collected (bit 1 = 1) and a custom title
        mid_state = encode_state(2, 1, 0b010)
        fig2, ax2 = render_frame(
            env,
            mid_state,
            step=3,
            total_reward=2.4,
            trail=[(0, 0), (1, 0), (2, 0), (2, 1)],
            title="Baseline Demo",
            ax=ax,
        )
        assert fig2 is fig
        assert ax2 is ax
        y_bottom2, y_top2 = ax2.get_ylim()
        assert y_top2 < y_bottom2

        hud2 = ax2.get_title()
        assert hud2.startswith("Baseline Demo | ")
        assert "Step: 3/60" in hud2
        assert "Coins: 1/3" in hud2
        assert "Return: +2.40" in hud2
        assert _count_coin_patches(ax2) == 2

        # All 3 coins collected -> 0 coin patches drawn
        all_coins_state = encode_state(5, 5, 0b111)
        render_frame(env, all_coins_state, step=18, total_reward=15.4, ax=ax)
        assert _count_coin_patches(ax) == 0
    finally:
        plt.close(fig)


def test_render_frame_agent_above_uncollected_coin() -> None:
    """When spawning on an uncollected coin in variant_start_shift, both stay visible."""
    env = GridQuestEnv(ENV_PRESETS["variant_start_shift"])
    # Standing on C2=(2, 1) with coin_mask=0 (coin still uncollected)
    state_on_coin = encode_state(2, 1, 0b000)
    fig, ax = render_frame(env, state_on_coin, step=0, total_reward=0.0)
    try:
        coin_zorders = [
            patch.get_zorder()
            for patch in ax.patches
            if isinstance(patch, Circle) and (patch.get_gid() or "").startswith("coin_")
        ]
        agent_zorders = [
            patch.get_zorder()
            for patch in ax.patches
            if isinstance(patch, Circle) and patch.get_gid() == "agent"
        ]
        assert len(coin_zorders) == 3
        assert len(agent_zorders) == 1
        assert agent_zorders[0] > max(coin_zorders)
    finally:
        plt.close(fig)


def test_rollout_trajectory_goal_win_and_hazard_loss() -> None:
    # 1. Optimal 10-step Manhattan path collecting C2 and C3 then reaching Goal G=(5, 5)
    goal_actions = [
        ACTION_DOWN,
        ACTION_DOWN,
        ACTION_RIGHT,  # C2=(2, 1)
        ACTION_DOWN,
        ACTION_RIGHT,
        ACTION_RIGHT,
        ACTION_DOWN,  # C3=(4, 3)
        ACTION_RIGHT,
        ACTION_RIGHT,
        ACTION_DOWN,  # G=(5, 5)
    ]
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    goal_traj = rollout_trajectory(env, _ScriptedAgent(goal_actions), seed=42, greedy=True)

    assert len(goal_traj) == 11  # step 0 .. step 10
    assert goal_traj[0]["step"] == 0
    assert goal_traj[0]["action"] is None
    assert goal_traj[0]["total_reward"] == pytest.approx(0.0)
    assert goal_traj[-1]["step"] == 10
    assert goal_traj[-1]["terminated"] is True
    assert goal_traj[-1]["truncated"] is False
    assert goal_traj[-1]["info"]["success"] is True
    assert decode_state(goal_traj[-1]["state"]) == (*GOAL_CELL, 0b110)
    assert goal_traj[-1]["total_reward"] == pytest.approx(14.0)

    # 2. Path stepping into Hazard H1=(2, 2): (0,0)->(1,0)->(2,0)->(2,1)[C2]->(2,2)[H1]
    hazard_actions = [ACTION_DOWN, ACTION_DOWN, ACTION_RIGHT, ACTION_RIGHT]
    hazard_traj = rollout_trajectory(env, _ScriptedAgent(hazard_actions), seed=42, greedy=True)

    assert len(hazard_traj) == 5  # step 0 .. step 4
    assert hazard_traj[0]["step"] == 0
    assert hazard_traj[-1]["step"] == 4
    assert hazard_traj[-1]["terminated"] is True
    assert hazard_traj[-1]["info"]["hit_hazard"] is True
    assert hazard_traj[-1]["info"]["success"] is False
    assert decode_state(hazard_traj[-1]["state"])[:2] == (2, 2)


def test_rollout_trajectory_truncation() -> None:
    short_env = GridQuestEnv(EnvConfig(name="short", max_steps=4))
    wall_bumper = _ScriptedAgent([ACTION_UP])
    traj = rollout_trajectory(short_env, wall_bumper, seed=7, greedy=True)

    assert len(traj) == 5  # step 0 .. step 4
    assert traj[-1]["step"] == 4
    assert traj[-1]["terminated"] is False
    assert traj[-1]["truncated"] is True


def test_record_episode_gif_creates_valid_gif_and_validates_fps(tmp_path: Path) -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    hazard_actions = [ACTION_DOWN, ACTION_DOWN, ACTION_RIGHT, ACTION_RIGHT]
    agent = _ScriptedAgent(hazard_actions)

    out_path = tmp_path / "nested" / "gifs" / "episode_demo.gif"
    before_figs = set(plt.get_fignums())

    returned = record_episode_gif(
        env=env,
        agent=agent,
        save_path=out_path,
        seed=42,
        greedy=True,
        fps=4,
        title="Smoke Test",
    )

    assert returned == out_path
    assert out_path.exists()
    assert out_path.stat().st_size > 0
    # Verify no lingering open Matplotlib figures
    assert set(plt.get_fignums()) == before_figs

    # Verify GIF readability, distinct frames, and terminal-frame hold duration
    with Image.open(out_path) as img:
        assert img.format == "GIF"
        assert img.width > 0 and img.height > 0
        n_frames = getattr(img, "n_frames", 1)
        assert n_frames >= 5
        durations = []
        for idx in range(n_frames):
            img.seek(idx)
            durations.append(int(img.info.get("duration", 0)))
        assert sum(durations) == 7 * 250  # 5 episode frames + 2 hold ticks at 4 fps

    # Non-positive or boolean fps must raise ValueError
    with pytest.raises(ValueError, match="fps"):
        record_episode_gif(env, _ScriptedAgent(hazard_actions), out_path, seed=42, fps=0)
    with pytest.raises(ValueError, match="fps"):
        record_episode_gif(env, _ScriptedAgent(hazard_actions), out_path, seed=42, fps=-3)
    with pytest.raises(ValueError, match="fps"):
        record_episode_gif(env, _ScriptedAgent(hazard_actions), out_path, seed=42, fps=False)
