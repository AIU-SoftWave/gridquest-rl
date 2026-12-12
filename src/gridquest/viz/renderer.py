"""Pure-Matplotlib headless-safe 2D renderer and GIF exporter for GridQuest-RL.

Renders the 6x6 Treasure-Hunt Gridworld with matrix-aligned orientation
(``S=(0, 0)`` top-left, ``G=(5, 5)`` bottom-right), dynamic bitmask coin
visibility, optional movement trail, and HUD status bar, plus animated ``.gif``
trajectory export via ``PillowWriter``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from gridquest.agents import BaseAgent, make_rng
from gridquest.env import (
    ACTION_NAMES,
    COINS,
    GOAL_CELL,
    HAZARDS,
    N_COINS,
    N_COLS,
    N_ROWS,
    START_CELL,
    WALLS,
    GridQuestEnv,
    decode_state,
)

# Canonical color palette
COLOR_FLOOR: str = "#F8FAFC"
COLOR_GRIDLINE: str = "#CBD5E1"
COLOR_WALL: str = "#1E293B"
COLOR_HAZARD: str = "#EF4444"
COLOR_COIN: str = "#F59E0B"
COLOR_GOAL: str = "#10B981"
COLOR_AGENT: str = "#2563EB"
COLOR_START_TEXT: str = "#64748B"

# Visual layer z-order so agent remains visible even when spawned on a coin cell
ZORDER_TILE: int = 1
ZORDER_BADGE: int = 2
ZORDER_COIN: int = 3
ZORDER_TRAIL: int = 4
ZORDER_AGENT: int = 5

# Extra ticks to hold the terminal frame in animated GIFs
FINAL_FRAME_HOLD_TICKS: int = 2


def _tile_color(row: int, col: int) -> str:
    """Return the background hex color for grid cell ``(row, col)``."""
    cell = (row, col)
    if cell in WALLS:
        return COLOR_WALL
    if cell in HAZARDS:
        return COLOR_HAZARD
    if cell == GOAL_CELL:
        return COLOR_GOAL
    return COLOR_FLOOR


def _format_hud_title(
    title: str,
    step: int,
    max_steps: int,
    coin_mask: int,
    total_reward: float,
    action: int | None = None,
    outcome: str | None = None,
) -> str:
    """Build a concise HUD title string for the current frame."""
    collected_coins = coin_mask.bit_count()
    parts: list[str] = []
    cleaned_title = title.strip()
    if cleaned_title:
        parts.append(cleaned_title)

    parts.append(f"Step: {step}/{max_steps}")
    parts.append(f"Coins: {collected_coins}/{N_COINS}")
    parts.append(f"Return: {total_reward:+.2f}")

    tag_parts: list[str] = []
    if action is not None and action in ACTION_NAMES:
        tag_parts.append(ACTION_NAMES[action])
    if outcome:
        tag_parts.append(f"({outcome})" if tag_parts else outcome)
    if tag_parts:
        parts.append(" ".join(tag_parts))

    return " | ".join(parts)


def _draw_legend(ax: Axes) -> None:
    """Attach a compact horizontal visual legend beneath the grid."""
    handles = [
        Patch(facecolor=COLOR_WALL, edgecolor=COLOR_GRIDLINE, label="Wall"),
        Patch(facecolor=COLOR_HAZARD, edgecolor=COLOR_GRIDLINE, label="Hazard (H)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_COIN,
            markeredgecolor="#B45309",
            markersize=8,
            label="Coin",
        ),
        Patch(facecolor=COLOR_GOAL, edgecolor=COLOR_GRIDLINE, label="Goal (G)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=COLOR_AGENT,
            markeredgecolor="#FFFFFF",
            markersize=8,
            label="Agent",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=5,
        frameon=False,
        fontsize=8.5,
        handlelength=1.2,
        columnspacing=1.0,
    )


def _frame_outcome(entry: dict[str, Any]) -> str | None:
    """Derive a short terminal outcome badge from a rollout entry."""
    info = entry.get("info", {})
    if info.get("success"):
        return "GOAL"
    if info.get("hit_hazard"):
        return "HAZARD"
    if entry.get("truncated"):
        return "TIMEOUT"
    return None


def render_frame(
    env: GridQuestEnv,
    state: int,
    step: int = 0,
    total_reward: float = 0.0,
    trail: Sequence[tuple[int, int]] | None = None,
    title: str = "",
    ax: Axes | None = None,
    action: int | None = None,
    outcome: str | None = None,
) -> tuple[Figure, Axes]:
    """Render a single 2D frame of ``GridQuestEnv`` at ``state``.

    Maps matrix ``(row, col)`` to Cartesian ``(x=col, y=row)`` and calls
    ``ax.invert_yaxis()`` so ``S=(0, 0)`` is top-left and ``G=(5, 5)`` is
    bottom-right. Never calls ``plt.show()``.
    """
    agent_row, agent_col, coin_mask = decode_state(state)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.4, 6.8))
    else:
        fig = ax.figure
        ax.clear()

    # 1. Draw all 36 grid tiles and static tile badges
    for row in range(N_ROWS):
        for col in range(N_COLS):
            tile = Rectangle(
                (col - 0.5, row - 0.5),
                1.0,
                1.0,
                facecolor=_tile_color(row, col),
                edgecolor=COLOR_GRIDLINE,
                linewidth=1.0,
                zorder=ZORDER_TILE,
            )
            ax.add_patch(tile)

            cell = (row, col)
            if cell in HAZARDS:
                ax.text(
                    col,
                    row,
                    "H",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=13,
                    fontweight="bold",
                    zorder=ZORDER_BADGE,
                )
            elif cell == GOAL_CELL:
                ax.text(
                    col,
                    row,
                    "G",
                    ha="center",
                    va="center",
                    color="#FFFFFF",
                    fontsize=13,
                    fontweight="bold",
                    zorder=ZORDER_BADGE,
                )
            elif cell == START_CELL:
                ax.text(
                    col - 0.34,
                    row - 0.32,
                    "S",
                    ha="left",
                    va="top",
                    color=COLOR_START_TEXT,
                    fontsize=9,
                    fontweight="bold",
                    zorder=ZORDER_BADGE,
                )

    # 2. Draw uncollected coins (vanish as soon as their bit flips to 1)
    for (coin_row, coin_col), bit in COINS.items():
        if (coin_mask & (1 << bit)) == 0:
            coin_patch = Circle(
                (coin_col, coin_row),
                radius=0.33,
                facecolor=COLOR_COIN,
                edgecolor="#B45309",
                linewidth=1.5,
                zorder=ZORDER_COIN,
                gid=f"coin_{bit}",
            )
            ax.add_patch(coin_patch)
            ax.text(
                coin_col,
                coin_row,
                f"C{bit + 1}",
                ha="center",
                va="center",
                color="#FFFFFF",
                fontsize=8.5,
                fontweight="bold",
                zorder=ZORDER_COIN + 0.1,
            )

    # 3. Draw optional dotted movement trail
    if trail is not None and len(trail) >= 2:
        trail_x = [col for _, col in trail]
        trail_y = [row for row, _ in trail]
        ax.plot(
            trail_x,
            trail_y,
            linestyle=":",
            linewidth=2.0,
            color=COLOR_AGENT,
            alpha=0.45,
            marker="o",
            markersize=4.0,
            zorder=ZORDER_TRAIL,
        )

    # 4. Draw agent above coins so spawning on an uncollected coin keeps both visible
    agent_patch = Circle(
        (agent_col, agent_row),
        radius=0.23,
        facecolor=COLOR_AGENT,
        edgecolor="#FFFFFF",
        linewidth=2.0,
        zorder=ZORDER_AGENT,
        gid="agent",
    )
    ax.add_patch(agent_patch)

    # 5. Lock matrix-aligned coordinates: (0, 0) top-left, (5, 5) bottom-right
    ax.set_xlim(-0.5, N_COLS - 0.5)
    ax.set_ylim(-0.5, N_ROWS - 0.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.set_xlabel("Col", fontsize=9.5)
    ax.set_ylabel("Row", fontsize=9.5)
    ax.tick_params(length=0, labelsize=9)

    hud_title = _format_hud_title(
        title=title,
        step=step,
        max_steps=env.config.max_steps,
        coin_mask=coin_mask,
        total_reward=total_reward,
        action=action,
        outcome=outcome,
    )
    ax.set_title(hud_title, fontsize=10.5, fontweight="bold", pad=10)
    _draw_legend(ax)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.90, bottom=0.16)
    return fig, ax


def rollout_trajectory(
    env: GridQuestEnv,
    agent: BaseAgent,
    seed: int,
    greedy: bool = True,
) -> list[dict[str, Any]]:
    """Roll out one full episode and return every step frame from ``step=0`` to termination."""
    rng = make_rng(seed)
    state, info = env.reset(seed=seed)

    trajectory: list[dict[str, Any]] = [
        {
            "state": int(state),
            "step": 0,
            "action": None,
            "reward": 0.0,
            "total_reward": 0.0,
            "terminated": False,
            "truncated": False,
            "info": dict(info),
        }
    ]

    terminated = False
    truncated = False
    total_reward = 0.0
    step = 0

    while not (terminated or truncated):
        action = int(agent.select_action(state, greedy=greedy, rng=rng))
        next_state, reward, terminated, truncated, step_info = env.step(action)
        step += 1
        total_reward += float(reward)
        trajectory.append(
            {
                "state": int(next_state),
                "step": step,
                "action": action,
                "reward": float(reward),
                "total_reward": total_reward,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": dict(step_info),
            }
        )
        state = next_state

    return trajectory


def record_episode_gif(
    env: GridQuestEnv,
    agent: BaseAgent,
    save_path: Path | str,
    seed: int,
    greedy: bool = True,
    fps: int = 4,
    title: str = "",
    dpi: int = 100,
) -> Path:
    """Roll out an episode and export an animated ``.gif`` via ``PillowWriter``."""
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"fps must be a positive integer, got {fps!r}.")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi!r}.")

    target = Path(save_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    trajectory = rollout_trajectory(env=env, agent=agent, seed=seed, greedy=greedy)
    trails: list[list[tuple[int, int]]] = []
    running_trail: list[tuple[int, int]] = []
    for entry in trajectory:
        row, col, _ = decode_state(entry["state"])
        running_trail.append((row, col))
        trails.append(list(running_trail))

    last_idx = len(trajectory) - 1
    frame_indices = list(range(len(trajectory))) + [last_idx] * FINAL_FRAME_HOLD_TICKS

    fig, ax = plt.subplots(figsize=(6.4, 6.8))
    try:

        def _update(frame_idx: int) -> None:
            entry = trajectory[frame_idx]
            render_frame(
                env=env,
                state=entry["state"],
                step=entry["step"],
                total_reward=entry["total_reward"],
                trail=trails[frame_idx],
                title=title,
                ax=ax,
                action=entry["action"],
                outcome=_frame_outcome(entry),
            )

        anim = FuncAnimation(
            fig,
            _update,
            frames=frame_indices,
            interval=max(1, round(1000 / fps)),
            repeat=False,
            cache_frame_data=False,
        )
        anim.save(str(target), writer=PillowWriter(fps=fps), dpi=dpi)
    finally:
        plt.close(fig)

    return target
