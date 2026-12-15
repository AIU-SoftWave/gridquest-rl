"""Reproduce, verify, and visualize 3 concrete robustness failure cases (Issue #10).

Reads ``experiments/results/robustness_raw.csv`` and loads the strictly frozen
baseline checkpoints from ``experiments/checkpoints/{agent}_seed{seed}.npz``
without ever calling ``train()``. Re-runs deterministic rollouts via the exact
``SeedSequence(eval_seed).spawn(2)`` child environment seed, asserts 100% parity
with ``robustness_raw.csv``, prints step-by-step diagnostics, and exports:

- ``report/figures/failure_case1_start_shift.gif``
- ``report/figures/failure_case2_slip_hazard.gif``
- ``report/figures/failure_case3_reward_detour.png``

Run headless via::

    MPLBACKEND=Agg python experiments/analyze_failure_cases.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle

from gridquest.agents import (
    BaseAgent,
    QLearningAgent,
    ReinforceAgent,
    ValueIterationAgent,
)
from gridquest.env import (
    ACTION_DELTAS,
    ACTION_NAMES,
    COINS,
    ENV_PRESETS,
    GOAL_CELL,
    HAZARDS,
    N_COLS,
    N_ROWS,
    WALLS,
    GridQuestEnv,
    decode_state,
)
from gridquest.viz.renderer import (
    COLOR_AGENT,
    COLOR_COIN,
    COLOR_FLOOR,
    COLOR_GOAL,
    COLOR_GRIDLINE,
    COLOR_HAZARD,
    COLOR_START_TEXT,
    COLOR_WALL,
    FINAL_FRAME_HOLD_TICKS,
    _frame_outcome,
    record_episode_gif,
    render_frame,
    rollout_trajectory,
)

RAW_CSV_PATH = Path("experiments/results/robustness_raw.csv")
CHECKPOINTS_DIR = Path("experiments/checkpoints")
FIGURES_DIR = Path("report/figures")


def _derive_env_seed(eval_seed: int) -> int:
    """Derive the exact child env seed used by ``evaluate_frozen_agent``."""
    env_ss, _ = np.random.SeedSequence(int(eval_seed)).spawn(2)
    return int(env_ss.generate_state(1, dtype=np.uint32)[0])


def _load_frozen(agent_cls: type[BaseAgent], ckpt_name: str) -> BaseAgent:
    """Instantiate and load a frozen baseline checkpoint without calling ``train()``."""
    agent = agent_cls()
    agent.load(CHECKPOINTS_DIR / ckpt_name)
    return agent


def _verify_against_csv(
    raw_df: pd.DataFrame,
    agent_key: str,
    train_seed: int,
    condition: str,
    ep_idx: int,
    trajectory: list[dict[str, Any]],
) -> pd.Series:
    """Assert 100% parity between a re-run trajectory and ``robustness_raw.csv``."""
    matches = raw_df[
        (raw_df["agent"] == agent_key)
        & (raw_df["train_seed"] == train_seed)
        & (raw_df["condition"] == condition)
        & (raw_df["ep_idx"] == ep_idx)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected 1 CSV row for ({agent_key}, {train_seed}, {condition}, {ep_idx}), "
            f"got {len(matches)}."
        )
    row = matches.iloc[0]
    last = trajectory[-1]
    steps = len(trajectory) - 1
    total_reward = float(last["total_reward"])
    success = bool(last["info"].get("success", False))
    hit_hazard = bool(last["info"].get("hit_hazard", False))
    coins = int(last["info"].get("coin_mask", 0)).bit_count()

    if steps != int(row["steps"]):
        raise AssertionError(f"steps mismatch: {steps} != {int(row['steps'])}")
    if not np.isclose(total_reward, float(row["total_reward"]), atol=1e-9):
        raise AssertionError(
            f"total_reward mismatch: {total_reward} != {float(row['total_reward'])}"
        )
    if success != bool(row["success"]):
        raise AssertionError(f"success mismatch: {success} != {bool(row['success'])}")
    if hit_hazard != bool(row["hit_hazard"]):
        raise AssertionError(f"hit_hazard mismatch: {hit_hazard} != {bool(row['hit_hazard'])}")
    if coins != int(row["coins_collected"]):
        raise AssertionError(f"coins mismatch: {coins} != {int(row['coins_collected'])}")
    return row


def _extract_trails(trajectory: list[dict[str, Any]]) -> list[list[tuple[int, int]]]:
    """Build cumulative ``(row, col)`` coordinate trails for every trajectory frame."""
    trails: list[list[tuple[int, int]]] = []
    running: list[tuple[int, int]] = []
    for entry in trajectory:
        row, col, _ = decode_state(entry["state"])
        running.append((row, col))
        trails.append(list(running))
    return trails


def _print_slip_trace(
    label: str,
    eval_seed: int,
    env_seed: int,
    trajectory: list[dict[str, Any]],
) -> None:
    """Print step-by-step slip trace diagnostics for a verified rollout."""
    print(
        f"\n[{label} verified] eval_seed={eval_seed} env_seed={env_seed} "
        f"steps={len(trajectory) - 1} ret={trajectory[-1]['total_reward']:.2f}"
    )
    for i in range(1, len(trajectory)):
        prev_e, curr_e = trajectory[i - 1], trajectory[i]
        pr, pc, pm = decode_state(prev_e["state"])
        cr, cc, cm = decode_state(curr_e["state"])
        act = int(curr_e["action"])
        dr, dc = ACTION_DELTAS[act]
        er, ec = pr + dr, pc + dc
        intended = (
            (er, ec)
            if (0 <= er < N_ROWS and 0 <= ec < N_COLS and (er, ec) not in WALLS)
            else (pr, pc)
        )
        slipped = (cr, cc) != intended
        print(
            f"  step={curr_e['step']:2d} ({pr},{pc}) mask={pm:03b} {ACTION_NAMES[act]:5s} -> "
            f"({cr},{cc}) mask={cm:03b} slipped={str(slipped):5s} "
            f"rew={curr_e['reward']:+5.1f} tot={curr_e['total_reward']:+6.2f}"
        )


def _save_terminal_frame_png(
    env: GridQuestEnv,
    trajectory: list[dict[str, Any]],
    title: str,
    save_path: Path,
    dpi: int = 150,
) -> Path:
    """Save the terminal frame of ``trajectory`` with its full movement trail as PNG."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    trails = _extract_trails(trajectory)
    last = trajectory[-1]
    fig, _ = render_frame(
        env=env,
        state=last["state"],
        step=last["step"],
        total_reward=last["total_reward"],
        trail=trails[-1],
        title=title,
        action=last["action"],
        outcome=_frame_outcome(last),
    )
    try:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return save_path


def _save_side_by_side_gif(
    env: GridQuestEnv,
    left_traj: list[dict[str, Any]],
    right_traj: list[dict[str, Any]],
    left_title: str,
    right_title: str,
    save_path: Path,
    fps: int = 5,
    dpi: int = 90,
) -> Path:
    """Export a synchronized side-by-side animated GIF comparing two trajectories."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    left_trails = _extract_trails(left_traj)
    right_trails = _extract_trails(right_traj)
    n_frames = max(len(left_traj), len(right_traj))
    frame_indices = list(range(n_frames)) + [n_frames - 1] * FINAL_FRAME_HOLD_TICKS

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.2, 6.4))
    try:

        def _update(frame_idx: int) -> None:
            l_idx = min(frame_idx, len(left_traj) - 1)
            r_idx = min(frame_idx, len(right_traj) - 1)
            l_entry = left_traj[l_idx]
            r_entry = right_traj[r_idx]
            render_frame(
                env=env,
                state=l_entry["state"],
                step=l_entry["step"],
                total_reward=l_entry["total_reward"],
                trail=left_trails[l_idx],
                title=left_title,
                ax=ax_left,
                action=l_entry["action"],
                outcome=_frame_outcome(l_entry),
            )
            render_frame(
                env=env,
                state=r_entry["state"],
                step=r_entry["step"],
                total_reward=r_entry["total_reward"],
                trail=right_trails[r_idx],
                title=right_title,
                ax=ax_right,
                action=r_entry["action"],
                outcome=_frame_outcome(r_entry),
            )
            fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.17, wspace=0.22)

        anim = FuncAnimation(
            fig,
            _update,
            frames=frame_indices,
            interval=max(1, round(1000 / fps)),
            repeat=False,
            cache_frame_data=False,
        )
        anim.save(str(save_path), writer=PillowWriter(fps=fps), dpi=dpi)
    finally:
        plt.close(fig)
    return save_path


def _draw_static_path_panel(
    ax: Axes,
    path: list[tuple[int, int]],
    panel_title: str,
    subtitle: str,
    path_color: str,
) -> None:
    """Draw a clean 6x6 board with an annotated path overlay for Case 3 comparison."""
    for row in range(N_ROWS):
        for col in range(N_COLS):
            cell = (row, col)
            if cell in WALLS:
                facecolor = COLOR_WALL
            elif cell in HAZARDS:
                facecolor = COLOR_HAZARD
            elif cell == GOAL_CELL:
                facecolor = COLOR_GOAL
            else:
                facecolor = COLOR_FLOOR
            ax.add_patch(
                Rectangle(
                    (col - 0.5, row - 0.5),
                    1.0,
                    1.0,
                    facecolor=facecolor,
                    edgecolor=COLOR_GRIDLINE,
                    linewidth=1.0,
                    zorder=1,
                )
            )
            if cell in HAZARDS:
                ax.text(col, row, "H", ha="center", va="center", color="#FFFFFF", fontsize=12, fontweight="bold", zorder=2)
            elif cell == GOAL_CELL:
                ax.text(col, row, "G", ha="center", va="center", color="#FFFFFF", fontsize=12, fontweight="bold", zorder=2)
            elif cell == (0, 0):
                ax.text(col - 0.36, row - 0.34, "S", ha="left", va="top", color=COLOR_START_TEXT, fontsize=9, fontweight="bold", zorder=2)

    for (c_row, c_col), bit in COINS.items():
        ax.add_patch(
            Circle(
                (c_col, c_row),
                radius=0.30,
                facecolor=COLOR_COIN,
                edgecolor="#B45309",
                linewidth=1.4,
                alpha=0.88,
                zorder=3,
            )
        )
        ax.text(
            c_col,
            c_row,
            f"C{bit + 1}",
            ha="center",
            va="center",
            color="#FFFFFF",
            fontsize=8.5,
            fontweight="bold",
            zorder=4,
        )

    # Plot path arrows step-by-step with slight jitter on repeated edges so return legs stay legible
    seen_edges: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for idx in range(len(path) - 1):
        src = path[idx]
        dst = path[idx + 1]
        undirected = (min(src, dst), max(src, dst))
        count = seen_edges.get(undirected, 0)
        seen_edges[undirected] = count + 1
        offset = 0.0 if count == 0 else 0.14
        sx, sy = src[1] + offset, src[0] - offset
        dx, dy = dst[1] + offset, dst[0] - offset
        ax.annotate(
            "",
            xy=(dx, dy),
            xytext=(sx, sy),
            arrowprops={
                "arrowstyle": "->",
                "color": path_color,
                "lw": 2.1,
                "shrinkA": 4,
                "shrinkB": 4,
                "alpha": 0.9,
            },
            zorder=5,
        )

    ax.set_xlim(-0.5, N_COLS - 0.5)
    ax.set_ylim(-0.5, N_ROWS - 0.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.set_xlabel("Col", fontsize=9)
    ax.set_ylabel("Row", fontsize=9)
    ax.tick_params(length=0, labelsize=8.5)
    ax.set_title(f"{panel_title}\n{subtitle}", fontsize=10, fontweight="bold", pad=8)


def _save_reward_detour_figure(
    dp_traj: list[dict[str, Any]],
    pg101_traj: list[dict[str, Any]],
    pg303_traj: list[dict[str, Any]],
    save_path: Path,
) -> Path:
    """Save side-by-side path comparison for Case 3 (variant_reward_shift)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5))
    try:
        panels = [
            (
                axes[0],
                [decode_state(e["state"])[:2] for e in dp_traj],
                "Frozen DP / TD (seed 42)",
                "18 steps | 3 coins (+0.60) | Return: +7.00",
                "#DC2626",
            ),
            (
                axes[1],
                [decode_state(e["state"])[:2] for e in pg101_traj],
                "Frozen REINFORCE (seed 101)",
                "18 steps | 2 coins (+0.40) | Return: +6.80",
                "#D97706",
            ),
            (
                axes[2],
                [decode_state(e["state"])[:2] for e in pg303_traj],
                "Short 2-Coin Route (PG seed 303)",
                "10 steps | 2 coins (+0.40) | Return: +8.40",
                "#059669",
            ),
        ]
        for ax, path, title, sub, color in panels:
            _draw_static_path_panel(ax, path, title, sub, color)

        legend_handles = [
            Patch(facecolor=COLOR_WALL, edgecolor=COLOR_GRIDLINE, label="Wall"),
            Patch(facecolor=COLOR_HAZARD, edgecolor=COLOR_GRIDLINE, label="Hazard (H)"),
            Patch(facecolor=COLOR_GOAL, edgecolor=COLOR_GRIDLINE, label="Goal (G)"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_COIN, markeredgecolor="#B45309", markersize=8, label="Coin (+0.2)"),
            Line2D([0], [0], color=COLOR_AGENT, lw=0, marker=r"$\rightarrow$", markersize=11, label="Policy Trajectory"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=5,
            frameon=False,
            fontsize=9.5,
            bbox_to_anchor=(0.5, 0.01),
        )
        fig.suptitle(
            "Failure Case 3 — Reward Shift (coin_reward: 3.0 -> 0.2): Frozen Coin Detours vs. Direct Path",
            fontsize=12,
            fontweight="bold",
            y=0.98,
        )
        fig.subplots_adjust(left=0.04, right=0.98, top=0.83, bottom=0.15, wspace=0.20)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return save_path


def main() -> None:
    """Verify all 3 failure cases against ``robustness_raw.csv`` and export figures."""
    raw_df = pd.read_csv(RAW_CSV_PATH)
    dp_42 = _load_frozen(ValueIterationAgent, "dp_seed42.npz")
    td_42 = _load_frozen(QLearningAgent, "td_seed42.npz")
    pg_42 = _load_frozen(ReinforceAgent, "pg_seed42.npz")
    pg_101 = _load_frozen(ReinforceAgent, "pg_seed101.npz")
    pg_303 = _load_frozen(ReinforceAgent, "pg_seed303.npz")

    # ------------------------------------------------------------------
    # Failure Case 1: Start-State Shift (seed=42, ep_idx=15, eval_seed=14215)
    # ------------------------------------------------------------------
    c1_eval_seed = 14215
    c1_env_seed = _derive_env_seed(c1_eval_seed)
    env_start = GridQuestEnv(ENV_PRESETS["variant_start_shift"])
    dp_c1 = rollout_trajectory(env_start, dp_42, seed=c1_env_seed, greedy=True)
    td_c1 = rollout_trajectory(env_start, td_42, seed=c1_env_seed, greedy=True)
    pg_c1 = rollout_trajectory(env_start, pg_42, seed=c1_env_seed, greedy=True)

    _verify_against_csv(raw_df, "dp", 42, "variant_start_shift", 15, dp_c1)
    _verify_against_csv(raw_df, "td", 42, "variant_start_shift", 15, td_c1)
    _verify_against_csv(raw_df, "pg", 42, "variant_start_shift", 15, pg_c1)

    s0 = td_c1[0]["state"]
    r0, c0, m0 = decode_state(s0)
    print(f"[Case 1 verified] eval_seed={c1_eval_seed} env_seed={c1_env_seed} start=({r0},{c0}) mask={m0:03b} state_id={s0}")
    print(f"  dp : steps={len(dp_c1)-1}, ret={dp_c1[-1]['total_reward']:.2f}, success={dp_c1[-1]['info']['success']}")
    print(f"  td : steps={len(td_c1)-1}, ret={td_c1[-1]['total_reward']:.2f}, success={td_c1[-1]['info']['success']}, Q[s0]={td_42.q_table[s0].tolist()}")
    print(f"  pg : steps={len(pg_c1)-1}, ret={pg_c1[-1]['total_reward']:.2f}, success={pg_c1[-1]['info']['success']}, theta[s0]={pg_42.theta[s0].tolist()}")

    gif1 = _save_side_by_side_gif(
        env=env_start,
        left_traj=dp_c1,
        right_traj=td_c1,
        left_title="DP (seed 42)",
        right_title="Q-Learning (seed 42)",
        save_path=FIGURES_DIR / "failure_case1_start_shift.gif",
        fps=5,
        dpi=90,
    )
    print(f"  Saved {gif1} ({gif1.stat().st_size / 1024:.1f} KB)")

    # ------------------------------------------------------------------
    # Failure Case 2: Slip Dynamics Shift (td seed=42, ep_idx=20, eval_seed=14220)
    # ------------------------------------------------------------------
    c2_eval_seed = 14220
    c2_env_seed = _derive_env_seed(c2_eval_seed)
    env_slip = GridQuestEnv(ENV_PRESETS["variant_slip_shift"])
    td_c2 = rollout_trajectory(env_slip, td_42, seed=c2_env_seed, greedy=True)
    _verify_against_csv(raw_df, "td", 42, "variant_slip_shift", 20, td_c2)

    _print_slip_trace("Case 2", c2_eval_seed, c2_env_seed, td_c2)

    gif2 = record_episode_gif(
        env=env_slip,
        agent=td_42,
        save_path=FIGURES_DIR / "failure_case2_slip_hazard.gif",
        seed=c2_env_seed,
        greedy=True,
        fps=4,
        title="Q-Learning Slip Shift (seed 42, ep 20)",
        dpi=100,
    )
    print(f"  Saved {gif2} ({gif2.stat().st_size / 1024:.1f} KB)")

    # Supplementary Case 2b: Mid-route slip from (3, 2) into H1=(2, 2) (ep_idx=39)
    c2b_eval_seed = 14239
    c2b_env_seed = _derive_env_seed(c2b_eval_seed)
    td_c2b = rollout_trajectory(env_slip, td_42, seed=c2b_env_seed, greedy=True)
    _verify_against_csv(raw_df, "td", 42, "variant_slip_shift", 39, td_c2b)
    _print_slip_trace("Case 2b", c2b_eval_seed, c2b_env_seed, td_c2b)
    pre_slip_state = td_c2b[-2]["state"]
    pr_b, pc_b, pm_b = decode_state(pre_slip_state)
    print(
        f"  Q({pr_b},{pc_b},mask={pm_b:03b}) [UP,RIGHT,DOWN,LEFT] = "
        f"{[round(float(v), 4) for v in td_42.q_table[pre_slip_state]]}"
    )

    png2b = _save_terminal_frame_png(
        env=env_slip,
        trajectory=td_c2b,
        title="Q-Learning Slip Shift (seed 42, ep 39)",
        save_path=FIGURES_DIR / "failure_td_slip_shift.png",
        dpi=150,
    )
    gif2b = record_episode_gif(
        env=env_slip,
        agent=td_42,
        save_path=FIGURES_DIR / "failure_td_slip_shift.gif",
        seed=c2b_env_seed,
        greedy=True,
        fps=4,
        title="Q-Learning Slip Shift (seed 42, ep 39)",
        dpi=100,
    )
    print(f"  Saved {png2b} ({png2b.stat().st_size / 1024:.1f} KB)")
    print(f"  Saved {gif2b} ({gif2b.stat().st_size / 1024:.1f} KB)")

    # ------------------------------------------------------------------
    # Failure Case 3: Reward Schedule Shift (ep_idx=0 across dp/td/pg)
    # ------------------------------------------------------------------
    env_rew = GridQuestEnv(ENV_PRESETS["variant_reward_shift"])
    dp_c3 = rollout_trajectory(env_rew, dp_42, seed=_derive_env_seed(14200), greedy=True)
    td_c3 = rollout_trajectory(env_rew, td_42, seed=_derive_env_seed(14200), greedy=True)
    pg42_c3 = rollout_trajectory(env_rew, pg_42, seed=_derive_env_seed(14200), greedy=True)
    pg101_c3 = rollout_trajectory(env_rew, pg_101, seed=_derive_env_seed(20100), greedy=True)
    pg303_c3 = rollout_trajectory(env_rew, pg_303, seed=_derive_env_seed(40300), greedy=True)

    _verify_against_csv(raw_df, "dp", 42, "variant_reward_shift", 0, dp_c3)
    _verify_against_csv(raw_df, "td", 42, "variant_reward_shift", 0, td_c3)
    _verify_against_csv(raw_df, "pg", 42, "variant_reward_shift", 0, pg42_c3)
    _verify_against_csv(raw_df, "pg", 101, "variant_reward_shift", 0, pg101_c3)
    _verify_against_csv(raw_df, "pg", 303, "variant_reward_shift", 0, pg303_c3)

    print("\n[Case 3 verified] variant_reward_shift ep_idx=0:")
    for label, tr in [
        ("dp_seed42", dp_c3),
        ("td_seed42", td_c3),
        ("pg_seed42", pg42_c3),
        ("pg_seed101", pg101_c3),
        ("pg_seed303", pg303_c3),
    ]:
        coins = int(tr[-1]["info"].get("coin_mask", 0)).bit_count()
        print(f"  {label:10s}: steps={len(tr)-1:2d}, coins={coins}, ret={tr[-1]['total_reward']:.2f}")

    fig3 = _save_reward_detour_figure(
        dp_traj=dp_c3,
        pg101_traj=pg101_c3,
        pg303_traj=pg303_c3,
        save_path=FIGURES_DIR / "failure_case3_reward_detour.png",
    )
    print(f"  Saved {fig3} ({fig3.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
