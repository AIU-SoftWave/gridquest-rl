"""Build the AIE322 GridQuest-RL Final Team Report PDF via WeasyPrint.

Single-command reproducible build from repository root::

    uvx --with weasyprint --with markdown python3 report/build_report.py

Reads ``report/GridQuest_RL_Final_Report.md``, auto-installs ``mathjax-full``
into ``~/.cache/gridquest-rl/mathjax`` if needed, renders all LaTeX equations to vector
SVGs, generates all 10 figures as 100%-scale vector SVGs at the exact 110.7 mm
body measure directly from committed data and checkpoints, and writes
``report/GridQuest_RL_Final_Report.pdf``.
"""

from __future__ import annotations

import argparse
import html
import io
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Design Register (visual-design-system: A4, 12-column grid, 3 IBM Plex families)
# ---------------------------------------------------------------------------
PAGE_WIDTH_MM = 210.0
PAGE_HEIGHT_MM = 297.0
MARGIN_TOP_MM = 22.0
MARGIN_OUTER_MM = 20.0
MARGIN_BOTTOM_MM = 22.0
MARGIN_INNER_MM = 22.0
LIVE_WIDTH_MM = 168.0  # 210 - 22 - 20
GRID_COLS = 12
GUTTER_MM = 4.0
BODY_MEASURE_MM = 110.7  # 8 columns + 7 gutters
MARGIN_COL_MM = 53.3  # 4 columns + 3 gutters (110.7 + 4 + 53.3 = 168.0)
BASELINE_PT = 15.0
MM_PER_INCH = 25.4
FIG_WIDTH_IN = BODY_MEASURE_MM / MM_PER_INCH  # 4.35827 in

PALETTE = {
    "paper": "#FFFFFF",
    "ink": "#14171C",
    "muted": "#555C66",
    "hairline": "#D5DAE0",
    "structure": "#1F3A5F",  # Deep Navy (11.48:1 on #FFFFFF)
    "signal": "#9E3A2B",  # Oxblood (6.76:1 on #FFFFFF)
    "pass": "#246A4F",  # Forest (6.26:1 on #FFFFFF)
    "data_grey": "#AEB4BC",
    "tint_structure": "#EEF2F7",
    "tint_signal": "#F8ECEA",
    "tint_pass": "#EAF3EF",
}

FONTS = {
    "display": "IBM Plex Sans",
    "reading": "IBM Plex Serif",
    "label": "IBM Plex Sans",
    "mono": "IBM Plex Mono",
}

SECTION_STANDFIRSTS = {
    1: "A compact 6×6 episodic gridworld isolates algorithmic behaviour across exact DP, TD, and PG without function-approximation confounds.",
    2: "A three-bit coin mask makes the 216 active states strictly Markov, while shared transition logic eliminates simulator–model drift.",
    3: "Value Iteration supplies the exact reference, Q-Learning uses optimistic initialization to find the 3-coin detour, and REINFORCE relies on a baseline.",
    4: "All three agents share one BaseAgent contract, disjoint held-out evaluation seeds, and baseline-only hyperparameter tuning.",
    5: "Value Iteration and Q-Learning both hit the 15.40 optimum on baseline, yet rankings flip on every unseen shift across 6,000 frozen rollouts.",
    6: "Tabular scaling, unvisited states, transition-risk blindness, and hard-coded reward weights motivate neural, risk-sensitive extensions.",
    7: "All deliverables map directly to 21 merged GitHub pull requests (#16–#36) verified across all five team members.",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO_ROOT / "report"
FONTS_DIR = REPORT_DIR / "assets" / "fonts"
SOURCE_MD = REPORT_DIR / "GridQuest_RL_Final_Report.md"
OUTPUT_PDF = REPORT_DIR / "GridQuest_RL_Final_Report.pdf"
CACHE_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "gridquest-rl"
SVG_TMP_DIR = CACHE_ROOT / "report_svgs"
MATHJAX_DIR = CACHE_ROOT / "mathjax"

FIGURE_SOURCES = {
    "fig1_gridworld_map.png": "src/gridquest/env/gridworld.py",
    "fig2_state_transition.png": "report/figures/fig2_state_transition.dot",
    "fig_learning_curves.png": "experiments/results/baseline_training_curves.json",
    "fig_dp_bellman_residuals.png": "experiments/results/baseline_training_curves.json",
    "fig_dp_value_heatmap_mask0.png": "experiments/checkpoints/dp_seed42.npz",
    "fig_robustness_return_ci.png": "experiments/results/robustness_summary.csv",
    "fig_robustness_success_ci.png": "experiments/results/robustness_summary.csv",
    "fig_robustness_delta_heatmap.png": "experiments/results/robustness_summary.csv",
    "failure_td_slip_shift.png": "experiments/checkpoints/td_seed42.npz (eval_seed=14239)",
    "failure_case3_reward_detour.png": "experiments/checkpoints/{dp_seed42,pg_seed101,pg_seed303}.npz",
}


def _wcag_luminance(rgb: tuple[float, float, float]) -> float:
    """Compute WCAG 2.1 relative luminance from 0..1 RGB components."""
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_lin(max(0.0, min(1.0, v))) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _wcag_ratio(rgb_a: tuple[float, float, float], rgb_b: tuple[float, float, float]) -> float:
    """Compute WCAG contrast ratio between two 0..1 RGB tuples."""
    la, lb = sorted((_wcag_luminance(rgb_a), _wcag_luminance(rgb_b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _hex_to_rgb(hex_str: str) -> tuple[float, float, float]:
    """Convert #RRGGBB hex string to 0..1 RGB tuple."""
    h = hex_str.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _pick_wcag_ink(bg_rgb: tuple[float, ...], min_ratio: float = 4.6) -> tuple[tuple[float, float, float], str]:
    """Pick #14171C or #FFFFFF text ink ensuring >= min_ratio WCAG contrast."""
    r, g, b = bg_rgb[:3]
    ink_rgb = _hex_to_rgb(PALETTE["ink"])
    wht_rgb = (1.0, 1.0, 1.0)
    r_ink = _wcag_ratio((r, g, b), ink_rgb)
    r_wht = _wcag_ratio((r, g, b), wht_rgb)
    if max(r_ink, r_wht) < min_ratio:
        # Nudge slightly away from the ~0.197 luminance crossover so contrast >= 4.6:1
        if r_ink >= r_wht:
            r, g, b = (min(1.0, c + 0.08) for c in (r, g, b))
        else:
            r, g, b = (max(0.0, c - 0.08) for c in (r, g, b))
        r_ink = _wcag_ratio((r, g, b), ink_rgb)
        r_wht = _wcag_ratio((r, g, b), wht_rgb)
    ink_hex = PALETTE["ink"] if r_ink >= r_wht else "#FFFFFF"
    return (r, g, b), ink_hex


def _configure_matplotlib() -> Any:
    """Configure Matplotlib with vendored IBM Plex fonts and crisp vector SVG output."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for ttf in sorted(FONTS_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))

    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "axes.prop_cycle": mpl.cycler(
                color=[PALETTE["structure"], PALETTE["data_grey"], PALETTE["signal"]]
            ),
            "font.family": "IBM Plex Sans",
            "font.sans-serif": ["IBM Plex Sans"],
            "font.monospace": ["IBM Plex Mono"],
            "font.size": 8.0,
            "axes.titlesize": 8.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["muted"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "axes.edgecolor": PALETTE["hairline"],
            "axes.linewidth": 0.75,
        }
    )
    return plt


def _save_svg(fig: Any, out_path: Path) -> None:
    """Save figure as an exact-dimension vector SVG with true pt font sizes."""
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg", dpi=400, bbox_inches=None, facecolor="none", edgecolor="none")
    plt.close(fig)
    svg_txt = out_path.read_text(encoding="utf-8")
    svg_txt = re.sub(r"font-size:\s*([0-9.]+)px", r"font-size: \1", svg_txt)
    svg_txt = svg_txt.replace("#000000", PALETTE["ink"])
    out_path.write_text(svg_txt, encoding="utf-8")


def _render_fig1_map(plt: Any, out_path: Path) -> None:
    """Render Figure 1: 6x6 GridQuest-RL map at exact 110.7 mm width."""
    from matplotlib.patches import Circle, Rectangle

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from gridquest.env import COINS, GOAL_CELL, HAZARDS, N_COLS, N_ROWS, START_CELL, WALLS

    fig_h = FIG_WIDTH_IN * 0.88
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, fig_h))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.14)

    hazard_labels = {(2, 2): "H1", (3, 4): "H2", (5, 4): "H3"}
    for r in range(N_ROWS):
        for c in range(N_COLS):
            cell = (r, c)
            if cell in WALLS:
                fc, tc, txt = "#333A45", "#FFFFFF", "#"
            elif cell in HAZARDS:
                fc, tc, txt = PALETTE["signal"], "#FFFFFF", hazard_labels[cell]
            elif cell == GOAL_CELL:
                fc, tc, txt = PALETTE["pass"], "#FFFFFF", "G"
            elif cell == START_CELL:
                fc, tc, txt = PALETTE["tint_structure"], PALETTE["structure"], "S"
            else:
                fc, tc, txt = "#F7F8FA", PALETTE["muted"], ""

            ax.add_patch(
                Rectangle(
                    (c - 0.5, r - 0.5),
                    1.0,
                    1.0,
                    facecolor=fc,
                    edgecolor=PALETTE["hairline"],
                    linewidth=0.8,
                )
            )
            if txt:
                ax.text(
                    c,
                    r,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=9.5,
                    fontweight="semibold",
                    color=tc,
                    family="IBM Plex Mono",
                )

    for (cr, cc), bit in COINS.items():
        ax.add_patch(
            Circle(
                (cc, cr),
                radius=0.33,
                facecolor="#E2A829",
                edgecolor="#8A5E08",
                linewidth=1.0,
                zorder=3,
            )
        )
        ax.text(
            cc,
            cr,
            f"C{bit + 1}",
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="semibold",
            color=PALETTE["ink"],  # >8:1 contrast on #E2A829
            family="IBM Plex Mono",
            zorder=4,
        )

    ax.set_xlim(-0.5, N_COLS - 0.5)
    ax.set_ylim(-0.5, N_ROWS - 0.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.set_xlabel("Column index (c)", fontsize=8.0, labelpad=4)
    ax.set_ylabel("Row index (r)", fontsize=8.0, labelpad=4)
    ax.tick_params(length=0, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)

    key_specs = [
        (0.08, PALETTE["tint_structure"], PALETTE["structure"], "S Start"),
        (0.24, "#333A45", PALETTE["hairline"], "# Wall"),
        (0.40, PALETTE["signal"], PALETTE["signal"], "H Hazard (−10)"),
        (0.63, "#E2A829", "#8A5E08", "C Coin (+3)"),
        (0.82, PALETTE["pass"], PALETTE["pass"], "G Goal (+10)"),
    ]
    for x0, fc, ec, text in key_specs:
        swatch = Rectangle(
            (x0, 0.022),
            0.020,
            0.022,
            transform=fig.transFigure,
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.6,
            clip_on=False,
        )
        fig.add_artist(swatch)
        fig.text(
            x0 + 0.027,
            0.032,
            text,
            fontsize=7.5,
            color=PALETTE["ink"],
            va="center",
            ha="left",
            family="IBM Plex Sans",
        )

    _save_svg(fig, out_path)


def _render_fig2_transition(plt: Any, out_path: Path) -> None:
    """Render Figure 2: Strict left-to-right state-transition slice around C3, (4,4), and Goal."""
    from matplotlib.patches import FancyBboxPatch

    fig_h = FIG_WIDTH_IN * 0.66
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, fig_h))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03)
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 72)
    ax.axis("off")

    def draw_node(cx: float, cy: float, w: float, h: float, title: str, sub: str, bg: str, border: str, tc: str) -> None:
        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.4,rounding_size=1.5",
            facecolor=bg,
            edgecolor=border,
            linewidth=0.9,
        )
        ax.add_patch(box)
        ax.text(cx, cy + 1.8, title, ha="center", va="center", fontsize=7.5, fontweight="semibold", color=tc, family="IBM Plex Mono")
        ax.text(cx, cy - 2.0, sub, ha="center", va="center", fontsize=7.5, color=tc, family="IBM Plex Sans")

    # Strict left-to-right main path at y=36; hazards cleanly separated at y=63 and y=9
    draw_node(11, 36, 20, 11, "(3,3) 010", "after C2", "#F7F8FA", PALETTE["structure"], PALETTE["ink"])
    draw_node(36, 36, 20, 11, "(4,3) 110", "gets C3", PALETTE["tint_structure"], PALETTE["structure"], PALETTE["ink"])
    draw_node(61, 36, 20, 11, "(4,4) 110", "bottleneck", PALETTE["tint_structure"], PALETTE["structure"], PALETTE["ink"])
    draw_node(86, 36, 20, 11, "(4,5) 110", "approach", "#F7F8FA", PALETTE["structure"], PALETTE["ink"])
    draw_node(98, 9, 21, 11, "G = (5,5)", "goal +9.8", PALETTE["tint_pass"], PALETTE["pass"], PALETTE["pass"])

    # Perpendicular hazards above and below (4,4)
    draw_node(61, 63, 22, 11, "H2 = (3,4)", "hazard −10.2", PALETTE["tint_signal"], PALETTE["signal"], PALETTE["signal"])
    draw_node(61, 9, 22, 11, "H3 = (5,4)", "hazard −10.2", PALETTE["tint_signal"], PALETTE["signal"], PALETTE["signal"])

    arrow_kw = {"arrowstyle": "-|>", "lw": 1.0, "mutation_scale": 8.5}
    # (3,3) -> (4,3)
    ax.annotate("", xy=(25.5, 36), xytext=(21.5, 36), arrowprops={**arrow_kw, "color": PALETTE["structure"]})
    ax.text(23.5, 43.2, "DOWN", ha="center", va="bottom", fontsize=7.5, fontweight="semibold", color=PALETTE["structure"])
    ax.text(23.5, 28.8, "1.0\n+2.8", ha="center", va="top", fontsize=7.5, color=PALETTE["muted"], family="IBM Plex Mono")

    # (4,3) -> (4,4)
    ax.annotate("", xy=(50.5, 36), xytext=(46.5, 36), arrowprops={**arrow_kw, "color": PALETTE["structure"]})
    ax.text(48.5, 43.2, "RIGHT", ha="center", va="bottom", fontsize=7.5, fontweight="semibold", color=PALETTE["structure"])
    ax.text(48.5, 28.8, "1.0\n−0.2", ha="center", va="top", fontsize=7.5, color=PALETTE["muted"], family="IBM Plex Mono")

    # (4,4) -> (4,5)
    ax.annotate("", xy=(75.5, 36), xytext=(71.5, 36), arrowprops={**arrow_kw, "color": PALETTE["structure"]})
    ax.text(73.5, 43.2, "RIGHT", ha="center", va="bottom", fontsize=7.5, fontweight="semibold", color=PALETTE["structure"])
    ax.text(73.5, 28.8, "1/.75\n−0.2", ha="center", va="top", fontsize=7.5, color=PALETTE["muted"], family="IBM Plex Mono")

    # (4,4) -> H2 (slip UP)
    ax.annotate("", xy=(61, 57.0), xytext=(61, 42.0), arrowprops={**arrow_kw, "color": PALETTE["signal"], "ls": "--"})
    ax.text(63.0, 50.0, "slip UP\np=0.125", ha="left", va="center", fontsize=7.5, color=PALETTE["signal"], family="IBM Plex Mono")

    # (4,4) -> H3 (slip DOWN)
    ax.annotate("", xy=(61, 15.0), xytext=(61, 30.0), arrowprops={**arrow_kw, "color": PALETTE["signal"], "ls": "--"})
    ax.text(63.0, 19.2, "slip DOWN\np=0.125", ha="left", va="center", fontsize=7.5, color=PALETTE["signal"], family="IBM Plex Mono")

    # (4,5) -> G (DOWN)
    ax.annotate("", xy=(94.0, 15.0), xytext=(88.0, 30.0), arrowprops={**arrow_kw, "color": PALETTE["pass"]})
    ax.text(92.0, 24.5, "DOWN\n1.0 / .75", ha="left", va="center", fontsize=7.5, color=PALETTE["pass"], family="IBM Plex Mono")

    _save_svg(fig, out_path)


def _render_fig3_learning_curves(plt: Any, out_path: Path) -> None:
    """Render Figure 3: 5-seed smoothed learning curves (one accent + grey, direct labels)."""
    import numpy as np

    data = json.loads((REPO_ROOT / "experiments/results/baseline_training_curves.json").read_text())
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.56))
    fig.subplots_adjust(left=0.12, right=0.77, top=0.92, bottom=0.18)

    smooth = 100
    kernel = np.ones(smooth) / smooth

    # One accent (Navy) + muted grey for context PG, dashed ink for DP optimum
    series_cfg = [
        ("td", "Q-Learning (TD)", PALETTE["structure"]),
        ("pg", "REINFORCE (PG)", "#6E7681"),
    ]
    for key, label, color in series_cfg:
        seeds_dict = data["agents"][key]["seeds"]
        rows = [np.convolve(np.asarray(s["convergence_curve"], dtype=float), kernel, mode="valid") for s in seeds_dict.values()]
        mat = np.vstack(rows)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        x = np.arange(smooth, smooth + mean.size)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=1.6)
        if key == "td":
            ax.annotate(
                f"{label}\n({mean[-1]:.2f})",
                xy=(x[-1], mean[-1]),
                xytext=(8, -17),
                textcoords="offset points",
                va="top",
                ha="left",
                fontsize=7.5,
                color=color,
                fontweight="semibold",
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7},
            )
        else:
            ax.annotate(
                f"{label}\n({mean[-1]:.2f})",
                xy=(x[-1], mean[-1]),
                xytext=(5, -2),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=7.5,
                color=PALETTE["ink"],
                fontweight="medium",
            )

    ax.axhline(15.40, color=PALETTE["ink"], linestyle="--", linewidth=1.1)
    ax.text(150, 15.9, "DP optimal = 15.40", fontsize=7.5, color=PALETTE["ink"], ha="left", va="bottom", family="IBM Plex Mono")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=PALETTE["hairline"], linewidth=0.5, alpha=0.7)
    ax.set_xlim(0, 10200)
    ax.set_ylim(-14, 18.5)
    ax.set_xlabel("Training episode", fontsize=8.0)
    ax.set_ylabel("Return (100-ep moving avg)", fontsize=8.0)
    ax.tick_params(labelsize=7.5)
    _save_svg(fig, out_path)


def _render_fig4_bellman_residuals(plt: Any, out_path: Path) -> None:
    """Render Figure 4: DP Bellman residual log-scale convergence curve."""
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter

    data = json.loads((REPO_ROOT / "experiments/results/baseline_training_curves.json").read_text())
    deltas = np.asarray(data["agents"]["dp"]["seeds"]["42"]["convergence_curve"], dtype=float)
    sweeps = np.arange(1, deltas.size + 1)

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.50))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.20)

    ax.plot(sweeps, np.clip(deltas, 1e-16, None), color=PALETTE["structure"], linewidth=1.6, marker="o", markersize=3.5)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"1e{int(round(np.log10(v)))}"))
    ax.axhline(1e-8, color=PALETTE["signal"], linestyle="--", linewidth=1.0)
    ax.text(1.2, 2.2e-8, "theta = 1e-8", fontsize=7.5, color=PALETTE["signal"], family="IBM Plex Mono", va="bottom")
    ax.annotate(
        "Sweep 20: 0.0",
        xy=(20, 1e-16),
        xytext=(13.5, 1e-12),
        ha="center",
        fontsize=7.5,
        color=PALETTE["structure"],
        family="IBM Plex Mono",
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["structure"], "lw": 0.9},
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=PALETTE["hairline"], linewidth=0.5, alpha=0.7)
    ax.set_xticks(range(2, 21, 2))
    ax.set_xlabel("Synchronous Bellman sweep (k)", fontsize=8.0)
    ax.set_ylabel("Max Bellman residual", fontsize=8.0)
    ax.tick_params(labelsize=7.5)
    _save_svg(fig, out_path)


def _render_fig5_value_heatmap(plt: Any, out_path: Path) -> None:
    """Render Figure 5: Optimal V*(r, c, mask=0) heatmap and greedy policy arrows (WCAG >= 4.6:1)."""
    import numpy as np
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from gridquest.env import (
        ACTION_DELTAS,
        COINS,
        GOAL_CELL,
        HAZARDS,
        N_COLS,
        N_ROWS,
        START_CELL,
        WALLS,
        encode_state,
    )

    ckpt = np.load(REPO_ROOT / "experiments/checkpoints/dp_seed42.npz")
    V = ckpt["V"]
    policy = ckpt["policy"]

    grid = np.full((N_ROWS, N_COLS), np.nan)
    for r in range(N_ROWS):
        for c in range(N_COLS):
            if (r, c) not in WALLS and (r, c) not in HAZARDS and (r, c) != GOAL_CELL:
                grid[r, c] = V[encode_state(r, c, 0)]

    cmap = LinearSegmentedColormap.from_list("navy_seq", ["#EEF2F7", "#9DB0C9", "#1F3A5F"])
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.86))
    fig.subplots_adjust(left=0.09, right=0.84, top=0.96, bottom=0.12)

    vmin, vmax = float(np.nanmin(grid)), float(np.nanmax(grid))
    norm = Normalize(vmin=vmin, vmax=vmax)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("V*(s)", fontsize=8.0, color=PALETTE["muted"])
    cbar.ax.tick_params(labelsize=7.5)

    for r in range(N_ROWS):
        for c in range(N_COLS):
            cell = (r, c)
            if cell in WALLS:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor="#333A45", edgecolor=PALETTE["hairline"], lw=0.6))
                ax.text(c, r, "#", ha="center", va="center", fontsize=8.5, color="#FFFFFF", family="IBM Plex Mono")
                continue
            if cell in HAZARDS or cell == GOAL_CELL:
                bg = PALETTE["tint_signal"] if cell in HAZARDS else PALETTE["tint_pass"]
                fg = PALETTE["signal"] if cell in HAZARDS else PALETTE["pass"]
                lbl = "H" if cell in HAZARDS else "G"
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=bg, edgecolor=PALETTE["hairline"], lw=0.6))
                ax.text(c, r, lbl, ha="center", va="center", fontsize=9.5, fontweight="semibold", color=fg, family="IBM Plex Mono")
                continue

            val = grid[r, c]
            norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
            fill_rgb, ink = _pick_wcag_ink(cmap(norm_v))
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=fill_rgb, edgecolor="#FFFFFF", lw=0.6))
            ax.text(c, r + 0.30, f"{val:.1f}", ha="center", va="center", fontsize=7.5, color=ink, family="IBM Plex Mono")
            if cell in COINS:
                ax.text(c - 0.32, r - 0.30, "C", ha="center", va="center", fontsize=7.5, fontweight="semibold", color=ink, family="IBM Plex Mono")
            if cell == START_CELL:
                ax.text(c + 0.32, r - 0.30, "S", ha="center", va="center", fontsize=7.5, fontweight="semibold", color=ink, family="IBM Plex Mono")
            a = int(np.argmax(policy[encode_state(r, c, 0)]))
            dr, dc = ACTION_DELTAS[a]
            ax.annotate(
                "",
                xy=(c + 0.25 * dc, r - 0.06 + 0.25 * dr),
                xytext=(c - 0.25 * dc, r - 0.06 - 0.25 * dr),
                arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.3, "mutation_scale": 8},
            )

    ax.set_xlim(-0.5, N_COLS - 0.5)
    ax.set_ylim(-0.5, N_ROWS - 0.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.set_xlabel("Column index (c)", fontsize=8.0)
    ax.set_ylabel("Row index (r)", fontsize=8.0)
    ax.tick_params(length=0, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    _save_svg(fig, out_path)


def _render_fig6_7_robustness_bars(plt: Any, out_path: Path, metric: str) -> None:
    """Render Figure 6 (mean return) or Figure 7 (success rate) with one accent + grey + direct labels."""
    import numpy as np
    import pandas as pd

    df = pd.read_csv(REPO_ROOT / "experiments/results/robustness_summary.csv")
    conditions = ["baseline", "variant_start_shift", "variant_slip_shift", "variant_reward_shift"]
    cond_labels = ["Baseline", "Start shift", "Slip shift", "Reward shift"]
    # One accent (Navy) + dark ink + neutral data grey (per core-colour.md)
    agents = [("dp", "DP", PALETTE["structure"]), ("td", "TD", PALETTE["data_grey"]), ("pg", "PG", PALETTE["ink"])]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.55))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.90, bottom=0.17)

    x = np.arange(len(conditions))
    width = 0.25

    for idx, (akey, alabel, color) in enumerate(agents):
        means, cis = [], []
        for cond in conditions:
            row = df[(df["condition"] == cond) & (df["agent"] == akey)].iloc[0]
            if metric == "return":
                means.append(float(row["mean_return"]))
                cis.append(float(row["ci95_return_halfwidth"]))
            else:
                means.append(float(row["mean_success_rate"]) * 100.0)
                cis.append(float(row["ci95_success_halfwidth"]) * 100.0)
        offset = (idx - 1) * width
        container = ax.bar(
            x + offset,
            means,
            width=width * 0.88,
            yerr=cis,
            capsize=2.5,
            color=color,
            error_kw={"ecolor": PALETTE["ink"], "elinewidth": 0.9, "capthick": 0.9},
            zorder=3,
        )
        # Ensure errorbar caplines use ink, never Matplotlib default #1F77B4
        if container.errorbar is not None:
            for cap in container.errorbar[1]:
                cap.set_color(PALETTE["ink"])
                cap.set_markeredgecolor(PALETTE["ink"])
                cap.set_markerfacecolor(PALETTE["ink"])
        # Direct series label on Baseline bars (first group) instead of an external legend
        top_y = means[0] + cis[0] + (0.6 if metric == "return" else 3.0)
        ax.text(
            x[0] + offset,
            top_y,
            alabel,
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="semibold",
            color=PALETTE["ink"],
            family="IBM Plex Mono",
        )

    ax.axhline(0, color=PALETTE["ink"], linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=PALETTE["hairline"], linewidth=0.5, alpha=0.7, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, fontsize=7.5)
    if metric == "return":
        ax.set_ylabel("Mean return (± 95% CI)", fontsize=8.0)
        ax.set_ylim(-8.5, 19.5)
    else:
        ax.set_ylabel("Goal success rate, % (± 95% CI)", fontsize=8.0)
        ax.set_ylim(0, 118)
    ax.tick_params(labelsize=7.5)
    _save_svg(fig, out_path)


def _render_fig8_delta_heatmap(plt: Any, out_path: Path) -> None:
    """Render Figure 8: Dual-panel robustness delta heatmap (WCAG >= 4.6:1 on every cell)."""
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    df = pd.read_csv(REPO_ROOT / "experiments/results/robustness_summary.csv")
    variants = ["variant_start_shift", "variant_slip_shift", "variant_reward_shift"]
    v_labels = ["Start shift", "Slip shift", "Reward shift"]
    agents = ["dp", "td", "pg"]
    a_labels = ["DP", "TD", "PG"]

    ret_mat = np.zeros((3, 3))
    suc_mat = np.zeros((3, 3))
    for i, cond in enumerate(variants):
        for j, akey in enumerate(agents):
            row = df[(df["condition"] == cond) & (df["agent"] == akey)].iloc[0]
            ret_mat[i, j] = float(row["delta_return_vs_baseline"])
            suc_mat[i, j] = float(row["delta_success_vs_baseline"]) * 100.0

    cmap = LinearSegmentedColormap.from_list("ox_navy", [PALETTE["signal"], "#F5F6F8", PALETTE["structure"]])
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.50), sharey=True)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.86, bottom=0.15, wspace=0.10)

    specs = [
        (axes[0], ret_mat, "Delta mean return", "{:+.2f}", 21.0),
        (axes[1], suc_mat, "Delta success (pp)", "{:+.1f}", 80.0),
    ]
    for ax, mat, title, fmt, bound in specs:
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
        for r in range(3):
            for c in range(3):
                val = mat[r, c]
                fill_rgb, ink = _pick_wcag_ink(cmap(norm(val)))
                ax.add_patch(
                    Rectangle(
                        (c - 0.5, r - 0.5),
                        1.0,
                        1.0,
                        facecolor=fill_rgb,
                        edgecolor="#FFFFFF",
                        linewidth=0.8,
                    )
                )
                ax.text(c, r, fmt.format(val), ha="center", va="center", fontsize=7.5, fontweight="medium", color=ink, family="IBM Plex Mono")
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(-0.5, 2.5)
        ax.invert_yaxis()
        ax.set_xticks(range(3))
        ax.set_xticklabels(a_labels, fontsize=7.5)
        ax.set_title(title, fontsize=8.0, fontweight="semibold", color=PALETTE["ink"], pad=6)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_color(PALETTE["hairline"])
            sp.set_linewidth(0.6)

    axes[0].set_yticks(range(3))
    axes[0].set_yticklabels(v_labels, fontsize=7.5)
    _save_svg(fig, out_path)


def _draw_compact_board(
    ax: Any,
    path: list[tuple[int, int]],
    path_color: str,
    title: str | None = None,
    subtitle: str | None = None,
    slip_mark: tuple[int, int] | None = None,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
) -> None:
    """Draw a clean 6x6 board with trajectory arrows for failure case figures."""
    from matplotlib.patches import Circle, Rectangle

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from gridquest.env import COINS, GOAL_CELL, HAZARDS, N_COLS, N_ROWS, START_CELL, WALLS

    for r in range(N_ROWS):
        for c in range(N_COLS):
            cell = (r, c)
            if cell in WALLS:
                fc, tc, lbl = "#333A45", "#FFFFFF", "#"
            elif cell in HAZARDS:
                fc, tc, lbl = PALETTE["tint_signal"], PALETTE["signal"], "H"
            elif cell == GOAL_CELL:
                fc, tc, lbl = PALETTE["tint_pass"], PALETTE["pass"], "G"
            elif cell == START_CELL:
                fc, tc, lbl = PALETTE["tint_structure"], PALETTE["structure"], "S"
            else:
                fc, tc, lbl = "#F7F8FA", PALETTE["muted"], ""
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=fc, edgecolor=PALETTE["hairline"], lw=0.6))
            if lbl:
                ax.text(c, r, lbl, ha="center", va="center", fontsize=7.5, fontweight="semibold", color=tc, family="IBM Plex Mono")

    for (cr, cc), bit in COINS.items():
        ax.add_patch(Circle((cc, cr), radius=0.28, facecolor="#E2A829", edgecolor="#8A5E08", lw=0.8, alpha=0.92, zorder=3))
        ax.text(cc, cr, f"C{bit + 1}", ha="center", va="center", fontsize=7.5, fontweight="semibold", color=PALETTE["ink"], family="IBM Plex Mono", zorder=4)

    seen_edges: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for idx in range(len(path) - 1):
        src, dst = path[idx], path[idx + 1]
        undir = (min(src, dst), max(src, dst))
        cnt = seen_edges.get(undir, 0)
        seen_edges[undir] = cnt + 1
        off = 0.0 if cnt == 0 else 0.13
        ax.annotate(
            "",
            xy=(dst[1] + off, dst[0] - off),
            xytext=(src[1] + off, src[0] - off),
            arrowprops={"arrowstyle": "-|>", "color": path_color, "lw": 1.1, "shrinkA": 5.5, "shrinkB": 5.5, "mutation_scale": 5.5, "alpha": 0.85},
            zorder=2,
        )

    if slip_mark is not None:
        sr, sc = slip_mark
        ax.scatter([sc], [sr], s=55, facecolors="none", edgecolors=PALETTE["signal"], linewidths=1.4, zorder=5)

    ax.set_xlim(-0.5, N_COLS - 0.5)
    ax.set_ylim(-0.5, N_ROWS - 0.5)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.tick_params(length=0, labelsize=7.5)
    if show_ylabel:
        ax.set_ylabel("Row", fontsize=7.5)
    if show_xlabel:
        ax.set_xlabel("Col", fontsize=7.5)
    if title:
        full_title = f"{title}\n{subtitle}" if subtitle else title
        ax.set_title(full_title, fontsize=7.5, fontweight="semibold", color=PALETTE["ink"], pad=5)
    for sp in ax.spines.values():
        sp.set_visible(False)


def _render_fig9_case2b(plt: Any, out_path: Path) -> None:
    """Render Figure 9: Case 2b mid-route slip into H1=(2,2) from verified rollout (no internal title)."""
    import numpy as np

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from gridquest.agents import QLearningAgent
    from gridquest.env import ENV_PRESETS, GridQuestEnv, decode_state
    from gridquest.viz.renderer import rollout_trajectory

    td42 = QLearningAgent()
    td42.load(REPO_ROOT / "experiments/checkpoints/td_seed42.npz")
    env_ss, _ = np.random.SeedSequence(14239).spawn(2)
    env_seed = int(env_ss.generate_state(1, dtype=np.uint32)[0])
    traj = rollout_trajectory(GridQuestEnv(ENV_PRESETS["variant_slip_shift"]), td42, seed=env_seed, greedy=True)
    path = [decode_state(e["state"])[:2] for e in traj]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.45))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.18)
    _draw_compact_board(
        ax,
        path=path,
        path_color=PALETTE["signal"],
        title=None,
        subtitle=None,
        slip_mark=(2, 2),
        show_ylabel=True,
    )
    ax.annotate(
        "Step 6 slip UP into H1 (−8.20)",
        xy=(2.0, 2.0),
        xytext=(3.2, 1.3),
        fontsize=7.5,
        color=PALETTE["signal"],
        fontweight="semibold",
        arrowprops={"arrowstyle": "-|>", "color": PALETTE["signal"], "lw": 1.0},
    )
    _save_svg(fig, out_path)


def _render_fig10_case3(plt: Any, out_path: Path) -> None:
    """Render Figure 10: Case 3 reward-shift 3-panel trajectory comparison."""
    import numpy as np

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from gridquest.agents import ReinforceAgent, ValueIterationAgent
    from gridquest.env import ENV_PRESETS, GridQuestEnv, decode_state
    from gridquest.viz.renderer import rollout_trajectory

    def env_seed(eval_s: int) -> int:
        ss, _ = np.random.SeedSequence(eval_s).spawn(2)
        return int(ss.generate_state(1, dtype=np.uint32)[0])

    dp42 = ValueIterationAgent()
    dp42.load(REPO_ROOT / "experiments/checkpoints/dp_seed42.npz")
    pg101 = ReinforceAgent()
    pg101.load(REPO_ROOT / "experiments/checkpoints/pg_seed101.npz")
    pg303 = ReinforceAgent()
    pg303.load(REPO_ROOT / "experiments/checkpoints/pg_seed303.npz")

    env_rew = GridQuestEnv(ENV_PRESETS["variant_reward_shift"])
    p_dp = [decode_state(e["state"])[:2] for e in rollout_trajectory(env_rew, dp42, seed=env_seed(14200), greedy=True)]
    p_pg101 = [decode_state(e["state"])[:2] for e in rollout_trajectory(env_rew, pg101, seed=env_seed(20100), greedy=True)]
    p_pg303 = [decode_state(e["state"])[:2] for e in rollout_trajectory(env_rew, pg303, seed=env_seed(40300), greedy=True)]

    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.34), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.77, bottom=0.11, wspace=0.13)

    panels = [
        (axes[0], p_dp, "#6E7681", "DP / TD (seed 42)", "18 steps | +7.00", True),
        (axes[1], p_pg101, "#6E7681", "PG (seed 101)", "18 steps | +6.80", False),
        (axes[2], p_pg303, PALETTE["structure"], "PG (seed 303)", "10 steps | +8.40", False),
    ]
    for ax, path, col, title, sub, ylab in panels:
        _draw_compact_board(
            ax, path=path, path_color=col, title=title, subtitle=sub, show_ylabel=ylab, show_xlabel=False
        )

    _save_svg(fig, out_path)


def render_all_svgs() -> None:
    """Generate all 10 vector figure SVGs at 110.7 mm width into SVG_TMP_DIR."""
    plt = _configure_matplotlib()
    CACHE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    SVG_TMP_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    _render_fig1_map(plt, SVG_TMP_DIR / "fig1_gridworld_map.svg")
    _render_fig2_transition(plt, SVG_TMP_DIR / "fig2_state_transition.svg")
    _render_fig3_learning_curves(plt, SVG_TMP_DIR / "fig_learning_curves.svg")
    _render_fig4_bellman_residuals(plt, SVG_TMP_DIR / "fig_dp_bellman_residuals.svg")
    _render_fig5_value_heatmap(plt, SVG_TMP_DIR / "fig_dp_value_heatmap_mask0.svg")
    _render_fig6_7_robustness_bars(plt, SVG_TMP_DIR / "fig_robustness_return_ci.svg", metric="return")
    _render_fig6_7_robustness_bars(plt, SVG_TMP_DIR / "fig_robustness_success_ci.svg", metric="success")
    _render_fig8_delta_heatmap(plt, SVG_TMP_DIR / "fig_robustness_delta_heatmap.svg")
    _render_fig9_case2b(plt, SVG_TMP_DIR / "failure_td_slip_shift.svg")
    _render_fig10_case3(plt, SVG_TMP_DIR / "failure_case3_reward_detour.svg")


def _ensure_svgs_built() -> None:
    """Ensure all 10 vector SVGs exist, delegating to active/repo virtualenv if needed."""
    try:
        import matplotlib  # noqa: F401
        import numpy  # noqa: F401
        import pandas  # noqa: F401

        render_all_svgs()
    except ImportError:
        candidates: list[Path] = []
        if venv_env := os.environ.get("VIRTUAL_ENV"):
            candidates.append(Path(venv_env) / "bin" / "python")
        candidates.append(REPO_ROOT / ".venv" / "bin" / "python")
        py_exec = next((str(p) for p in candidates if p.exists()), shutil.which("python3") or sys.executable)
        subprocess.run([py_exec, str(Path(__file__).resolve()), "--render-svgs-only"], check=True)


def _ensure_mathjax() -> None:
    """Install mathjax-full into MATHJAX_DIR (~/.cache/gridquest-rl/mathjax) if missing."""
    pkg_entry = MATHJAX_DIR / "node_modules" / "mathjax-full" / "js" / "mathjax.js"
    if pkg_entry.exists():
        return
    npm_bin = shutil.which("npm")
    if npm_bin is None:
        raise RuntimeError(
            f"MathJax not found at {pkg_entry} and 'npm' is not on PATH. "
            f"Install Node.js/npm or pre-install mathjax-full into {MATHJAX_DIR}."
        )
    CACHE_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    MATHJAX_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    subprocess.run(
        [npm_bin, "--prefix", str(MATHJAX_DIR), "install", "--no-save", "mathjax-full"],
        check=True,
    )


def _batch_render_math(math_items: list[tuple[str, bool]]) -> list[str]:
    """Convert a list of (latex, is_display) expressions to SVG strings via MathJax."""
    if not math_items:
        return []
    _ensure_mathjax()
    node_bin = shutil.which("node")
    if node_bin is None:
        raise RuntimeError("Node.js ('node') is required to render MathJax equations.")
    node_script = """
const fs = require('fs');
const {mathjax} = require('%s/node_modules/mathjax-full/js/mathjax.js');
const {TeX} = require('%s/node_modules/mathjax-full/js/input/tex.js');
const {SVG} = require('%s/node_modules/mathjax-full/js/output/svg.js');
const {liteAdaptor} = require('%s/node_modules/mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = require('%s/node_modules/mathjax-full/js/handlers/html.js');
const {AllPackages} = require('%s/node_modules/mathjax-full/js/input/tex/AllPackages.js');
const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const tex = new TeX({packages: AllPackages});
const svg = new SVG({fontCache: 'none'});
const doc = mathjax.document('', {InputJax: tex, OutputJax: svg});
const items = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = items.map(([expr, display]) => adaptor.innerHTML(doc.convert(expr, {display})));
process.stdout.write(JSON.stringify(out));
""" % ((str(MATHJAX_DIR),) * 6)
    proc = subprocess.run(
        [node_bin, "-e", node_script],
        input=json.dumps(math_items),
        text=True,
        capture_output=True,
        check=True,
    )
    svgs: list[str] = json.loads(proc.stdout)
    # Replace currentColor / #000000 with PALETTE["ink"] (#14171C)
    return [s.replace("currentColor", PALETTE["ink"]).replace("#000000", PALETTE["ink"]) for s in svgs]


def _extract_and_render_math(md_text: str) -> tuple[str, dict[str, str]]:
    """Replace display $$...$$ and inline $...$ blocks with unique placeholders."""
    tokens: list[tuple[str, str, bool]] = []
    code_blocks: list[str] = []

    def _hide_code(m: re.Match[str]) -> str:
        idx = len(code_blocks)
        code_blocks.append(m.group(0))
        return f"@@CODEBLOCK_{idx}@@"

    protected = re.sub(r"```.*?```", _hide_code, md_text, flags=re.S)
    inline_codes: list[str] = []

    def _hide_inline_code(m: re.Match[str]) -> str:
        idx = len(inline_codes)
        inline_codes.append(m.group(0))
        return f"@@INLINECODE_{idx}@@"

    protected = re.sub(r"`[^`]+`", _hide_inline_code, protected)

    def _sub_display(m: re.Match[str]) -> str:
        key = f"@@MATHDISP_{len(tokens)}@@"
        tokens.append((key, m.group(1).strip(), True))
        return f"\n\n{key}\n\n"

    protected = re.sub(r"\$\$(.*?)\$\$", _sub_display, protected, flags=re.S)

    def _sub_inline(m: re.Match[str]) -> str:
        key = f"@@MATHINL_{len(tokens)}@@"
        tokens.append((key, m.group(1).strip(), False))
        return key

    protected = re.sub(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", _sub_inline, protected)

    for idx, ic in enumerate(inline_codes):
        protected = protected.replace(f"@@INLINECODE_{idx}@@", ic)
    for idx, cb in enumerate(code_blocks):
        protected = protected.replace(f"@@CODEBLOCK_{idx}@@", cb)

    svgs = _batch_render_math([(expr, disp) for _, expr, disp in tokens])
    eq_counter = 0
    replacements: dict[str, str] = {}
    for (key, _, is_disp), svg_str in zip(tokens, svgs, strict=True):
        if is_disp:
            eq_counter += 1
            replacements[key] = (
                f'<div class="eq-row">'
                f'<div class="eq-body">{svg_str}</div>'
                f'<div class="eq-num">({eq_counter})</div>'
                f"</div>"
            )
        else:
            replacements[key] = f'<span class="math-inline">{svg_str}</span>'
    return protected, replacements


def _format_figure_blocks(html_str: str) -> str:
    """Turn <p><img ...></p> + <p><strong>Figure N:</strong> ...</p> into figure blocks."""
    pattern = re.compile(
        r'<p><img\s+alt="[^"]*"\s+src="figures/([^"]+)"\s*/?></p>\s*'
        r"<p><strong>(Figure \d+):</strong>\s*(.*?)</p>",
        flags=re.S,
    )

    def _repl(m: re.Match[str]) -> str:
        png_name, fig_label, caption_html = m.group(1), m.group(2), m.group(3).strip()
        svg_name = Path(png_name).with_suffix(".svg").name
        svg_path = SVG_TMP_DIR / svg_name
        svg_markup = svg_path.read_text(encoding="utf-8")
        svg_markup = re.sub(r"<\?xml.*?\?>\s*", "", svg_markup, flags=re.S)
        svg_markup = re.sub(r"<!DOCTYPE.*?>\s*", "", svg_markup, flags=re.S)
        prefix = re.sub(r"[^a-zA-Z0-9]", "_", fig_label.lower()) + "_"
        svg_markup = re.sub(r'\bid="([^"]+)"', rf'id="{prefix}\1"', svg_markup)
        svg_markup = re.sub(r'xlink:href="#([^"]+)"', rf'xlink:href="#{prefix}\1"', svg_markup)
        svg_markup = re.sub(r"url\(#([^)]+)\)", rf"url(#{prefix}\1)", svg_markup)
        source_file = FIGURE_SOURCES.get(png_name, "experiments/results/")
        src_line = "" if "Source:" in caption_html else f'<div class="fig-source">Source: <code>{html.escape(source_file)}</code></div>'
        return (
            f'<figure class="report-fig">'
            f'<div class="fig-canvas">{svg_markup}</div>'
            f"<figcaption>"
            f'<div class="cap-num">{fig_label}</div>'
            f'<div class="cap-text">{caption_html}{src_line}</div>'
            f"</figcaption>"
            f"</figure>"
        )

    return pattern.sub(_repl, html_str)


def _compact_table8(tbl_inner: str) -> str:
    """Condense Table 8 into 6 columns within 110.7 mm without losing any metric."""
    rows = re.findall(r"<tr>(.*?)</tr>", tbl_inner, flags=re.S)
    out_rows = [
        "<thead><tr>"
        + "<th>Agent</th><th>Budget</th><th>Seed Return</th>"
        + "<th>All-Ep Return</th><th>Coins / Steps</th><th>Time (s)</th>"
        + "</tr></thead><tbody>"
    ]
    for r_html in rows[1:]:
        cells = [re.sub(r"</?t[hd][^>]*>", "", c).strip() for c in re.findall(r"<t[hd][^>]*>.*?</t[hd]>", r_html, flags=re.S)]
        if len(cells) < 11:
            continue
        agent, _, budget, _, r_seed, r_all, _, _, coins, steps, ttime = cells[:11]
        out_rows.append(
            f"<tr><td>{agent}</td><td>{budget}</td><td>{r_seed}</td>"
            f"<td>{r_all}</td><td>{coins} / {steps}</td><td>{ttime}</td></tr>"
        )
    out_rows.append("</tbody>")
    return "".join(out_rows)


def _compact_table10(tbl_inner: str) -> str:
    """Condense Table 10 into 6 columns grouped by condition inside 110.7 mm."""
    rows = re.findall(r"<tr>(.*?)</tr>", tbl_inner, flags=re.S)
    cond_labels = {
        "<code>baseline</code>": "Baseline (S=(0,0), slip=0.0, coin=3.0)",
        "<code>variant_start_shift</code>": "Start Shift (random_valid over 27 cells)",
        "<code>variant_slip_shift</code>": "Slip Shift (slip_prob = 0.25)",
        "<code>variant_reward_shift</code>": "Reward Shift (coin_reward = 0.2)",
    }
    out_rows = [
        "<thead><tr>"
        + "<th>Agent</th><th>Return ± CI (Δ)</th><th>Success ± CI (Δ pp)</th>"
        + "<th>Hazard</th><th>Coins / Steps</th><th>Rank</th>"
        + "</tr></thead><tbody>"
    ]
    current_cond = None
    for r_html in rows[1:]:
        cells = [re.sub(r"</?t[hd][^>]*>", "", c).strip() for c in re.findall(r"<t[hd][^>]*>.*?</t[hd]>", r_html, flags=re.S)]
        if len(cells) < 10:
            continue
        cond, agent, ret, d_ret, suc, d_suc, haz, coins, steps, rank = cells[:10]
        if cond != current_cond:
            current_cond = cond
            lbl = cond_labels.get(cond, cond)
            out_rows.append(f'<tr class="group-row"><td colspan="6">{lbl}</td></tr>')
        out_rows.append(
            f"<tr><td>{agent}</td>"
            f"<td>{ret} ({d_ret})</td>"
            f"<td>{suc} ({d_suc})</td>"
            f"<td>{haz}</td>"
            f"<td>{coins} / {steps}</td>"
            f"<td>{rank}</td></tr>"
        )
    out_rows.append("</tbody>")
    return "".join(out_rows)


def _compact_table11(tbl_inner: str) -> str:
    """Condense Table 11 into 4 clean columns inside 110.7 mm with clean delimiter wrapping."""
    rows = re.findall(r"<tr>(.*?)</tr>", tbl_inner, flags=re.S)
    out_rows = [
        "<thead><tr>"
        + "<th>Member &amp; Role</th><th>Merged PRs</th><th>Code &amp; Tests</th><th>Figures &amp; Report</th>"
        + "</tr></thead><tbody>"
    ]
    for r_html in rows[1:]:
        cells = [re.sub(r"</?t[hd][^>]*>", "", c).strip() for c in re.findall(r"<t[hd][^>]*>.*?</t[hd]>", r_html, flags=re.S)]
        if len(cells) < 5:
            continue
        member, role, prs, code_col, art_col = cells[:5]
        member_fmt = member
        role_fmt = role
        out_rows.append(
            f"<tr><td>{member_fmt}<br/><span class='muted-role'>{role_fmt}</span></td>"
            f"<td>{prs}</td><td>{code_col}</td><td>{art_col}</td></tr>"
        )
    out_rows.append("</tbody>")
    return "".join(out_rows)


def _drop_table_cols(tbl_inner: str, drop_cols: set[int]) -> str:
    """Drop redundant constant columns from a markdown HTML table."""
    def _filter_row(row_match: re.Match[str]) -> str:
        row_html = row_match.group(0)
        cells = re.findall(r"<t[hd][^>]*>.*?</t[hd]>", row_html, flags=re.S)
        kept = [c for i, c in enumerate(cells) if i not in drop_cols]
        return f"<tr>{''.join(kept)}</tr>"

    return re.sub(r"<tr>.*?</tr>", _filter_row, tbl_inner, flags=re.S)


def _format_tables(html_str: str) -> str:
    """Attach Table N margin labels above tables and keep all tables inside 110.7 mm."""
    pattern = re.compile(
        r"<p><strong>(Table \d+):</strong>\s*(.*?)</p>\s*<table>(.*?)</table>",
        flags=re.S,
    )

    def _repl(m: re.Match[str]) -> str:
        tbl_label, cap_html, tbl_inner = m.group(1), m.group(2).strip(), m.group(3)
        tbl_num = int(tbl_label.split()[1])

        if tbl_num == 6:
            cap_html = (
                "All 12 Q-Learning sweep configurations reach the <code>15.40 ± 0.00</code> global "
                "optimum (<code>1.00</code> success, <code>18.0</code> steps), with <code>alpha = 0.20, "
                "epsilon_decay = 0.9985</code> maximizing late-training return (<code>13.77</code>). "
                "Source: <code>experiments/sweep_td_results.csv</code>."
            )
            tbl_inner = _drop_table_cols(tbl_inner, {3, 4, 5})
        elif tbl_num == 8:
            cap_html = (
                "Value Iteration and Q-Learning both reach the exact <code>15.40</code> three-coin optimum "
                "across all 500 held-out baseline episodes (<code>gamma = 0.99</code>, <code>100.0% ± 0.0%</code> "
                "success, <code>0.0%</code> hazard across all agents), while REINFORCE settles on two-coin routes "
                "(<code>13.44 ± 0.61</code>). Source: <code>experiments/results/baseline_summary.csv</code>."
            )
            tbl_inner = _compact_table8(tbl_inner)
        elif tbl_num == 10:
            tbl_inner = _compact_table10(tbl_inner)
        elif tbl_num == 11:
            tbl_inner = _compact_table11(tbl_inner)

        colgroup = ""
        if tbl_num == 8:
            colgroup = (
                '<colgroup><col style="width:9%"><col style="width:17%"><col style="width:19%">'
                '<col style="width:19%"><col style="width:16%"><col style="width:20%"></colgroup>'
            )
        elif tbl_num == 10:
            colgroup = (
                '<colgroup><col style="width:9%"><col style="width:24%"><col style="width:25%">'
                '<col style="width:11%"><col style="width:16%"><col style="width:15%"></colgroup>'
            )
        elif tbl_num == 11:
            colgroup = (
                '<colgroup><col style="width:25%"><col style="width:16%"><col style="width:29%">'
                '<col style="width:30%"></colgroup>'
            )

        if tbl_num in (10, 11):
            tbl_inner = re.sub(
                r"<code>(.*?)</code>",
                lambda cm: "<code>"
                + cm.group(1).replace("/", "/<wbr>").replace(",", ",<wbr>").replace("_", "_<wbr>")
                + "</code>",
                tbl_inner,
                flags=re.S,
            )
        if tbl_num == 11:
            tbl_inner = tbl_inner.replace("@Abdullrahmanalkady-cmd", "@Abdullrahman-<br>alkady-cmd")

        return (
            f'<div class="table-block">'
            f'<div class="table-cap">'
            f'<div class="cap-num">{tbl_label}</div>'
            f'<div class="cap-text">{cap_html}</div>'
            f"</div>"
            f'<table class="data-table tbl-{tbl_num}">{colgroup}{tbl_inner}</table>'
            f"</div>"
        )

    return pattern.sub(_repl, html_str)


def _split_sections_and_toc(body_html: str) -> tuple[str, str, str]:
    """Extract Abstract, build TOC HTML, and wrap each <h2> section with standfirsts."""
    body_html = re.sub(r"<hr\s*/?>", "", body_html)

    abs_match = re.search(r"<h2>Abstract</h2>\s*<p>(.*?)</p>", body_html, flags=re.S)
    abstract_text = abs_match.group(1) if abs_match else ""
    if abs_match:
        body_html = body_html[: abs_match.start()] + body_html[abs_match.end() :]

    body_html = re.sub(r"<h1>.*?</h1>\s*<p><strong>Course:</strong>.*?</p>", "", body_html, count=1, flags=re.S)

    parts = re.split(r"(<h2>.*?</h2>)", body_html, flags=re.S)
    toc_entries: list[tuple[str, str, str]] = []
    sections_html: list[str] = []
    sec_idx = 0
    i = 1
    while i < len(parts):
        h2_tag = parts[i]
        content = parts[i + 1] if i + 1 < len(parts) else ""
        i += 2
        sec_idx += 1
        title_text = html.unescape(re.sub(r"<[^>]+>", "", h2_tag).strip())
        clean_title = re.sub(r"^\d+\.\s*", "", title_text)
        sec_id = f"sec-{sec_idx}"
        num_str = f"{sec_idx:02d}"
        standfirst = SECTION_STANDFIRSTS.get(sec_idx, "")
        sf_html = f'<p class="sec-standfirst">{html.escape(standfirst)}</p>' if standfirst else ""
        toc_entries.append((sec_id, num_str, clean_title))
        sections_html.append(
            f'<section class="report-section" id="{sec_id}">'
            f'<div class="sec-head">'
            f'<h2 data-section="{html.escape(clean_title.upper())}">{html.escape(clean_title)}</h2>'
            f'<div class="sec-num">{num_str}</div>'
            f"</div>"
            f'<div class="sec-rule"></div>'
            f"{sf_html}"
            f"{content}"
            f"</section>"
        )

    toc_rows = "\n".join(
        f'<div class="toc-row">'
        f'<span class="toc-num">{num}</span>'
        f'<a class="toc-title" href="#{sid}">{html.escape(title)}</a>'
        f'<a class="toc-page" href="#{sid}"></a>'
        f"</div>"
        for sid, num, title in toc_entries
    )
    return abstract_text, toc_rows, "\n".join(sections_html)


def _build_css() -> str:
    """Return full print CSS strictly parameterized by the design register."""
    return f"""
@font-face {{
  font-family: "IBM Plex Sans";
  src: url("assets/fonts/IBMPlexSans-Regular.ttf") format("truetype");
  font-weight: 400; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Sans";
  src: url("assets/fonts/IBMPlexSans-Medium.ttf") format("truetype");
  font-weight: 500; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Sans";
  src: url("assets/fonts/IBMPlexSans-SemiBold.ttf") format("truetype");
  font-weight: 600; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Serif";
  src: url("assets/fonts/IBMPlexSerif-Regular.ttf") format("truetype");
  font-weight: 400; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Serif";
  src: url("assets/fonts/IBMPlexSerif-Italic.ttf") format("truetype");
  font-weight: 400; font-style: italic;
}}
@font-face {{
  font-family: "IBM Plex Serif";
  src: url("assets/fonts/IBMPlexSerif-Medium.ttf") format("truetype");
  font-weight: 500; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Serif";
  src: url("assets/fonts/IBMPlexSerif-SemiBold.ttf") format("truetype");
  font-weight: 600; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Mono";
  src: url("assets/fonts/IBMPlexMono-Regular.ttf") format("truetype");
  font-weight: 400; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Mono";
  src: url("assets/fonts/IBMPlexMono-Medium.ttf") format("truetype");
  font-weight: 500; font-style: normal;
}}
@font-face {{
  font-family: "IBM Plex Mono";
  src: url("assets/fonts/IBMPlexMono-SemiBold.ttf") format("truetype");
  font-weight: 600; font-style: normal;
}}

@page {{
  size: A4;
  margin: {MARGIN_TOP_MM}mm {MARGIN_OUTER_MM}mm {MARGIN_BOTTOM_MM}mm {MARGIN_INNER_MM}mm;
  @top-right {{
    content: string(section-title, first-except);
    font-family: "{FONTS['label']}";
    font-weight: 500;
    font-size: 7.5pt;
    letter-spacing: 0.06em;
    color: {PALETTE['muted']};
    vertical-align: bottom;
    padding-bottom: 4mm;
  }}
  @bottom-right {{
    content: counter(page);
    font-family: "{FONTS['mono']}";
    font-weight: 500;
    font-size: 7.5pt;
    color: {PALETTE['muted']};
    vertical-align: top;
    padding-top: 4mm;
  }}
}}
@page :first {{
  margin: {MARGIN_TOP_MM}mm {MARGIN_OUTER_MM}mm {MARGIN_BOTTOM_MM}mm {MARGIN_INNER_MM}mm;
  @top-right {{ content: none; }}
  @bottom-right {{ content: none; }}
}}
@page frontmatter {{
  @top-right {{ content: none; }}
}}

* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: "{FONTS['reading']}";
  font-weight: 400;
  font-size: 9.8pt;
  line-height: 14.8pt;
  color: {PALETTE['ink']};
  background: {PALETTE['paper']};
  text-align: left;
  hyphens: manual;
  orphans: 3;
  widows: 3;
}}
.nowrap {{ white-space: nowrap; }}

/* Cover */
.cover-page {{
  page-break-after: always;
  position: relative;
  height: 253mm;
  width: {BODY_MEASURE_MM}mm;
}}
.cover-kicker {{
  font-family: "{FONTS['label']}";
  font-weight: 500;
  font-size: 8pt;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: {PALETTE['structure']};
  margin-bottom: 4mm;
}}
.cover-title {{
  font-family: "{FONTS['display']}";
  font-weight: 600;
  font-size: 44pt;
  line-height: 46pt;
  letter-spacing: -0.015em;
  color: {PALETTE['ink']};
  margin: 0 0 3.5mm 0;
}}
.cover-sub {{
  font-family: "{FONTS['display']}";
  font-weight: 400;
  font-size: 14pt;
  line-height: 19pt;
  color: {PALETTE['structure']};
  margin: 0 0 5.5mm 0;
}}
.cover-rule {{
  width: {BODY_MEASURE_MM}mm;
  height: 0.5pt;
  background: {PALETTE['structure']};
  margin-bottom: 16mm;
}}
.cover-finding-num {{
  font-family: "{FONTS['mono']}";
  font-weight: 500;
  font-size: 64pt;
  line-height: 66pt;
  color: {PALETTE['structure']};
  margin: 0 0 3mm 0;
}}
.cover-finding-text {{
  font-family: "{FONTS['reading']}";
  font-size: 11.5pt;
  line-height: 16.5pt;
  color: {PALETTE['ink']};
  margin: 0 0 18mm 0;
}}
.cover-meta {{
  display: flex;
  justify-content: space-between;
  gap: 8mm;
  width: {BODY_MEASURE_MM}mm;
  font-family: "{FONTS['label']}";
  font-size: 8.5pt;
  line-height: 12.5pt;
  color: {PALETTE['muted']};
  padding-top: 2mm;
}}
.cover-meta strong {{
  display: block;
  color: {PALETTE['ink']};
  font-weight: 600;
  margin-bottom: 1mm;
}}
.cover-footer {{
  position: absolute;
  bottom: 0;
  left: 0;
  width: {BODY_MEASURE_MM}mm;
  font-family: "{FONTS['mono']}";
  font-size: 8pt;
  color: {PALETTE['muted']};
}}

/* Front matter: Abstract + Contents */
.front-matter {{
  page: frontmatter;
  page-break-after: always;
  width: {BODY_MEASURE_MM}mm;
}}
.front-label {{
  font-family: "{FONTS['label']}";
  font-weight: 500;
  font-size: 8pt;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: {PALETTE['structure']};
  margin: 0 0 2.5mm 0;
}}
.standfirst {{
  font-family: "{FONTS['reading']}";
  font-size: 11.5pt;
  line-height: 17pt;
  color: {PALETTE['ink']};
  margin: 0 0 10mm 0;
}}
.toc-block {{
  border-top: 0.75pt solid {PALETTE['ink']};
  padding-top: 3mm;
}}
.toc-row {{
  display: flex;
  align-items: baseline;
  padding: 2mm 0;
  border-bottom: 0.4pt solid {PALETTE['hairline']};
  font-family: "{FONTS['label']}";
  font-size: 9.5pt;
  line-height: 13pt;
}}
.toc-num {{
  font-family: "{FONTS['mono']}";
  font-weight: 500;
  font-size: 8.5pt;
  color: {PALETTE['structure']};
  width: 9mm;
  flex-shrink: 0;
}}
.toc-title {{
  color: {PALETTE['ink']};
  text-decoration: none;
  flex: 1;
}}
.toc-page {{
  font-family: "{FONTS['mono']}";
  font-weight: 500;
  font-size: 8.5pt;
  color: {PALETTE['muted']};
  text-decoration: none;
  margin-left: 4mm;
}}
.toc-page::after {{
  content: target-counter(attr(href), page);
}}

/* Sections */
.report-section {{
  break-before: page;
}}
.sec-head {{
  position: relative;
  width: {LIVE_WIDTH_MM}mm;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
}}
.sec-head h2 {{
  width: {BODY_MEASURE_MM}mm;
  margin: 0;
  font-family: "{FONTS['display']}";
  font-weight: 600;
  font-size: 20pt;
  line-height: 23pt;
  color: {PALETTE['ink']};
  string-set: section-title attr(data-section);
  break-after: avoid;
}}
.sec-num {{
  width: {MARGIN_COL_MM}mm;
  font-family: "{FONTS['mono']}";
  font-weight: 500;
  font-size: 28pt;
  line-height: 28pt;
  color: {PALETTE['structure']};
  text-align: left;
  padding-left: {GUTTER_MM}mm;
}}
.sec-rule {{
  width: {BODY_MEASURE_MM}mm;
  height: 0.5pt;
  background: {PALETTE['structure']};
  margin: 2.5mm 0 4.5mm 0;
}}
.sec-standfirst {{
  width: {BODY_MEASURE_MM}mm;
  font-family: "{FONTS['reading']}";
  font-size: 11.5pt;
  line-height: 16.5pt;
  color: {PALETTE['muted']};
  margin: 0 0 5mm 0;
}}

/* Body measure container rules */
.report-section > p,
.report-section > ul,
.report-section > ol,
.report-section > h3,
.report-section > h4,
.report-section > pre {{
  width: {BODY_MEASURE_MM}mm;
}}
h3 {{
  font-family: "{FONTS['display']}";
  font-weight: 500;
  font-size: 12.5pt;
  line-height: 16pt;
  color: {PALETTE['ink']};
  margin: 6.5mm 0 2.5mm 0;
  break-after: avoid;
}}
h4 {{
  font-family: "{FONTS['label']}";
  font-weight: 600;
  font-size: 10pt;
  line-height: 14pt;
  color: {PALETTE['ink']};
  margin: 5mm 0 1.8mm 0;
  break-after: avoid;
}}
p {{
  margin: 0 0 3.3mm 0;
}}
ul, ol {{
  margin: 0 0 4mm 0;
  padding-left: 5.5mm;
}}
li {{
  margin-bottom: 1.8mm;
}}
li > ul, li > ol {{
  margin-top: 1.5mm;
  margin-bottom: 1.5mm;
  list-style-type: "–  ";
}}
a {{
  color: {PALETTE['structure']};
  text-decoration: underline;
  text-decoration-thickness: 0.5pt;
}}
code {{
  font-family: "{FONTS['mono']}";
  font-size: 8.8pt;
  color: {PALETTE['ink']};
}}
pre {{
  font-family: "{FONTS['mono']}";
  font-size: 7.5pt;
  line-height: 9.8pt;
  background: {PALETTE['tint_structure']};
  padding: 2.5mm 3mm;
  margin: 3mm 0 4.5mm 0;
  white-space: pre-wrap;
  overflow-wrap: break-word;
}}
.data-table em, figcaption em, .table-cap em, code {{
  font-style: normal;
}}
pre code {{
  font-size: 7.5pt;
}}

/* Display & Inline Math */
.eq-row {{
  width: {LIVE_WIDTH_MM}mm;
  display: flex;
  align-items: center;
  margin: 4mm 0;
  break-inside: avoid;
}}
.eq-body {{
  width: {BODY_MEASURE_MM}mm;
  text-align: center;
  font-size: 9.8pt;
}}
.eq-body svg {{
  max-width: {BODY_MEASURE_MM}mm;
  color: {PALETTE['ink']};
}}
.eq-num {{
  width: {MARGIN_COL_MM}mm;
  padding-left: {GUTTER_MM}mm;
  font-family: "{FONTS['mono']}";
  font-weight: 500;
  font-size: 8pt;
  color: {PALETTE['muted']};
}}
.math-inline {{
  font-size: 0.94em;
}}
.math-inline svg {{
  color: {PALETTE['ink']};
}}

/* Figures */
.report-fig {{
  width: {LIVE_WIDTH_MM}mm;
  margin: 4.5mm 0 3.8mm 0;
  break-inside: avoid;
}}
.fig-canvas {{
  width: {BODY_MEASURE_MM}mm;
}}
.fig-canvas svg {{
  width: {BODY_MEASURE_MM}mm;
  height: auto;
  display: block;
}}
.report-fig figcaption {{
  width: {LIVE_WIDTH_MM}mm;
  display: flex;
  flex-direction: row-reverse;
  justify-content: flex-end;
  align-items: flex-start;
  margin-top: 2.2mm;
}}
.cap-num {{
  width: {MARGIN_COL_MM}mm;
  padding-left: {GUTTER_MM}mm;
  font-family: "{FONTS['mono']}";
  font-weight: 500;
  font-size: 8pt;
  line-height: 11pt;
  color: {PALETTE['structure']};
  flex-shrink: 0;
}}
.cap-text {{
  width: {BODY_MEASURE_MM}mm;
  font-family: "{FONTS['label']}";
  font-weight: 400;
  font-size: 8pt;
  line-height: 11pt;
  color: {PALETTE['muted']};
}}
.fig-source {{
  font-size: 7.5pt;
  line-height: 10pt;
  color: {PALETTE['muted']};
  margin-top: 0.8mm;
}}
.fig-source code {{
  font-size: 7.5pt;
  color: {PALETTE['muted']};
}}

/* Tables (strictly within 110.7 mm body measure, <= 6 columns) */
.table-block {{
  width: {LIVE_WIDTH_MM}mm;
  margin: 6mm 0 4.5mm 0;
  break-inside: auto;
}}
.table-cap {{
  width: {LIVE_WIDTH_MM}mm;
  display: flex;
  flex-direction: row-reverse;
  justify-content: flex-end;
  align-items: flex-start;
  margin-bottom: 2mm;
  break-after: avoid;
}}
.data-table {{
  width: {BODY_MEASURE_MM}mm;
  border-collapse: collapse;
  font-family: "{FONTS['label']}";
  font-size: 7.8pt;
  line-height: 10.5pt;
}}
.data-table.tbl-8,
.data-table.tbl-10,
.data-table.tbl-11 {{
  table-layout: fixed;
  width: {BODY_MEASURE_MM}mm;
  font-size: 7.5pt;
  line-height: 10pt;
}}
.data-table thead {{
  display: table-header-group;
}}
.data-table tr {{
  break-inside: avoid;
}}
.data-table th {{
  font-family: "{FONTS['label']}";
  font-weight: 600;
  font-size: 7.5pt;
  line-height: 9.8pt;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: {PALETTE['ink']};
  border-top: 0.75pt solid {PALETTE['ink']};
  border-bottom: 0.75pt solid {PALETTE['ink']};
  padding: 2pt 3pt;
  text-align: left;
  vertical-align: bottom;
  overflow-wrap: normal;
  word-break: normal;
}}
.data-table td {{
  border-bottom: 0.4pt solid {PALETTE['hairline']};
  padding: 2pt 3pt;
  vertical-align: top;
  color: {PALETTE['ink']};
}}
.data-table tr.group-row td {{
  font-weight: 600;
  color: {PALETTE['structure']};
  background: {PALETTE['tint_structure']};
  padding-top: 3pt;
  padding-bottom: 2pt;
}}
.data-table.tbl-11 td {{
  padding: 1.6pt 2.8pt;
  line-height: 9.4pt;
}}
.data-table td code {{
  font-family: "{FONTS['mono']}";
  font-size: 7.5pt;
  font-variant-numeric: tabular-nums;
}}
.muted-role {{
  font-size: 7.5pt;
  color: {PALETTE['muted']};
}}
"""


def build_pdf() -> None:
    """Compile GridQuest_RL_Final_Report.md + vector SVGs into the final PDF."""
    import markdown
    import weasyprint

    _ensure_svgs_built()

    md_raw = SOURCE_MD.read_text(encoding="utf-8")
    md_with_placeholders, math_map = _extract_and_render_math(md_raw)
    body_html = markdown.markdown(md_with_placeholders, extensions=["tables", "fenced_code"])
    for key, val in math_map.items():
        body_html = body_html.replace(f"<p>{key}</p>", val).replace(key, val)

    body_html = _format_figure_blocks(body_html)
    body_html = _format_tables(body_html)
    abstract_text, toc_rows, sections_html = _split_sections_and_toc(body_html)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>GridQuest-RL: Comparative Evaluation and Zero-Retraining Robustness</title>
<meta name="author" content="AIU-SoftWave Team (AIE322)" />
<meta name="description" content="Comparative evaluation of Value Iteration, Q-Learning, and Softmax REINFORCE on GridQuest-RL." />
<style>{_build_css()}</style>
</head>
<body>
  <section class="cover-page">
    <div class="cover-kicker">AIE322 · Reinforcement Learning · Alamein International University</div>
    <h1 class="cover-title">GridQuest-RL</h1>
    <div class="cover-sub">Three RL Families Under Zero-Retraining Shifts</div>
    <div class="cover-rule"></div>
    <div class="cover-finding-num">15.40</div>
    <p class="cover-finding-text">Exact 18-step three-coin baseline return reached by both Value Iteration and optimistically initialized Q-Learning across all five seeds—yet rankings invert on every unseen single-factor shift across 6,000 held-out episodes.</p>
    <div class="cover-meta">
      <div><strong>Authors (GitHub Handles)</strong><span class="nowrap">@AbooSalh</span> · <span class="nowrap">@yomnaElmenawy</span><br/><span class="nowrap">@Abdullrahmanalkady-cmd</span><br/><span class="nowrap">@Mostafa-abozead</span> · <span class="nowrap">@Omaral-Mukhtar</span></div>
      <div><strong>Benchmark Scope</strong>216 active MDP states (γ = 0.99)<br/>5 seeds × 100 episodes × 4 conditions<br/>Submission Date: 15 Dec 2026</div>
    </div>
    <div class="cover-footer">github.com/AIU-SoftWave/gridquest-rl · 15 Dec 2026</div>
  </section>

  <section class="front-matter">
    <div class="front-label">Abstract</div>
    <p class="standfirst">{abstract_text}</p>
    <div class="front-label">Contents</div>
    <div class="toc-block">{toc_rows}</div>
  </section>

  {sections_html}
</body>
</html>
"""

    tmp_html = SVG_TMP_DIR / "report.html"
    tmp_html.write_text(full_html, encoding="utf-8")

    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    wp_logger = logging.getLogger("weasyprint")
    wp_logger.addHandler(handler)
    wp_logger.setLevel(logging.WARNING)

    doc = weasyprint.HTML(filename=str(tmp_html), base_url=str(REPORT_DIR)).render()
    doc.write_pdf(str(OUTPUT_PDF))

    warnings_text = log_stream.getvalue().strip()
    if warnings_text:
        print("WEASYPRINT WARNINGS:\n" + warnings_text, file=sys.stderr)
    print(f"Built {OUTPUT_PDF} ({len(doc.pages)} pages, {OUTPUT_PDF.stat().st_size // 1024} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GridQuest-RL Final Report PDF.")
    parser.add_argument("--render-svgs-only", action="store_true", help="Only render vector SVGs to user cache.")
    args = parser.parse_args()
    if args.render_svgs_only:
        render_all_svgs()
    else:
        build_pdf()


if __name__ == "__main__":
    main()
