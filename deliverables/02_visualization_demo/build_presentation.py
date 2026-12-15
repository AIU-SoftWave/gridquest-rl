"""Build the 10-slide 16:9 widescreen presentation PDF for GridQuest-RL (Issue #15).

Reproducible headless execution from repository root::

    MPLBACKEND=Agg python report/presentation/build_presentation.py

Uses the vendored static IBM Plex fonts in ``report/assets/fonts/``, embeds the
high-resolution analytical PNGs from ``report/figures/``, extracts multi-frame
storyboards (Start -> Midpoint -> Outcome) directly from the animated GIF demos
so static PDF viewers show trajectory progression clearly, and writes
``report/presentation/GridQuest_RL_Presentation.pdf``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = REPO_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"
FONTS_DIR = REPORT_DIR / "assets" / "fonts"
DEFAULT_OUTPUT_PDF = Path(__file__).resolve().parent / "GridQuest_RL_Presentation.pdf"

SLIDE_W = 13.333
SLIDE_H = 7.5
TOTAL_SLIDES = 10

COLORS = {
    "bg": "#FFFFFF",
    "surface": "#F8FAFC",
    "surface_alt": "#EEF2F7",
    "ink": "#14171C",
    "muted": "#475569",
    "border": "#CBD5E1",
    "navy": "#1F3A5F",
    "dp": "#257de0",  # Matches src/gridquest/viz/plots.py AGENT_COLORS
    "td": "#f47230",
    "pg": "#00b894",
    "danger": "#9E3A2B",
    "danger_bg": "#FDF2F2",
    "pass": "#246A4F",
    "pass_bg": "#ECFDF5",
}


def _configure_fonts() -> None:
    """Register vendored IBM Plex fonts and configure Matplotlib defaults."""
    for ttf in sorted(FONTS_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(ttf))
    mpl.rcParams.update(
        {
            "font.family": "IBM Plex Sans",
            "font.sans-serif": ["IBM Plex Sans"],
            "font.monospace": ["IBM Plex Mono"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "text.color": COLORS["ink"],
            "figure.facecolor": COLORS["bg"],
        }
    )


def _new_slide(
    slide_num: int,
    kicker: str,
    title: str,
    speaker: str,
) -> tuple[Figure, Any]:
    """Create a 16:9 canvas with consistent header bar, title, and footer."""
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), facecolor=COLORS["bg"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Top accent stripe
    ax.add_patch(Rectangle((0.0, 0.985), 1.0, 0.015, facecolor=COLORS["navy"], edgecolor="none"))

    # Kicker & speaker pill
    ax.text(
        0.04,
        0.945,
        kicker.upper(),
        fontsize=9.5,
        fontweight="semibold",
        color=COLORS["navy"],
        va="center",
    )
    pill_w = 0.31 if len(speaker) > 28 else 0.23
    pill_x = 0.96 - pill_w
    pill = FancyBboxPatch(
        (pill_x, 0.922),
        pill_w,
        0.044,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=COLORS["surface_alt"],
        edgecolor=COLORS["border"],
        linewidth=0.8,
    )
    ax.add_patch(pill)
    ax.text(
        pill_x + pill_w / 2.0,
        0.944,
        speaker,
        fontsize=8.6 if len(speaker) > 28 else 9.0,
        fontweight="medium",
        color=COLORS["navy"],
        ha="center",
        va="center",
        family="IBM Plex Mono",
    )

    # Slide title & divider
    ax.text(0.04, 0.888, title, fontsize=20.0, fontweight="semibold", color=COLORS["ink"], va="center")
    ax.add_patch(Rectangle((0.04, 0.848), 0.92, 0.0025, facecolor=COLORS["border"], edgecolor="none"))

    # Footer
    ax.add_patch(Rectangle((0.04, 0.055), 0.92, 0.0015, facecolor=COLORS["border"], edgecolor="none"))
    ax.text(
        0.04,
        0.028,
        "GridQuest-RL  |  AIE322 Reinforcement Learning  |  Alamein International University",
        fontsize=8.5,
        color=COLORS["muted"],
        va="center",
    )
    ax.text(
        0.96,
        0.028,
        f"Slide {slide_num:02d} / {TOTAL_SLIDES:02d}",
        fontsize=8.5,
        fontweight="medium",
        color=COLORS["navy"],
        ha="right",
        va="center",
        family="IBM Plex Mono",
    )
    return fig, ax


def _draw_card(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = COLORS["surface"],
    edgecolor: str = COLORS["border"],
    accent_color: str | None = None,
) -> None:
    """Draw a rounded container card with an optional left accent stripe."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.9,
    )
    ax.add_patch(box)
    if accent_color is not None:
        ax.add_patch(Rectangle((x, y + 0.004), 0.006, h - 0.008, facecolor=accent_color, edgecolor="none"))


def _draw_bullets(
    ax: Any,
    items: list[str],
    x: float,
    y_top: float,
    step_y: float = 0.072,
    fontsize: float = 12.0,
) -> None:
    """Draw concise bullet points with consistent spacing."""
    for idx, line in enumerate(items):
        yy = y_top - idx * step_y
        ax.text(x, yy, "•", fontsize=fontsize + 2, fontweight="semibold", color=COLORS["navy"], va="top")
        ax.text(x + 0.018, yy, line, fontsize=fontsize, color=COLORS["ink"], va="top", linespacing=1.3)


def _embed_image(
    fig: Figure,
    img_arr: np.ndarray,
    rect: list[float],
    caption: str | None = None,
    border_color: str = COLORS["border"],
) -> None:
    """Place an image array inside normalized figure bounds ``[x, y, w, h]``."""
    img_ax = fig.add_axes(rect)
    img_ax.imshow(img_arr)
    img_ax.set_xticks([])
    img_ax.set_yticks([])
    for spine in img_ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(0.8)
    if caption:
        img_ax.set_xlabel(caption, fontsize=8.5, color=COLORS["muted"], labelpad=3)


def _load_png(filename: str) -> np.ndarray:
    """Load a PNG figure from ``report/figures/`` as an RGB array."""
    path = FIGURES_DIR / filename
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _extract_gif_frames(filename: str, frame_indices: list[int]) -> list[np.ndarray]:
    """Extract specific RGB frames from an animated GIF in ``report/figures/``."""
    path = FIGURES_DIR / filename
    frames: list[np.ndarray] = []
    with Image.open(path) as im:
        total = getattr(im, "n_frames", 1)
        for raw_idx in frame_indices:
            clamped = max(0, min(total - 1, raw_idx if raw_idx >= 0 else total + raw_idx))
            im.seek(clamped)
            frames.append(np.asarray(im.convert("RGB")))
    return frames


def _draw_table(
    ax: Any,
    headers: list[str],
    rows: list[list[str]],
    col_xs: list[float],
    y_top: float,
    row_h: float = 0.048,
    fontsize: float = 9.5,
    table_w: float = 0.50,
    highlight_rows: set[int] | None = None,
) -> None:
    """Draw a clean horizontal-rule table on normalized slide coordinates."""
    x0 = col_xs[0]
    ax.add_patch(Rectangle((x0, y_top - row_h), table_w, row_h, facecolor=COLORS["navy"], edgecolor="none"))
    for cx, head in zip(col_xs, headers, strict=True):
        ax.text(cx + 0.006, y_top - row_h * 0.52, head, fontsize=fontsize, fontweight="semibold", color="#FFFFFF", va="center")

    hi = highlight_rows or set()
    for r_idx, row in enumerate(rows):
        ry = y_top - (r_idx + 2) * row_h
        bg = COLORS["pass_bg"] if r_idx in hi else (COLORS["surface"] if r_idx % 2 == 1 else "#FFFFFF")
        ax.add_patch(Rectangle((x0, ry), table_w, row_h, facecolor=bg, edgecolor=COLORS["border"], linewidth=0.5))
        weight = "semibold" if r_idx in hi else "normal"
        for cx, cell in zip(col_xs, row, strict=True):
            ax.text(cx + 0.006, ry + row_h * 0.5, cell, fontsize=fontsize, fontweight=weight, color=COLORS["ink"], va="center")


def _build_slide_1() -> Figure:
    """Slide 1: Cover — Title, Team Roster & Project Objective."""
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), facecolor=COLORS["bg"])
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Left navy banner
    ax.add_patch(Rectangle((0.0, 0.0), 0.36, 1.0, facecolor=COLORS["navy"], edgecolor="none"))
    ax.text(0.04, 0.88, "AIE322 · REINFORCEMENT LEARNING", fontsize=10.0, fontweight="semibold", color="#93C5FD")
    ax.text(0.04, 0.835, "Alamein International University", fontsize=9.5, color="#CBD5E1")
    ax.text(0.04, 0.68, "GridQuest-RL", fontsize=34.0, fontweight="semibold", color="#FFFFFF")
    ax.text(
        0.04,
        0.54,
        "Comparing DP, TD, and\nPolicy Gradient on a\nMulti-Coin Gridworld",
        fontsize=15.0,
        color="#E2E8F0",
        linespacing=1.35,
    )
    ax.add_patch(Rectangle((0.04, 0.48), 0.24, 0.003, facecolor="#60A5FA", edgecolor="none"))
    ax.text(
        0.04,
        0.41,
        "Zero-retraining frozen-policy\nbenchmark under $\\gamma = 0.99$",
        fontsize=11.0,
        color="#BFDBFE",
        linespacing=1.4,
    )
    ax.text(0.04, 0.06, "github.com/AIU-SoftWave/gridquest-rl\n15 Dec 2026  |  Speaker: @AbooSalh", fontsize=8.8, color="#94A3B8", family="IBM Plex Mono")

    # Right hero KPI tiles
    kpis = [
        ("216", "Active MDP States\n($\\gamma = 0.99$, 3-bit mask)", COLORS["dp"]),
        ("15.40", "Exact 18-Step Optimum\n(DP & Q-Learning)", COLORS["td"]),
        ("6,000", "Frozen-Policy Episodes\n(60/60 freeze guards)", COLORS["pg"]),
        ("3 / 3", "Shifted Variants With\nAgent Rank Inversions", COLORS["danger"]),
    ]
    for i, (num, desc, accent) in enumerate(kpis):
        col, row = i % 2, i // 2
        kx = 0.40 + col * 0.285
        ky = 0.67 - row * 0.205
        _draw_card(ax, kx, ky, 0.265, 0.175, facecolor=COLORS["surface"], accent_color=accent)
        ax.text(kx + 0.022, ky + 0.115, num, fontsize=24.0, fontweight="semibold", color=accent, family="IBM Plex Mono")
        ax.text(kx + 0.022, ky + 0.042, desc, fontsize=9.8, color=COLORS["muted"], linespacing=1.3)

    # Team roster card
    _draw_card(ax, 0.40, 0.08, 0.55, 0.35, facecolor=COLORS["surface_alt"])
    ax.text(0.42, 0.388, "TEAM ROSTER & PRESENTATION ROTATION", fontsize=10.5, fontweight="semibold", color=COLORS["navy"])
    roster = [
        ("@AbooSalh", "Env Architect & Lead", "Slides 1–2, 10"),
        ("@yomnaElmenawy", "DP & Analytical Plots", "Slides 3, 8"),
        ("@Abdullrahmanalkady-cmd", "TD Control & Tuning", "Slides 4, 8"),
        ("@Mostafa-abozead", "Policy Gradient & Stability", "Slides 5, 9"),
        ("@Omaral-Mukhtar", "Eval, Renderer & Bonus", "Slides 6–7"),
    ]
    for idx, (handle, role, slides) in enumerate(roster):
        ry = 0.335 - idx * 0.052
        ax.text(0.42, ry, handle, fontsize=10.0, fontweight="semibold", color=COLORS["ink"], family="IBM Plex Mono")
        ax.text(0.67, ry, role, fontsize=9.8, color=COLORS["muted"])
        ax.text(0.93, ry, slides, fontsize=9.2, color=COLORS["navy"], ha="right", family="IBM Plex Mono")
    return fig


def _build_slide_2() -> Figure:
    """Slide 2: 6x6 Map, MDP Tuple & Bitmask State Encoding."""
    fig, ax = _new_slide(2, "MDP Specification", "6×6 GridQuest-RL Map, MDP Tuple & Bitmask Encoding", "@AbooSalh · 1.0m")

    _draw_bullets(
        ax,
        [
            "MDP $(S,A,P,R,\\gamma=0.99)$, 4 actions, max 60 steps.",
            "State ((r*6+c)<<3)|mask: 288 encoded, 216 active.",
            "3-bit coin mask ($2^3=8$) preserves Markov rewards.",
        ],
        x=0.04,
        y_top=0.80,
        step_y=0.075,
        fontsize=11.5,
    )

    _draw_card(ax, 0.04, 0.365, 0.36, 0.215, facecolor=COLORS["surface_alt"], accent_color=COLORS["navy"])
    ax.text(0.06, 0.548, "REWARD & DYNAMICS CONTRACT", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.06,
        0.512,
        "Step: −0.2   |   First coin: +3.0 (+0.2 shift)\n"
        "Goal G=(5,5): +10.0   |   Hazards H1–H3: −10.0\n"
        "Shared helper: _resolve_deterministic_move()\n"
        "Zero drift between step() & transition model",
        fontsize=9.0,
        color=COLORS["ink"],
        va="top",
        linespacing=1.42,
        family="IBM Plex Mono",
    )

    _draw_card(ax, 0.04, 0.11, 0.36, 0.22, facecolor=COLORS["surface"], accent_color=COLORS["dp"])
    ax.text(0.06, 0.295, "STATE SPACE PARTITION (288 INDICES)", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.06,
        0.245,
        "• 27 walkable cells × 8 masks = 216 active\n"
        "• 4 terminal cells (G, H1–H3) × 8 = 32 terminal\n"
        "• 5 wall cells × 8 = 40 unreachable\n"
        "• Baseline optimum: 18 steps, +15.40 return",
        fontsize=9.6,
        color=COLORS["ink"],
        va="top",
        linespacing=1.45,
    )

    _embed_image(fig, _load_png("fig1_gridworld_map.png"), [0.43, 0.14, 0.26, 0.67], "Fig 1: 6×6 Baseline Map")
    _embed_image(fig, _load_png("fig2_state_transition.png"), [0.71, 0.14, 0.25, 0.67], "Fig 2: Bottleneck (4,4) Slip Transitions")
    return fig


def _build_slide_3() -> Figure:
    """Slide 3: Dynamic Programming — Value Iteration."""
    fig, ax = _new_slide(3, "Algorithm 1 · Model-Based DP", "Dynamic Programming: Exact Value Iteration Oracle", "@yomnaElmenawy · 1.0m")

    _draw_bullets(
        ax,
        [
            "Synchronous Bellman optimality backups over 216 states.",
            "Converges in 20 sweeps ($\\theta=10^{-8}$, 0.018 s).",
            "Exact $V^*_{0.99}(s_0)=13.570462$ (18-step 3-coin path, +15.40).",
        ],
        x=0.04,
        y_top=0.80,
        step_y=0.072,
        fontsize=11.5,
    )

    _draw_card(ax, 0.04, 0.43, 0.37, 0.145, facecolor=COLORS["surface_alt"], accent_color=COLORS["dp"])
    ax.text(0.06, 0.54, "BELLMAN OPTIMALITY BACKUP", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.06,
        0.475,
        r"$V_{k+1}(s) = \max_a \sum_i p_i [ r_i + \gamma(1 - d_i) V_k(s'_i) ]$",
        fontsize=10.0,
        color=COLORS["ink"],
    )

    _draw_card(ax, 0.04, 0.12, 0.37, 0.27, facecolor=COLORS["surface"], accent_color=COLORS["pass"])
    ax.text(0.06, 0.355, "ANALYTICAL CROSS-CHECKS", fontsize=9.5, fontweight="semibold", color=COLORS["pass"])
    ax.text(
        0.06,
        0.305,
        "$\\gamma = 0.99$ (project lock):\n"
        "  • 18 steps (C2 → C3 → C1 → G)\n"
        "  • $R_{\\mathrm{total}} = +15.40$,  $V^*(s_0) = 13.570462$\n\n"
        "$\\gamma = 0.95$ (discounting flip check):\n"
        "  • 10 steps (C2 → C3 → G, skips C1)\n"
        "  • $R_{\\mathrm{total}} = +14.00$,  $V^*(s_0) = 9.610218$",
        fontsize=9.4,
        color=COLORS["ink"],
        va="top",
        linespacing=1.4,
    )

    _embed_image(fig, _load_png("fig_dp_bellman_residuals.png"), [0.44, 0.48, 0.52, 0.34], "Fig 4: Log Bellman Residuals (Sweep 20 = 0.0)")
    _embed_image(fig, _load_png("fig_dp_value_heatmap_mask0.png"), [0.54, 0.10, 0.32, 0.34], "Fig 5: Converged V*(r, c, mask=0) & Policy")
    return fig


def _build_slide_4() -> Figure:
    """Slide 4: Temporal-Difference — Tabular Q-Learning."""
    fig, ax = _new_slide(4, "Algorithm 2 · Off-Policy TD", "Temporal-Difference: Optimistic Tabular Q-Learning", "@Abdullrahmanalkady-cmd · 1.0m")

    _draw_bullets(
        ax,
        [
            "Off-policy TD(0) with optimistic $Q_0=15.0$ initialization.",
            "$\\epsilon$-greedy 1.0→0.05 (decay 0.9985), $\\alpha=0.20$, 5,000 eps.",
            "All 5 seeds hit 15.40±0.00 (18 steps, 3.253 s).",
        ],
        x=0.04,
        y_top=0.80,
        step_y=0.072,
        fontsize=11.5,
    )

    _draw_card(ax, 0.04, 0.36, 0.42, 0.21, facecolor=COLORS["surface_alt"], accent_color=COLORS["td"])
    ax.text(0.06, 0.535, "TD(0) UPDATE & TERMINATION RULE", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.06,
        0.485,
        "$y_t = r_{t+1} + \\gamma (1 - \\mathbf{1}_{\\mathrm{term}}) \\max_{a'} Q(s_{t+1}, a')$\n"
        "$Q(s_t, a_t) \\leftarrow Q(s_t, a_t) + \\alpha (y_t - Q(s_t, a_t))$\n\n"
        "• terminated=True (G/H): bootstrap = 0\n"
        "• truncated=True (step 60): bootstrap kept",
        fontsize=9.4,
        color=COLORS["ink"],
        va="top",
        linespacing=1.45,
    )

    _draw_card(ax, 0.04, 0.12, 0.42, 0.20, facecolor=COLORS["surface"], accent_color=COLORS["pass"])
    ax.text(0.06, 0.285, "WHY $Q_0 = 15.0$ MATTERS", fontsize=9.5, fontweight="semibold", color=COLORS["pass"])
    ax.text(
        0.06,
        0.238,
        "Escapes the 10-step 2-coin local optimum (14.00)\n"
        "by driving systematic exploration of the 8-step\n"
        "detour to C1=(0,4) across every training seed.",
        fontsize=10.2,
        color=COLORS["ink"],
        va="top",
        linespacing=1.4,
    )

    # Right side: Hyperparameter sweep table
    ax.text(0.49, 0.785, "Baseline-Only Hyperparameter Sweep (12 Configs × 5 Seeds)", fontsize=11.5, fontweight="semibold", color=COLORS["navy"])
    _draw_table(
        ax,
        headers=["Rank", "$\\alpha$", "$\\epsilon$-Decay", "Greedy Ret", "Last-100", "$|\\delta_t|$", "Time (s)"],
        rows=[
            ["1 (Sel)", "0.20", "0.9985", "15.40 ± 0.00", "13.77", "0.0057", "7.149"],
            ["2", "0.50", "0.9985", "15.40 ± 0.00", "13.73", "0.0006", "6.092"],
            ["3", "0.10", "0.9985", "15.40 ± 0.00", "13.64", "0.0091", "2.995"],
            ["4", "0.20", "0.9990", "15.40 ± 0.00", "13.59", "0.0059", "6.859"],
            ["5", "0.10", "0.9990", "15.40 ± 0.00", "13.45", "0.0093", "8.758"],
            ["12", "0.10", "0.9995", "15.40 ± 0.00", "10.66", "0.0387", "7.221"],
        ],
        col_xs=[0.49, 0.565, 0.62, 0.695, 0.79, 0.855, 0.91],
        y_top=0.755,
        row_h=0.056,
        fontsize=8.6,
        table_w=0.47,
        highlight_rows={0},
    )

    _draw_card(ax, 0.49, 0.12, 0.47, 0.21, facecolor=COLORS["surface"], accent_color=COLORS["td"])
    ax.text(0.51, 0.295, "UNIFIED BASELINE BENCHMARK (500 HELD-OUT EPS)", fontsize=9.5, fontweight="semibold", color=COLORS["td"])
    ax.text(
        0.51,
        0.245,
        "• Mean Return: 15.40 ± 0.00   |   Success: 100.0%\n"
        "• Coins / Steps: 3.00 / 18.00   |   Hazard: 0.0%\n"
        "• Wall-Clock Time: 3.253 ± 0.122 s (3.2× faster than PG)",
        fontsize=9.8,
        color=COLORS["ink"],
        va="top",
        linespacing=1.45,
    )
    return fig


def _build_slide_5() -> Figure:
    """Slide 5: Policy Gradient — Tabular Softmax REINFORCE with Baseline."""
    fig, ax = _new_slide(5, "Algorithm 3 · On-Policy PG", "Policy Gradient: Softmax REINFORCE with Baseline", "@Mostafa-abozead · 1.0m")

    _draw_bullets(
        ax,
        [
            "Tabular softmax $\\pi_\\theta(a|s)$ with online baseline $b(s)$.",
            "Entropy 0.03→0.001, 10,000 eps (10.446 s/seed).",
            "100% success via 2-coin routes (13.44±0.61, 12.8 steps).",
        ],
        x=0.04,
        y_top=0.80,
        step_y=0.072,
        fontsize=11.5,
    )

    _draw_card(ax, 0.04, 0.36, 0.42, 0.21, facecolor=COLORS["surface_alt"], accent_color=COLORS["pg"])
    ax.text(0.06, 0.535, "MONTE CARLO GRADIENT & BASELINE", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.06,
        0.485,
        "$A_t = G_t - b(s_t), \\quad b(s_t) \\leftarrow b(s_t) + \\alpha_b A_t$\n"
        "$g = \\sum_t \\gamma^t A_t (e_{a_t} - \\pi_\\theta) + \\beta_k \\nabla H(\\pi_\\theta)$\n\n"
        "$\\alpha_\\theta = 0.02$  |  $\\alpha_b = 0.10$  |  logits $\\in [-20, 20]$",
        fontsize=9.4,
        color=COLORS["ink"],
        va="top",
        linespacing=1.45,
    )

    _draw_card(ax, 0.04, 0.12, 0.42, 0.20, facecolor=COLORS["surface"], accent_color=COLORS["navy"])
    ax.text(0.06, 0.285, "PER-SEED FROZEN BASELINE OUTCOMES", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.06,
        0.238,
        "• Seed 303:  +14.00  (10 steps, C2+C3 optimal 2-coin)\n"
        "• Seeds 42, 202, 404:  +13.60  (12 steps, C2+C3)\n"
        "• Seed 101:  +12.40  (18 steps, C1+C2, skips C3)",
        fontsize=9.4,
        color=COLORS["ink"],
        va="top",
        linespacing=1.45,
        family="IBM Plex Mono",
    )

    # Right side: Ablation table + visual bar comparison
    ax.text(0.49, 0.785, "5-Seed Baseline Ablation (experiments/ablation_pg.py)", fontsize=11.5, fontweight="semibold", color=COLORS["navy"])
    _draw_table(
        ax,
        headers=["Condition", "Final-500 Train", "Collapsed Seeds", "Time / Seed"],
        rows=[
            ["With b(s)", "13.40 ± 0.56", "0 / 5", "10.0–27.8 s"],
            ["Without b(s)", "−0.43 ± 11.78", "3 / 5 (−12, −9, −9)", "9.4–47.6 s"],
        ],
        col_xs=[0.49, 0.61, 0.735, 0.875],
        y_top=0.755,
        row_h=0.065,
        fontsize=8.8,
        table_w=0.47,
        highlight_rows={0},
    )

    # Mini horizontal bar plot comparing ablation per-seed final-500 returns
    bar_ax = fig.add_axes([0.52, 0.13, 0.42, 0.34])
    seeds_lbl = ["42", "101", "202", "303", "404"]
    y_pos = np.arange(len(seeds_lbl))
    with_b = [13.58, 12.32, 13.54, 13.99, 13.58]
    no_b = [-12.00, 13.98, -9.00, 13.89, -9.00]
    bar_ax.barh(y_pos + 0.18, with_b, height=0.34, color=COLORS["pg"], label="With baseline b(s)")
    bar_ax.barh(y_pos - 0.18, no_b, height=0.34, color=COLORS["danger"], alpha=0.85, label="Without baseline")
    bar_ax.axvline(0.0, color=COLORS["ink"], linewidth=0.8)
    bar_ax.set_yticks(y_pos)
    bar_ax.set_yticklabels([f"Seed {s}" for s in seeds_lbl], fontsize=8.5)
    bar_ax.set_xlabel("Final-500 Mean Training Return", fontsize=8.8, color=COLORS["muted"])
    bar_ax.set_title("Baseline Eliminates 60-Step Timeout Collapses", fontsize=9.5, fontweight="semibold", pad=22)
    bar_ax.spines["top"].set_visible(False)
    bar_ax.spines["right"].set_visible(False)
    bar_ax.grid(axis="x", color="#E2E8F0", linewidth=0.6)
    bar_ax.legend(frameon=False, fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return fig


def _build_slide_6() -> Figure:
    """Slide 6: Baseline Evaluation Results & Live Animated GIF Demos."""
    fig, ax = _new_slide(6, "Held-Out Baseline Evaluation", "Baseline Results (500 Eps/Agent) & Live GIF Demos", "@Omaral-Mukhtar · 1.0m")

    _draw_bullets(
        ax,
        [
            "Frozen greedy eval: 5 seeds × 100 episodes ($\\gamma=0.99$).",
            "dp (0.018s) & td (3.253s): 15.40; pg (10.446s): 13.44.",
            "Live GIFs: Seed 42 (eval_seed=14200).",
        ],
        x=0.04,
        y_top=0.815,
        step_y=0.052,
        fontsize=10.5,
    )

    _embed_image(fig, _load_png("fig_learning_curves.png"), [0.04, 0.33, 0.45, 0.32], "Fig 3: 5-Seed Smoothed Training Curves vs. DP Optimum")

    _draw_table(
        ax,
        headers=["Agent", "Budget", "Seed Mean ± Std", "Coins/Steps", "Time (s)"],
        rows=[
            ["dp", "20 sweeps", "15.40 ± 0.00", "3.00 / 18.0", "0.018"],
            ["td", "5,000 eps", "15.40 ± 0.00", "3.00 / 18.0", "3.253"],
            ["pg", "10,000 eps", "13.44 ± 0.61", "2.00 / 12.8", "10.446"],
        ],
        col_xs=[0.04, 0.10, 0.195, 0.32, 0.425],
        y_top=0.285,
        row_h=0.048,
        fontsize=8.5,
        table_w=0.45,
        highlight_rows={0, 1},
    )

    # Right side: 3-row storyboard extracted from demo_{dp,td,pg}_baseline.gif
    ax.text(0.52, 0.81, "OFFLINE GIF STORYBOARD (Start → Midpoint → Outcome)", fontsize=9.8, fontweight="semibold", color=COLORS["navy"])
    demo_specs = [
        ("demo_dp_baseline.gif", "DP (18 steps, +15.40)", [0, 9, -1], COLORS["dp"]),
        ("demo_td_baseline.gif", "TD (18 steps, +15.40)", [0, 9, -1], COLORS["td"]),
        ("demo_pg_baseline.gif", "PG (12 steps, +13.60)", [0, 6, -1], COLORS["pg"]),
    ]
    for r_idx, (gif_name, lbl, idxs, accent) in enumerate(demo_specs):
        frames = _extract_gif_frames(gif_name, idxs)
        y_row = 0.575 - r_idx * 0.24
        ax.text(0.52, y_row + 0.195, lbl, fontsize=9.0, fontweight="semibold", color=accent)
        for c_idx, frame in enumerate(frames):
            fx = 0.52 + c_idx * 0.148
            _embed_image(fig, frame, [fx, y_row, 0.138, 0.185], border_color=accent)
    return fig


def _build_slide_7() -> Figure:
    """Slide 7: 5-Pt Bonus — Zero-Retraining Robustness & Ranking Shifts."""
    fig, ax = _new_slide(7, "5-Pt Bonus · Zero-Retraining Shifts", "Robustness Across 6,000 Frozen Episodes & Rank Flips", "@Omaral-Mukhtar · 1.25m")

    _draw_bullets(
        ax,
        [
            "6,000 frozen episodes, 60/60 freeze guards passed.",
            "Rankings invert on every single-factor shift.",
            "dp wins start (15.58); pg wins slip (2.49), reward (7.84).",
        ],
        x=0.04,
        y_top=0.82,
        step_y=0.046,
        fontsize=10.2,
    )

    _embed_image(fig, _load_png("fig_robustness_return_ci.png"), [0.04, 0.39, 0.44, 0.28], "Fig 6: Mean Return ± 95% Student-t CI")
    _embed_image(fig, _load_png("fig_robustness_success_ci.png"), [0.51, 0.39, 0.45, 0.28], "Fig 7: Success Rate (%) ± 95% Student-t CI")
    _embed_image(fig, _load_png("fig_robustness_delta_heatmap.png"), [0.04, 0.095, 0.47, 0.24], "Fig 8: Shift Deltas vs. Baseline")

    # Bottom-right: Rank-Flip summary card
    _draw_card(ax, 0.53, 0.095, 0.43, 0.245, facecolor=COLORS["surface_alt"], accent_color=COLORS["navy"])
    ax.text(0.55, 0.312, "RANKING INVERSIONS & GRAND MEANS", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    ax.text(
        0.55,
        0.272,
        "• Baseline:      dp = td > pg   (15.40 vs 13.44)\n"
        "• Start shift:   dp > pg > td   (15.58 vs −2.84 / −4.83)\n"
        "• Slip (25%):    pg > dp > td   (2.49 vs 0.03 / −1.56)\n"
        "• Reward (0.2):  pg > dp = td   (7.84 vs 7.00)\n\n"
        "4-Condition Grand Mean:  dp 9.50 | pg 5.23 | td 4.00",
        fontsize=8.9,
        color=COLORS["ink"],
        va="top",
        linespacing=1.4,
        family="IBM Plex Mono",
    )
    return fig


def _build_slide_8() -> Figure:
    """Slide 8: Failure Cases 1 & 2 (plus Case 2b) — Starts & Slips."""
    fig, ax = _new_slide(
        8,
        "Failure Diagnostics · Cases 1 & 2",
        "Failure Cases 1 & 2: Unvisited Starts & Stochastic Slips",
        "@yomnaElmenawy & @Abdullrahmanalkady-cmd",
    )

    # Top half: Case 1 (Start Shift)
    _draw_card(ax, 0.04, 0.475, 0.92, 0.35, facecolor=COLORS["surface"], accent_color=COLORS["dp"])
    ax.text(0.06, 0.795, "CASE 1 — Unvisited Start State s = 216 (variant_start_shift, eval_seed = 14215)", fontsize=10.5, fontweight="semibold", color=COLORS["navy"])
    _draw_bullets(
        ax,
        [
            "Spawn on C3=(4,3), mask=000: untouched Q=[15]*4, $\\theta$=[0]*4.",
            "Greedy UP traps td (−9.00) & pg (−12.00); dp scores +15.40.",
        ],
        x=0.06,
        y_top=0.75,
        step_y=0.085,
        fontsize=9.8,
    )
    ax.text(0.06, 0.525, "LIVE GIF: failure_case1_start_shift.gif (61 frames)", fontsize=8.5, color=COLORS["muted"], family="IBM Plex Mono")

    c1_frames = _extract_gif_frames("failure_case1_start_shift.gif", [0, 18, -1])
    c1_caps = ["Step 0: Start (4,3)", "Step 18: DP Exits (+15.4)", "Step 60: TD Timeout (−9.0)"]
    for i, (frame, cap) in enumerate(zip(c1_frames, c1_caps, strict=True)):
        _embed_image(fig, frame, [0.43 + i * 0.175, 0.52, 0.165, 0.25], cap, border_color=COLORS["dp"])

    # Bottom half: Case 2 & Case 2b (Slip Shift)
    _draw_card(ax, 0.04, 0.095, 0.92, 0.355, facecolor=COLORS["danger_bg"], edgecolor="#FECACA", accent_color=COLORS["danger"])
    ax.text(0.06, 0.42, "CASE 2 & 2b — Risk-Blind Deterministic Pathing (variant_slip_shift, td seed 42)", fontsize=10.5, fontweight="semibold", color=COLORS["danger"])
    _draw_bullets(
        ax,
        [
            "Case 2 (14220): (4,5) → slip (4,4) → H2=(3,4) (−5.40, step 22).",
            "Case 2b (14239): mid-route (3,2) → slip UP into H1=(2,2) (−8.20).",
        ],
        x=0.06,
        y_top=0.372,
        step_y=0.085,
        fontsize=9.8,
    )
    ax.text(0.06, 0.145, "LIVE GIFs: failure_case2_slip_hazard.gif & failure_td_slip_shift.gif", fontsize=8.3, color=COLORS["muted"], family="IBM Plex Mono")

    c2_frames = _extract_gif_frames("failure_case2_slip_hazard.gif", [20, -1])
    _embed_image(fig, c2_frames[0], [0.45, 0.135, 0.145, 0.255], "Case 2: Step 20 at (4,5)", border_color=COLORS["danger"])
    _embed_image(fig, c2_frames[1], [0.61, 0.135, 0.145, 0.255], "Case 2: Step 22 H2 (−5.4)", border_color=COLORS["danger"])
    _embed_image(fig, _load_png("failure_td_slip_shift.png"), [0.77, 0.135, 0.175, 0.255], "Case 2b: Step 6 H1 (−8.2)", border_color=COLORS["danger"])
    return fig


def _build_slide_9() -> Figure:
    """Slide 9: Failure Case 3 — Reward-Shift Coin Detour & Mitigations."""
    fig, ax = _new_slide(9, "Failure Diagnostics · Case 3", "Failure Case 3: Reward-Shift Detour & Retraining Mitigations", "@Mostafa-abozead · 0.5m")

    _draw_bullets(
        ax,
        [
            "coin_reward=+0.2 turns C1 detour into −1.40 net loss.",
            "dp/td (+7.00), pg-101 (+6.80) lose to pg-303 (+8.40).",
        ],
        x=0.04,
        y_top=0.815,
        step_y=0.052,
        fontsize=10.8,
    )

    _embed_image(fig, _load_png("failure_case3_reward_detour.png"), [0.04, 0.365, 0.92, 0.34], "Fig 10: Frozen 18-Step Detours (+7.00 / +6.80) vs. Optimal 10-Step 2-Coin Route (+8.40)")

    mitigations = [
        ("Start-Shift Mitigation", "Exploring Starts & Features", "Randomize initial (cell, mask)\nstates + spatial features for\nunvisited-state generalization.", COLORS["dp"]),
        ("Slip-Shift Mitigation", "Dynamics Noise & CVaR", "Domain-randomize slip_prob\n$\\in [0, 0.25]$ or use risk-averse\npessimistic Bellman backups.", COLORS["td"]),
        ("Reward-Shift Mitigation", "SF+GPI / Reward-Cond. $\\pi$", "Train Successor Features or\nreward-conditioned $\\pi(a|s,w)$\nto drop unprofitable detours.", COLORS["pg"]),
    ]
    for i, (kicker, headline, body, accent) in enumerate(mitigations):
        mx = 0.04 + i * 0.312
        _draw_card(ax, mx, 0.095, 0.295, 0.225, facecolor=COLORS["surface"], accent_color=accent)
        ax.text(mx + 0.02, 0.292, kicker.upper(), fontsize=8.5, fontweight="semibold", color=accent)
        ax.text(mx + 0.02, 0.255, headline, fontsize=11.0, fontweight="semibold", color=COLORS["ink"])
        ax.text(mx + 0.02, 0.212, body, fontsize=9.2, color=COLORS["muted"], va="top", linespacing=1.35)
    return fig


def _build_slide_10() -> Figure:
    """Slide 10: Limitations, Key Takeaways, Team Contributions & Q&A."""
    fig, ax = _new_slide(10, "Conclusion & Contributions", "Limitations, Key Takeaways, Team Contributions & Q&A", "@AbooSalh · 0.5m")

    # Left top: Tabular scaling box
    _draw_card(ax, 0.04, 0.585, 0.44, 0.23, facecolor=COLORS["danger_bg"], edgecolor="#FECACA", accent_color=COLORS["danger"])
    ax.text(0.06, 0.785, "KEY LIMITATION: TABULAR STATE EXPLOSION", fontsize=9.5, fontweight="semibold", color=COLORS["danger"])
    ax.text(
        0.06,
        0.735,
        "$|S_{\\mathrm{encoded}}| = H \\times W \\times 2^K$\n"
        "• 6×6, K = 3 coins  →  288 states  (trivial)\n"
        "• 50×50, K = 20     →  $2.62 \\times 10^9$ states\n"
        "  (20.97 GB for float64 V; 83.89 GB for Q)\n"
        "→ Requires DQN / PPO / Actor-Critic (GAE)",
        fontsize=9.3,
        color=COLORS["ink"],
        va="top",
        linespacing=1.45,
    )

    # Left bottom: Takeaways
    _draw_card(ax, 0.04, 0.195, 0.44, 0.355, facecolor=COLORS["surface_alt"], accent_color=COLORS["navy"])
    ax.text(0.06, 0.52, "CORE EMPIRICAL TAKEAWAYS", fontsize=9.5, fontweight="semibold", color=COLORS["navy"])
    _draw_bullets(
        ax,
        [
            "DP (0.018 s) & optimistic TD (3.253 s) hit 15.40.",
            "Rankings flip on all 3 zero-retraining shifts.",
            "DP leads coverage (9.50); PG leads slip & reward.",
        ],
        x=0.06,
        y_top=0.47,
        step_y=0.088,
        fontsize=10.5,
    )

    # Right top: 5-member contribution recap table
    ax.text(0.51, 0.795, "Verified Team Contributions (PRs #16–#35, 163 Tests)", fontsize=10.5, fontweight="semibold", color=COLORS["navy"])
    _draw_table(
        ax,
        headers=["Member", "Key Deliverables"],
        rows=[
            ["@AbooSalh", "GridQuestEnv, BaseAgent, MDP spec, Cases 1–3, Report PDF"],
            ["@yomnaElmenawy", "Value Iteration, plots.py, QA fixes, Report §§3–4"],
            ["@Abdullrahmanalkady-cmd", "Q-Learning, TD sweep, Case 2b slip, Report §§3.2/4.3"],
            ["@Mostafa-abozead", "REINFORCE w/ baseline, PG ablation & tests"],
            ["@Omaral-Mukhtar", "2D GIF renderer, baseline & bonus eval, §§5–6 & slides"],
        ],
        col_xs=[0.51, 0.695],
        y_top=0.765,
        row_h=0.072,
        fontsize=8.2,
        table_w=0.45,
    )

    # Bottom Q&A banner
    _draw_card(ax, 0.04, 0.085, 0.92, 0.082, facecolor=COLORS["navy"], edgecolor=COLORS["navy"])
    ax.text(
        0.50,
        0.126,
        "Thank You!   —   Questions & Live Animated GIF Walkthrough",
        fontsize=14.0,
        fontweight="semibold",
        color="#FFFFFF",
        ha="center",
        va="center",
    )
    return fig


def build_presentation(output_path: Path = DEFAULT_OUTPUT_PDF) -> Path:
    """Render all 10 slides into a 16:9 widescreen PDF and return its path."""
    _configure_fonts()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    builders = [
        _build_slide_1,
        _build_slide_2,
        _build_slide_3,
        _build_slide_4,
        _build_slide_5,
        _build_slide_6,
        _build_slide_7,
        _build_slide_8,
        _build_slide_9,
        _build_slide_10,
    ]
    with PdfPages(output_path) as pdf:
        info = pdf.infodict()
        info["Title"] = "GridQuest-RL — Final Team Presentation (AIE322)"
        info["Author"] = "AIU-SoftWave Team"
        info["Subject"] = "Comparative Evaluation & Zero-Retraining Robustness of DP, TD, and PG"
        for build_fn in builders:
            fig = build_fn()
            try:
                pdf.savefig(fig, dpi=150)
            finally:
                plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 10-slide 16:9 GridQuest-RL Presentation PDF.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PDF,
        help="Output PDF file path (default: report/presentation/GridQuest_RL_Presentation.pdf).",
    )
    args = parser.parse_args()
    out = build_presentation(args.output)
    print(f"Built {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
