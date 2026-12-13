"""Analytical plots for GridQuest-RL (Issue #5).

All functions are headless-safe: they build and return ``(Figure, Axes)`` and
never call ``plt.show()``. Save with ``fig.savefig(path, dpi=150, bbox_inches="tight")``.

- ``plot_value_heatmap``: V(row, col | coin_mask) with greedy-policy arrows.
- ``plot_convergence``: Bellman residual per Value Iteration sweep (log scale).
- ``plot_learning_curves``: multi-seed mean +/- std curves, one line per agent.
- ``plot_robustness_bars``: grouped bars with 95% t-confidence intervals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from scipy import stats

from gridquest.env import (
    ACTION_DELTAS,
    COINS,
    GOAL_CELL,
    HAZARDS,
    N_COIN_MASKS,
    N_COLS,
    N_ROWS,
    START_CELL,
    WALLS,
    encode_state,
)

# Chart palette (categorical slots in fixed order: color follows the agent, never its rank)
SERIES_COLORS: tuple[str, ...] = (
    "#257de0",  # 1 blue
    "#f47230",  # 2 orange
    "#00b894",  # 3 aqua
    "#f2a600",  # 4 yellow
    "#ee7fac",  # 5 magenta
    "#008a17",  # 6 green
    "#6a4ce2",  # 7 violet
    "#ec4647",  # 8 red
)
AGENT_COLORS: dict[str, str] = {
    "value_iteration": SERIES_COLORS[0],
    "q_learning": SERIES_COLORS[1],
    "reinforce": SERIES_COLORS[2],
}
TEXT_PRIMARY: str = "#191919"
TEXT_SECONDARY: str = "#666666"
GRIDLINE: str = "#e7e7e7"
COLOR_WALL: str = "#3a3a3a"

# Diverging value colormap: red (negative) <- gray (0) -> blue (positive)
VALUE_CMAP = LinearSegmentedColormap.from_list(
    "gridquest_value", ["#b3261e", "#ec4647", "#efefef", "#338ced", "#0e3d7e"]
)
# Single-hue ramps used when every value shares one sign (light = low magnitude).
VALUE_CMAP_POS = LinearSegmentedColormap.from_list(
    "gridquest_pos", ["#cce3fd", "#338ced", "#0e3d7e"]
)
VALUE_CMAP_NEG = LinearSegmentedColormap.from_list(
    "gridquest_neg", ["#b3261e", "#ec4647", "#fde2e1"]
)


def _style_axes(ax: Axes) -> None:
    """Recessive axes: no top/right spines, hairline grid, secondary-ink ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)


_AGENT_KEY_ALIASES: dict[str, str] = {
    "dp": "value_iteration",
    "td": "q_learning",
    "pg": "reinforce",
}


def _agent_color(name: str, index: int) -> str:
    """Known agents keep their slot; unknown names take the next free slot in order."""
    canonical = _AGENT_KEY_ALIASES.get(name, name)
    if canonical in AGENT_COLORS:
        return AGENT_COLORS[canonical]
    return SERIES_COLORS[(len(AGENT_COLORS) + index) % len(SERIES_COLORS)]


def _new_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


# ---------------------------------------------------------------------------
# 1. Value heatmap with policy arrows
# ---------------------------------------------------------------------------
def plot_value_heatmap(
    V: np.ndarray,
    policy: np.ndarray | None = None,
    coin_mask: int = 0,
    title: str | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Draw ``V(row, col | coin_mask)`` as a 6x6 heatmap with greedy arrows.

    ``V`` has shape ``(288,)``; ``policy`` (optional) has shape ``(288, 4)``.
    Walls are drawn dark, hazards/goal are labelled ``H`` / ``G`` (their value is
    0 by definition: no future after termination). Coins still uncollected under
    ``coin_mask`` are marked with a small ``C``.
    """
    V = np.asarray(V, dtype=np.float64)
    if V.ndim != 1 or V.shape[0] != N_ROWS * N_COLS * N_COIN_MASKS:
        raise ValueError(f"V must have shape ({N_ROWS * N_COLS * N_COIN_MASKS},), got {V.shape}.")
    if not (0 <= coin_mask < N_COIN_MASKS):
        raise ValueError(f"coin_mask must be in [0, {N_COIN_MASKS - 1}], got {coin_mask}.")

    fig, ax = _new_axes(ax, (6.4, 6.0))

    grid = np.full((N_ROWS, N_COLS), np.nan)
    for r in range(N_ROWS):
        for c in range(N_COLS):
            if (r, c) not in WALLS and (r, c) not in HAZARDS and (r, c) != GOAL_CELL:
                grid[r, c] = V[encode_state(r, c, coin_mask)]

    finite = grid[np.isfinite(grid)]
    vmin = float(finite.min()) if finite.size else 0.0
    vmax = float(finite.max()) if finite.size else 1.0
    if vmin < 0.0 < vmax:
        # Values of both signs: diverging red/gray/blue centred on 0, symmetric so
        # equal colour intensity means equal magnitude on both sides.
        bound = max(-vmin, vmax)
        cmap, norm = VALUE_CMAP, TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    else:
        # One sign only: single-hue sequential ramp over the actual range, for contrast.
        if vmax - vmin < 1e-9:
            vmin, vmax = vmin - 0.5, vmax + 0.5
        cmap = VALUE_CMAP_POS if vmax > 0 else VALUE_CMAP_NEG
        norm = Normalize(vmin=vmin, vmax=vmax)

    img = ax.imshow(grid, cmap=cmap, norm=norm, origin="upper")
    cbar = fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("V(s)", color=TEXT_SECONDARY)
    cbar.ax.tick_params(colors=TEXT_SECONDARY)

    for r in range(N_ROWS):
        for c in range(N_COLS):
            cell = (r, c)
            if cell in WALLS:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color=COLOR_WALL))
                continue
            if cell in HAZARDS or cell == GOAL_CELL:
                label = "H" if cell in HAZARDS else "G"
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, color="#ffffff"))
                ax.text(
                    c,
                    r,
                    label,
                    ha="center",
                    va="center",
                    fontsize=15,
                    fontweight="bold",
                    color=TEXT_PRIMARY,
                )
                continue

            value = grid[r, c]
            # Dark ends of the ramp (far from the light midpoint) take white ink.
            level = float(norm(value))
            far = (
                level > 0.6
                if cmap is VALUE_CMAP_POS
                else (level < 0.4 if cmap is VALUE_CMAP_NEG else abs(level - 0.5) > 0.3)
            )
            ink = "#ffffff" if far else TEXT_PRIMARY
            ax.text(c, r + 0.32, f"{value:.1f}", ha="center", va="center", fontsize=8, color=ink)
            if cell in COINS and not (coin_mask >> COINS[cell]) & 1:
                ax.text(
                    c - 0.33,
                    r - 0.33,
                    "C",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=ink,
                )
            if cell == START_CELL:
                ax.text(
                    c + 0.33,
                    r - 0.33,
                    "S",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=ink,
                )
            if policy is not None:
                a = int(np.argmax(policy[encode_state(r, c, coin_mask)]))
                dr, dc = ACTION_DELTAS[a]
                ax.annotate(
                    "",
                    xy=(c + 0.28 * dc, r - 0.05 + 0.28 * dr),
                    xytext=(c - 0.28 * dc, r - 0.05 - 0.28 * dr),
                    arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.6},
                )

    ax.set_xticks(range(N_COLS))
    ax.set_yticks(range(N_ROWS))
    ax.set_xlabel("col", color=TEXT_SECONDARY)
    ax.set_ylabel("row", color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    collected = [f"C{bit + 1}" for bit in range(3) if (coin_mask >> bit) & 1]
    subtitle = ", ".join(collected) if collected else "none"
    ax.set_title(
        title or f"Value function, coins collected: {subtitle}", color=TEXT_PRIMARY, loc="left"
    )
    return fig, ax


# ---------------------------------------------------------------------------
# 2. Convergence (Bellman residual)
# ---------------------------------------------------------------------------
def plot_convergence(
    deltas: Sequence[float] | np.ndarray,
    theta: float | None = None,
    title: str = "Value Iteration convergence",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot ``max |V_new - V_old|`` per sweep on a log y-axis, with optional ``theta`` line."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if deltas.ndim != 1 or deltas.size == 0:
        raise ValueError("deltas must be a non-empty 1D sequence.")

    fig, ax = _new_axes(ax, (7.0, 4.0))
    sweeps = np.arange(1, deltas.size + 1)
    # Exact zeros cannot be drawn on a log axis; clip to a tiny positive floor.
    ax.plot(
        sweeps,
        np.clip(deltas, 1e-16, None),
        color=SERIES_COLORS[0],
        linewidth=2,
        marker="o",
        markersize=4 if deltas.size <= 60 else 0,
    )
    ax.set_yscale("log")
    if theta is not None:
        ax.axhline(theta, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.text(
            sweeps[0],
            theta,
            f"θ = {theta:g}",
            va="bottom",
            ha="left",
            color=TEXT_SECONDARY,
            fontsize=9,
        )
    _style_axes(ax)
    ax.set_xlabel("sweep", color=TEXT_SECONDARY)
    ax.set_ylabel("Bellman residual  max |ΔV|", color=TEXT_SECONDARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left")
    return fig, ax


# ---------------------------------------------------------------------------
# 3. Learning curves (mean +/- std over seeds)
# ---------------------------------------------------------------------------
def plot_learning_curves(
    curves: Mapping[str, np.ndarray | Sequence[Sequence[float]]],
    smooth: int = 1,
    xlabel: str = "episode",
    ylabel: str = "episode return",
    title: str = "Learning curves (mean ± std over seeds)",
    ax: Axes | None = None,
    reference_value: float | None = None,
    reference_label: str | None = None,
) -> tuple[Figure, Axes]:
    """One line per agent: ``curves[name]`` has shape ``(n_seeds, n_points)``.

    ``smooth > 1`` applies a trailing moving average per seed before averaging.
    The shaded band is mean +/- std across seeds. Optional ``reference_value``
    adds a horizontal dashed reference line (e.g., DP optimal baseline return).
    """
    if not curves:
        raise ValueError("curves must contain at least one agent.")
    if smooth < 1:
        raise ValueError(f"smooth must be >= 1, got {smooth}.")

    fig, ax = _new_axes(ax, (8.0, 4.5))
    for i, (name, raw) in enumerate(curves.items()):
        data = np.atleast_2d(np.asarray(raw, dtype=np.float64))
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError(f"curves[{name!r}] must have shape (n_seeds, n_points).")
        if smooth > 1 and data.shape[1] >= smooth:
            kernel = np.ones(smooth) / smooth
            data = np.array([np.convolve(row, kernel, mode="valid") for row in data])

        mean, std = data.mean(axis=0), data.std(axis=0)
        x = np.arange(1, mean.size + 1) + (smooth - 1 if smooth > 1 else 0)
        color = _agent_color(name, i)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, label=f"{name} (n={data.shape[0]})")
        if len(curves) <= 4:  # direct label at the line end
            ax.annotate(
                name,
                xy=(x[-1], mean[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=TEXT_PRIMARY,
            )

    if reference_value is not None:
        ax.axhline(
            reference_value,
            color=AGENT_COLORS["value_iteration"],
            linestyle="--",
            linewidth=1.6,
            label=reference_label or f"DP optimal ({reference_value:.2f})",
            zorder=3,
        )

    _style_axes(ax)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left")
    if len(curves) >= 2 or reference_value is not None:
        ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)
    return fig, ax


# ---------------------------------------------------------------------------
# 4. Robustness bars with 95% CI
# ---------------------------------------------------------------------------
def mean_ci95(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    """Return ``(mean, half_width)`` of a 95% Student-t confidence interval.

    With a single value the half-width is 0 (no spread can be estimated).
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("values must be a non-empty 1D sequence.")
    mean = float(x.mean())
    if x.size == 1:
        return mean, 0.0
    sem = float(x.std(ddof=1) / np.sqrt(x.size))
    return mean, float(stats.t.ppf(0.975, df=x.size - 1) * sem)


def plot_robustness_bars(
    results: Mapping[str, Mapping[str, Sequence[float] | np.ndarray]],
    conditions: Sequence[str] | None = None,
    ylabel: str = "mean return",
    title: str = "Robustness across conditions (95% CI over seeds)",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Grouped bars: x = condition, one bar per agent, error bar = 95% t-CI.

    ``results[agent][condition]`` holds one number per seed (e.g. the mean
    return of 100 frozen evaluation episodes for that seed).
    """
    if not results:
        raise ValueError("results must contain at least one agent.")
    agents = list(results)
    if conditions is None:
        conditions = list(next(iter(results.values())))
    conditions = list(conditions)
    if not conditions:
        raise ValueError("conditions must be non-empty.")

    fig, ax = _new_axes(ax, (max(6.0, 2.0 * len(conditions)), 4.5))
    n = len(agents)
    group_width = 0.8
    bar_width = group_width / n
    x = np.arange(len(conditions))

    for i, agent in enumerate(agents):
        missing = [c for c in conditions if c not in results[agent]]
        if missing:
            raise ValueError(f"results[{agent!r}] is missing conditions {missing}.")
        stats_ = [mean_ci95(results[agent][c]) for c in conditions]
        means = [m for m, _ in stats_]
        errs = [h for _, h in stats_]
        offsets = x - group_width / 2 + bar_width * (i + 0.5)
        ax.bar(
            offsets,
            means,
            width=bar_width,
            color=_agent_color(agent, i),
            edgecolor="#ffffff",
            linewidth=2,
            label=agent,
            zorder=2,
        )
        ax.errorbar(
            offsets,
            means,
            yerr=errs,
            fmt="none",
            ecolor=TEXT_PRIMARY,
            elinewidth=1.2,
            capsize=3,
            zorder=3,
        )

    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8, zorder=1)
    _style_axes(ax)
    ax.grid(False, axis="x")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [c.replace("variant_", "").replace("_", " ") for c in conditions], color=TEXT_PRIMARY
    )
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.set_title(title, color=TEXT_PRIMARY, loc="left")
    ax.legend(
        frameon=False,
        labelcolor=TEXT_PRIMARY,
        ncol=min(n, 4),
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
    )
    return fig, ax


# ---------------------------------------------------------------------------
# 5. Robustness delta heatmap (return & success drop vs. baseline)
# ---------------------------------------------------------------------------
def _build_delta_matrix(
    metric_map: Mapping[str, Mapping[str, float]],
    agents: Sequence[str],
    variants: Sequence[str],
) -> np.ndarray:
    """Validate and pivot ``metric_map[agent][variant]`` into a 2D float matrix."""
    mat = np.empty((len(agents), len(variants)), dtype=np.float64)
    for i, agent in enumerate(agents):
        row_map = metric_map[agent]
        for j, var in enumerate(variants):
            if var not in row_map:
                raise ValueError(f"Missing variant {var!r} for agent {agent!r}.")
            mat[i, j] = float(row_map[var])
    return mat


def _draw_delta_panel(
    fig: Figure,
    ax: Axes,
    mat: np.ndarray,
    agents: Sequence[str],
    x_labels: Sequence[str],
    subtitle: str,
    fmt: str,
    cbar_label: str,
) -> None:
    """Render one diverging delta-heatmap subplot with colorbar and cell labels."""
    max_abs = float(np.max(np.abs(mat))) if mat.size else 1.0
    bound = max(max_abs, 1e-3)
    norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)
    im = ax.imshow(mat, cmap=VALUE_CMAP, norm=norm, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, color=TEXT_SECONDARY, fontsize=9)
    cbar.ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.5)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            level = float(norm(val))
            ink = "#ffffff" if abs(level - 0.5) > 0.30 else TEXT_PRIMARY
            ax.text(
                j,
                i,
                fmt.format(val),
                ha="center",
                va="center",
                color=ink,
                fontsize=9.5,
                fontweight="bold",
            )

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, color=TEXT_PRIMARY, fontsize=9)
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels(agents, color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(subtitle, color=TEXT_PRIMARY, fontsize=10.5, loc="left", pad=8)


def plot_robustness_delta_heatmap(
    delta_return: Mapping[str, Mapping[str, float]],
    delta_success_pp: Mapping[str, Mapping[str, float]],
    variants: Sequence[str] | None = None,
    title: str = "Frozen-policy robustness shift vs. baseline",
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Draw side-by-side annotated heatmaps for ``Δ return`` and ``Δ success (pp)``.

    ``delta_return[agent][variant]`` holds the change in mean return relative
    to baseline; ``delta_success_pp[agent][variant]`` holds the change in
    success rate in percentage points (e.g., ``-42.5`` for a 42.5 pp drop).
    """
    if not delta_return or not delta_success_pp:
        raise ValueError("delta_return and delta_success_pp must be non-empty.")

    agents = list(delta_return)
    if set(agents) != set(delta_success_pp):
        raise ValueError("delta_return and delta_success_pp must contain the same agents.")

    variant_list = list(next(iter(delta_return.values())) if variants is None else variants)
    if not variant_list:
        raise ValueError("variants must be non-empty.")

    ret_mat = _build_delta_matrix(delta_return, agents, variant_list)
    suc_mat = _build_delta_matrix(delta_success_pp, agents, variant_list)

    fig, (ax_ret, ax_suc) = plt.subplots(
        1, 2, figsize=(max(9.0, 2.4 * len(variant_list) + 3.5), max(3.6, 0.9 * len(agents) + 1.5))
    )
    x_labels = [v.replace("variant_", "").replace("_", "\n") for v in variant_list]

    _draw_delta_panel(
        fig,
        ax_ret,
        ret_mat,
        agents,
        x_labels,
        subtitle="Δ Mean Return vs. Baseline",
        fmt="{:+.2f}",
        cbar_label="Δ return",
    )
    _draw_delta_panel(
        fig,
        ax_suc,
        suc_mat,
        agents,
        x_labels,
        subtitle="Δ Success Rate vs. Baseline (pp)",
        fmt="{:+.1f} pp",
        cbar_label="Δ success (pp)",
    )

    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    return fig, (ax_ret, ax_suc)
