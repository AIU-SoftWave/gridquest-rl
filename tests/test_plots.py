"""Headless unit tests for the analytical plots in ``gridquest.viz.plots`` (Issue #5)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy import stats  # noqa: E402

from gridquest.agents import N_STATES  # noqa: E402
from gridquest.agents.value_iteration import ValueIterationAgent  # noqa: E402
from gridquest.env import ENV_PRESETS, GridQuestEnv  # noqa: E402
from gridquest.viz import (  # noqa: E402
    mean_ci95,
    plot_convergence,
    plot_learning_curves,
    plot_robustness_bars,
    plot_value_heatmap,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def trained() -> tuple[ValueIterationAgent, dict]:
    agent = ValueIterationAgent()
    metrics = agent.train(GridQuestEnv(), seed=0)
    return agent, metrics


# ----------------------------------------------------------------- heatmap
@pytest.mark.parametrize("mask", [0, 0b101, 0b111])
def test_value_heatmap_renders_and_saves(trained, mask: int, tmp_path: Path) -> None:
    agent, _ = trained
    fig, ax = plot_value_heatmap(agent.V, agent.get_policy(), coin_mask=mask)
    assert isinstance(fig, Figure)
    # 27 walkable cells, each with one policy arrow annotation.
    assert sum(1 for t in ax.texts if getattr(t, "arrow_patch", None) is not None) == 27
    out = tmp_path / "heat.png"
    fig.savefig(out)
    assert out.stat().st_size > 0


def test_value_heatmap_without_policy_and_mixed_signs() -> None:
    V = np.zeros(N_STATES)
    V[::3] = -5.0
    V[1::3] = 5.0
    _, ax = plot_value_heatmap(V)
    assert not any(getattr(t, "arrow_patch", None) is not None for t in ax.texts)


@pytest.mark.parametrize("bad", [np.zeros(216), np.zeros((288, 1))])
def test_value_heatmap_rejects_bad_shape(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        plot_value_heatmap(bad)


def test_value_heatmap_rejects_bad_mask(trained) -> None:
    with pytest.raises(ValueError):
        plot_value_heatmap(trained[0].V, coin_mask=8)


# ------------------------------------------------------------- convergence
def test_convergence_plot_uses_log_scale(trained) -> None:
    _, metrics = trained
    _, ax = plot_convergence(metrics["convergence_curve"], theta=1e-8)
    assert ax.get_yscale() == "log"
    assert len(ax.lines[0].get_xdata()) == metrics["n_iterations"]


def test_convergence_plot_handles_exact_zero() -> None:
    _, ax = plot_convergence([1.0, 0.1, 0.0])
    assert np.all(np.asarray(ax.lines[0].get_ydata()) > 0)


def test_convergence_plot_rejects_empty() -> None:
    with pytest.raises(ValueError):
        plot_convergence([])


# --------------------------------------------------------- learning curves
def test_learning_curves_mean_line_matches_data() -> None:
    data = np.array([[0.0, 1.0, 2.0], [2.0, 3.0, 4.0]])
    _, ax = plot_learning_curves({"q_learning": data, "reinforce": data + 1})
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.0, 2.0, 3.0])
    assert ax.get_legend() is not None


def test_learning_curves_smoothing_shortens_curve() -> None:
    data = np.random.default_rng(0).normal(size=(5, 50))
    _, ax = plot_learning_curves({"q_learning": data}, smooth=10)
    assert len(ax.lines[0].get_ydata()) == 41
    assert ax.get_legend() is None  # single series: the title names it


def test_learning_curves_color_follows_agent_not_order() -> None:
    data = np.ones((2, 3))
    _, ax1 = plot_learning_curves({"q_learning": data, "reinforce": data})
    _, ax2 = plot_learning_curves({"reinforce": data, "q_learning": data})
    assert ax1.lines[0].get_color() == ax2.lines[1].get_color()


@pytest.mark.parametrize("kwargs", [{"curves": {}}, {"curves": {"a": [[1.0]]}, "smooth": 0}])
def test_learning_curves_rejects_bad_input(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        plot_learning_curves(**kwargs)


# ------------------------------------------------------------ CI and bars
def test_mean_ci95_matches_scipy() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 10.0]
    mean, half = mean_ci95(x)
    lo, hi = stats.t.interval(0.95, df=len(x) - 1, loc=np.mean(x), scale=stats.sem(x))
    assert mean == pytest.approx(np.mean(x))
    assert half == pytest.approx((hi - lo) / 2)


def test_mean_ci95_single_value_has_zero_width() -> None:
    assert mean_ci95([3.0]) == (3.0, 0.0)


def test_robustness_bars_draws_one_bar_per_agent_and_condition() -> None:
    conditions = list(ENV_PRESETS)
    rng = np.random.default_rng(0)
    results = {
        agent: {c: rng.normal(5, 1, 5) for c in conditions}
        for agent in ("value_iteration", "q_learning", "reinforce")
    }
    _, ax = plot_robustness_bars(results)
    assert len(ax.patches) == 3 * len(conditions)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "baseline",
        "start shift",
        "slip shift",
        "reward shift",
    ]


def test_robustness_bars_rejects_missing_condition() -> None:
    with pytest.raises(ValueError):
        plot_robustness_bars({"a": {"baseline": [1.0]}}, conditions=["baseline", "x"])
