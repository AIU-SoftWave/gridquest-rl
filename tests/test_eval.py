"""Fast, deterministic headless unit tests for baseline evaluation (Issue #8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from gridquest.agents import (
    N_ACTIONS,
    N_STATES,
    BaseAgent,
    ExperimentConfig,
    ValueIterationAgent,
    make_eval_seed,
)
from gridquest.env import ACTION_DOWN, ACTION_RIGHT, ENV_PRESETS, GridQuestEnv
from gridquest.eval import (
    RAW_EPISODE_COLUMNS,
    SUMMARY_COLUMNS,
    evaluate_frozen_agent,
    format_baseline_summary_markdown,
    run_baseline_suite,
    summarize_baseline_results,
)


class _SpyAgent(BaseAgent):
    """Lightweight BaseAgent spy that logs greedy flags and plays a short path."""

    name = "spy_agent"

    def __init__(self) -> None:
        self.greedy_calls: list[bool] = []
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)
        self._actions = [ACTION_DOWN, ACTION_DOWN, ACTION_RIGHT, ACTION_RIGHT]  # hits H1=(2,2)
        self._step = 0

    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        return {"train_time_sec": 0.001, "convergence_curve": [-1.0, 0.0]}

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        self.greedy_calls.append(greedy)
        if state == 0:
            self._step = 0
        action = self._actions[min(self._step, len(self._actions) - 1)]
        self._step += 1
        return action

    def get_policy(self) -> np.ndarray:
        return self._policy.copy()

    def save(self, path: Path) -> None:
        target = self._prepare_save_path(path)
        np.savez(target, policy=self._policy)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            self._policy = np.array(data["policy"], dtype=np.float64)


def test_evaluate_frozen_agent_schema_ranges_and_determinism() -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    dp_agent = ValueIterationAgent(gamma=0.99)
    dp_agent.train(env, seed=42)

    run1 = evaluate_frozen_agent(
        dp_agent,
        GridQuestEnv(ENV_PRESETS["baseline"]),
        train_seed=42,
        n_episodes=5,
        greedy=True,
        condition="baseline",
    )
    run2 = evaluate_frozen_agent(
        dp_agent,
        GridQuestEnv(ENV_PRESETS["baseline"]),
        train_seed=42,
        n_episodes=5,
        greedy=True,
        condition="baseline",
    )

    assert len(run1) == 5
    assert run1 == run2

    for ep_idx, rec in enumerate(run1):
        assert tuple(rec.keys()) == RAW_EPISODE_COLUMNS
        assert rec["agent"] == "value_iteration"
        assert rec["train_seed"] == 42
        assert rec["condition"] == "baseline"
        assert rec["ep_idx"] == ep_idx
        assert rec["eval_seed"] == make_eval_seed(42, ep_idx)
        assert rec["total_reward"] == pytest.approx(15.40)
        assert 1 <= rec["steps"] <= 60
        assert rec["steps"] == 18
        assert rec["success"] is True
        assert rec["hit_hazard"] is False
        assert 0 <= rec["coins_collected"] <= 3
        assert rec["coins_collected"] == 3

    success_rate = sum(r["success"] for r in run1) / len(run1)
    assert 0.0 <= success_rate <= 1.0


def test_evaluate_frozen_agent_enforces_greedy_and_distinct_eval_seeds() -> None:
    spy = _SpyAgent()
    env = GridQuestEnv(ENV_PRESETS["baseline"])

    records = evaluate_frozen_agent(spy, env, train_seed=101, n_episodes=5, greedy=True)

    assert len(records) == 5
    assert spy.greedy_calls and all(flag is True for flag in spy.greedy_calls)
    eval_seeds = [rec["eval_seed"] for rec in records]
    assert eval_seeds == [make_eval_seed(101, i) for i in range(5)]
    assert len(set(eval_seeds)) == 5
    assert 101 not in eval_seeds
    assert all(rec["hit_hazard"] is True and rec["success"] is False for rec in records)

    with pytest.raises(ValueError, match="n_episodes"):
        evaluate_frozen_agent(spy, env, train_seed=101, n_episodes=0)
    with pytest.raises(ValueError, match="n_episodes"):
        evaluate_frozen_agent(spy, env, train_seed=101, n_episodes=101)
    with pytest.raises(ValueError, match="n_episodes"):
        evaluate_frozen_agent(spy, env, train_seed=101, n_episodes=False)


def test_summarize_baseline_results_and_markdown_schema(tmp_path: Path) -> None:
    raw_records = [
        # Seed 42: mean reward = 10.0, success_rate = 1.0
        {
            "agent": "q_learning",
            "train_seed": 42,
            "condition": "baseline",
            "ep_idx": 0,
            "eval_seed": make_eval_seed(42, 0),
            "total_reward": 8.0,
            "steps": 10,
            "success": True,
            "hit_hazard": False,
            "coins_collected": 2,
        },
        {
            "agent": "q_learning",
            "train_seed": 42,
            "condition": "baseline",
            "ep_idx": 1,
            "eval_seed": make_eval_seed(42, 1),
            "total_reward": 12.0,
            "steps": 14,
            "success": True,
            "hit_hazard": False,
            "coins_collected": 3,
        },
        # Seed 101: mean reward = 14.0, success_rate = 0.5
        {
            "agent": "q_learning",
            "train_seed": 101,
            "condition": "baseline",
            "ep_idx": 0,
            "eval_seed": make_eval_seed(101, 0),
            "total_reward": 14.0,
            "steps": 18,
            "success": True,
            "hit_hazard": False,
            "coins_collected": 3,
        },
        {
            "agent": "q_learning",
            "train_seed": 101,
            "condition": "baseline",
            "ep_idx": 1,
            "eval_seed": make_eval_seed(101, 1),
            "total_reward": 14.0,
            "steps": 20,
            "success": False,
            "hit_hazard": True,
            "coins_collected": 1,
        },
    ]
    train_meta = {
        "q_learning": [
            {"train_seed": 42, "train_time_sec": 1.0, "train_budget": "5,000 episodes"},
            {"train_seed": 101, "train_time_sec": 3.0, "train_budget": "5,000 episodes"},
        ]
    }

    summary_df = summarize_baseline_results(raw_records, train_meta, gamma=0.99)
    assert tuple(summary_df.columns) == SUMMARY_COLUMNS
    assert len(summary_df) == 1

    row = summary_df.iloc[0]
    assert row["agent"] == "q_learning"
    assert row["n_seeds"] == 2
    assert row["n_episodes_per_seed"] == 2
    assert row["total_episodes"] == 4
    assert row["gamma"] == pytest.approx(0.99)
    assert row["reward_seed_mean"] == pytest.approx(12.0)
    assert row["reward_seed_std"] == pytest.approx(float(np.std([10.0, 14.0], ddof=1)))
    assert row["reward_ep_mean"] == pytest.approx(12.0)
    assert row["reward_ep_std"] == pytest.approx(float(np.std([8.0, 12.0, 14.0, 14.0], ddof=1)))
    assert row["success_rate_seed_mean"] == pytest.approx(0.75)
    assert row["train_time_sec_mean"] == pytest.approx(2.0)
    assert row["train_time_sec_std"] == pytest.approx(float(np.std([1.0, 3.0], ddof=1)))

    csv_path = tmp_path / "baseline_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    reloaded = pd.read_csv(csv_path)
    assert tuple(reloaded.columns) == SUMMARY_COLUMNS
    assert reloaded["gamma"].iloc[0] == pytest.approx(0.99)

    md = format_baseline_summary_markdown(summary_df)
    assert "gamma = 0.99" in md
    assert "`q_learning`" in md


def test_run_baseline_suite_end_to_end_smoke(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        train_seeds=(42, 101),
        eval_episodes_per_seed=5,
        gamma=0.99,
        output_dir=tmp_path / "experiments",
    )
    fig_dir = tmp_path / "figures"
    before_figs = set(plt.get_fignums())

    result = run_baseline_suite(
        output_dir=cfg.output_dir,
        figures_dir=fig_dir,
        config=cfg,
        agent_kwargs={
            "td": {"n_episodes": 20},
            "pg": {"n_episodes": 20},
        },
        generate_figures=True,
        gif_fps=4,
        gif_dpi=75,
    )

    assert set(plt.get_fignums()) == before_figs
    assert result["raw_csv_path"].exists()
    assert result["summary_csv_path"].exists()
    assert result["summary_md_path"].exists()
    assert result["curves_json_path"].exists()

    raw_df = pd.read_csv(result["raw_csv_path"])
    assert len(raw_df) == 3 * 2 * 5
    assert tuple(raw_df.columns) == RAW_EPISODE_COLUMNS

    summary_df = pd.read_csv(result["summary_csv_path"])
    assert len(summary_df) == 3
    assert set(summary_df["agent"]) == {"value_iteration", "q_learning", "reinforce"}
    assert (summary_df["gamma"] == 0.99).all()
    dp_row = summary_df[summary_df["agent"] == "value_iteration"].iloc[0]
    assert dp_row["reward_seed_mean"] == pytest.approx(15.40)
    assert dp_row["success_rate_seed_mean"] == pytest.approx(1.0)

    curves_data = json.loads(result["curves_json_path"].read_text(encoding="utf-8"))
    assert curves_data["gamma"] == pytest.approx(0.99)
    assert curves_data["train_seeds"] == [42, 101]

    for key in ("dp", "td", "pg"):
        for seed in (42, 101):
            ckpt = cfg.output_dir / "checkpoints" / f"{key}_seed{seed}.npz"
            assert ckpt.exists()
            assert 0 < ckpt.stat().st_size < 32_768

    for fname in (
        "fig_learning_curves.png",
        "fig_dp_bellman_residuals.png",
        "fig_dp_value_heatmap_mask0.png",
        "demo_dp_baseline.gif",
        "demo_td_baseline.gif",
        "demo_pg_baseline.gif",
    ):
        fpath = fig_dir / fname
        assert fpath.exists()
        assert fpath.stat().st_size > 0
