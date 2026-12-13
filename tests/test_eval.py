"""Fast, deterministic headless unit tests for baseline evaluation (Issue #8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import gridquest.eval.evaluate as eval_module
from gridquest.agents import (
    N_ACTIONS,
    N_STATES,
    BaseAgent,
    ExperimentConfig,
    ValueIterationAgent,
    make_eval_seed,
    make_rng,
)
from gridquest.env import ACTION_DOWN, ACTION_RIGHT, ENV_PRESETS, EnvConfig, GridQuestEnv
from gridquest.eval import (
    DEFAULT_AGENT_SPECS,
    RAW_EPISODE_COLUMNS,
    ROBUSTNESS_SUMMARY_COLUMNS,
    SUMMARY_COLUMNS,
    AgentSpec,
    compute_ci95,
    evaluate_frozen_agent,
    evaluate_with_freeze_guard,
    format_baseline_summary_markdown,
    run_baseline_suite,
    run_robustness_suite,
    summarize_baseline_results,
    validate_single_factor_variants,
)


class _SpyAgent(BaseAgent):
    """Lightweight BaseAgent spy that logs greedy flags, RNG draws, and plays a short path."""

    name = "spy_agent"

    def __init__(self, gamma: float = 0.99) -> None:
        self.gamma = gamma
        self.greedy_calls: list[bool] = []
        self.first_rng_draws: list[int] = []
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)
        self._actions = [ACTION_DOWN, ACTION_DOWN, ACTION_RIGHT, ACTION_RIGHT]  # hits H1=(2,2)
        self._step = 0

    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        return {"train_time_sec": 0.001, "convergence_curve": [1.0, 1e-7, 1e-9, 0.0]}

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        self.greedy_calls.append(greedy)
        if state == 0:
            self._step = 0
            if rng is not None:
                self.first_rng_draws.append(int(rng.integers(0, 2**32)))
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


class _RecordingEnv(GridQuestEnv):
    """GridQuestEnv wrapper that records every seed passed to ``reset()``."""

    def __init__(self) -> None:
        super().__init__(ENV_PRESETS["baseline"])
        self.reset_seeds: list[int | None] = []

    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        self.reset_seeds.append(seed)
        return super().reset(seed=seed)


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

    records = evaluate_frozen_agent(
        spy, env, train_seed=101, n_episodes=5, greedy=True, agent_id="custom_spy"
    )

    assert len(records) == 5
    assert all(rec["agent"] == "custom_spy" for rec in records)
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


def test_evaluate_frozen_agent_spawns_independent_env_and_agent_seeds() -> None:
    env1, env2 = _RecordingEnv(), _RecordingEnv()
    spy1, spy2 = _SpyAgent(), _SpyAgent()

    rec1 = evaluate_frozen_agent(spy1, env1, train_seed=42, n_episodes=4, greedy=True)
    rec2 = evaluate_frozen_agent(spy2, env2, train_seed=42, n_episodes=4, greedy=True)

    # Full determinism on repeated runs
    assert rec1 == rec2
    assert env1.reset_seeds == env2.reset_seeds
    assert spy1.first_rng_draws == spy2.first_rng_draws

    for ep_idx, rec in enumerate(rec1):
        eval_seed = rec["eval_seed"]
        env_seed = env1.reset_seeds[ep_idx]
        assert env_seed is not None
        assert env_seed != eval_seed
        # Agent RNG must not share the env_seed or raw eval_seed stream
        env_first_draw = int(make_rng(env_seed).integers(0, 2**32))
        raw_first_draw = int(make_rng(eval_seed).integers(0, 2**32))
        assert spy1.first_rng_draws[ep_idx] != env_first_draw
        assert spy1.first_rng_draws[ep_idx] != raw_first_draw


def test_summarize_baseline_results_and_markdown_schema(tmp_path: Path) -> None:
    raw_records = [
        {
            "agent": "td",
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
            "agent": "td",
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
        {
            "agent": "td",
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
            "agent": "td",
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
        "td": [
            {"train_seed": 42, "train_time_sec": 1.0, "train_budget": "5,000 episodes"},
            {"train_seed": 101, "train_time_sec": 3.0, "train_budget": "5,000 episodes"},
        ]
    }

    summary_df = summarize_baseline_results(raw_records, train_meta, gamma=0.99)
    assert tuple(summary_df.columns) == SUMMARY_COLUMNS
    assert len(summary_df) == 1

    row = summary_df.iloc[0]
    assert row["agent"] == "td"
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
    assert "**2 seeds**" in md
    assert "`td`" in md


def test_format_baseline_summary_markdown_handles_non_uniform_counts() -> None:
    non_uniform_df = pd.DataFrame(
        [
            {
                "agent": "dp",
                "n_seeds": 5,
                "n_episodes_per_seed": 100,
                "total_episodes": 500,
                "gamma": 0.99,
                "train_budget": "20 sweeps",
                "reward_seed_mean": 15.40,
                "reward_seed_std": 0.0,
                "success_rate_seed_mean": 1.0,
                "success_rate_seed_std": 0.0,
                "hazard_rate_seed_mean": 0.0,
                "hazard_rate_seed_std": 0.0,
                "coins_seed_mean": 3.0,
                "coins_seed_std": 0.0,
                "steps_seed_mean": 18.0,
                "steps_seed_std": 0.0,
                "reward_ep_mean": 15.40,
                "reward_ep_std": 0.0,
                "success_rate_ep_mean": 1.0,
                "hazard_rate_ep_mean": 0.0,
                "coins_ep_mean": 3.0,
                "coins_ep_std": 0.0,
                "steps_ep_mean": 18.0,
                "steps_ep_std": 0.0,
                "train_time_sec_mean": 0.02,
                "train_time_sec_std": 0.0,
            },
            {
                "agent": "td",
                "n_seeds": 3,
                "n_episodes_per_seed": 50,
                "total_episodes": 150,
                "gamma": 0.99,
                "train_budget": "5,000 episodes",
                "reward_seed_mean": 14.00,
                "reward_seed_std": 0.5,
                "success_rate_seed_mean": 0.95,
                "success_rate_seed_std": 0.02,
                "hazard_rate_seed_mean": 0.05,
                "hazard_rate_seed_std": 0.02,
                "coins_seed_mean": 2.5,
                "coins_seed_std": 0.1,
                "steps_seed_mean": 16.0,
                "steps_seed_std": 1.0,
                "reward_ep_mean": 14.00,
                "reward_ep_std": 0.6,
                "success_rate_ep_mean": 0.95,
                "hazard_rate_ep_mean": 0.05,
                "coins_ep_mean": 2.5,
                "coins_ep_std": 0.2,
                "steps_ep_mean": 16.0,
                "steps_ep_std": 1.2,
                "train_time_sec_mean": 2.5,
                "train_time_sec_std": 0.1,
            },
        ],
        columns=list(SUMMARY_COLUMNS),
    )

    md = format_baseline_summary_markdown(non_uniform_df)
    assert "**5 seeds**" not in md
    assert "**100 held-out episodes per seed**" not in md
    assert "Per-agent seed and episode counts" in md
    assert "| `dp` | 0.99 | 20 sweeps | 5 | 100 | 500 |" in md
    assert "| `td` | 0.99 | 5,000 episodes | 3 | 50 | 150 |" in md


def test_run_baseline_suite_respects_config_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_out = tmp_path / "custom_run"
    cfg = ExperimentConfig(
        train_seeds=(42,),
        eval_episodes_per_seed=2,
        gamma=0.99,
        output_dir=custom_out,
    )

    result = run_baseline_suite(
        config=cfg,
        agent_specs=(DEFAULT_AGENT_SPECS[0],),
        generate_figures=False,
    )

    assert not (tmp_path / "experiments").exists()
    assert result["raw_csv_path"] == custom_out / "results" / "baseline_raw.csv"
    assert result["summary_csv_path"] == custom_out / "results" / "baseline_summary.csv"
    assert (custom_out / "checkpoints" / "dp_seed42.npz").exists()


def test_run_baseline_suite_distinguishes_same_cls_specs_and_rejects_duplicates(
    tmp_path: Path,
) -> None:
    cfg = ExperimentConfig(
        train_seeds=(42,),
        eval_episodes_per_seed=2,
        gamma=0.99,
        output_dir=tmp_path / "exp",
    )
    specs = (
        AgentSpec(key="dp_a", agent_cls=ValueIterationAgent, display_name="DP A"),
        AgentSpec(key="dp_b", agent_cls=ValueIterationAgent, display_name="DP B"),
    )

    result = run_baseline_suite(
        config=cfg,
        agent_specs=specs,
        generate_figures=False,
    )

    summary_df = pd.read_csv(result["summary_csv_path"])
    assert list(summary_df["agent"]) == ["dp_a", "dp_b"]
    curves_data = json.loads(result["curves_json_path"].read_text(encoding="utf-8"))
    assert set(curves_data["agents"].keys()) == {"dp_a", "dp_b"}
    assert (cfg.output_dir / "checkpoints" / "dp_a_seed42.npz").exists()
    assert (cfg.output_dir / "checkpoints" / "dp_b_seed42.npz").exists()

    dup_specs = (
        AgentSpec(key="dp", agent_cls=ValueIterationAgent, display_name="DP 1"),
        AgentSpec(key="dp", agent_cls=ValueIterationAgent, display_name="DP 2"),
    )
    with pytest.raises(ValueError, match="Duplicate"):
        run_baseline_suite(config=cfg, agent_specs=dup_specs, generate_figures=False)


def test_convergence_curve_preserves_sub_micro_residuals_unrounded(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        train_seeds=(42,),
        eval_episodes_per_seed=2,
        gamma=0.99,
        output_dir=tmp_path / "exp",
    )
    specs = (AgentSpec(key="spy", agent_cls=_SpyAgent, display_name="Spy"),)

    result = run_baseline_suite(
        config=cfg,
        agent_specs=specs,
        generate_figures=False,
    )

    curves_data = json.loads(result["curves_json_path"].read_text(encoding="utf-8"))
    saved_curve = curves_data["agents"]["spy"]["seeds"]["42"]["convergence_curve"]
    assert saved_curve == [1.0, 1e-7, 1e-9, 0.0]


def test_demo_gif_uses_held_out_eval_seed_for_non_42_train_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded_calls: list[dict[str, Any]] = []

    def _fake_record_gif(**kwargs: Any) -> Path:
        recorded_calls.append(kwargs)
        target = Path(kwargs["save_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"GIF89a")
        return target

    monkeypatch.setattr(eval_module, "record_episode_gif", _fake_record_gif)

    cfg = ExperimentConfig(
        train_seeds=(77, 88),
        eval_episodes_per_seed=3,
        gamma=0.99,
        output_dir=tmp_path / "exp",
    )
    fig_dir = tmp_path / "figs"

    result = run_baseline_suite(
        config=cfg,
        figures_dir=fig_dir,
        agent_specs=(DEFAULT_AGENT_SPECS[0],),
        generate_figures=True,
    )

    expected_eval_seed = make_eval_seed(77, 0)
    assert result["demo_train_seed"] == 77
    assert result["demo_eval_seed"] == expected_eval_seed
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["seed"] == expected_eval_seed
    assert recorded_calls[0]["seed"] not in cfg.train_seeds
    assert "42" not in recorded_calls[0]["title"]
    assert "77" in recorded_calls[0]["title"]
    assert str(expected_eval_seed) in recorded_calls[0]["title"]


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
    assert list(summary_df["agent"]) == ["dp", "td", "pg"]
    assert (summary_df["gamma"] == 0.99).all()
    dp_row = summary_df[summary_df["agent"] == "dp"].iloc[0]
    assert dp_row["reward_seed_mean"] == pytest.approx(15.40)
    assert dp_row["success_rate_seed_mean"] == pytest.approx(1.0)

    curves_data = json.loads(result["curves_json_path"].read_text(encoding="utf-8"))
    assert curves_data["gamma"] == pytest.approx(0.99)
    assert curves_data["train_seeds"] == [42, 101]
    assert curves_data["demo_train_seed"] == 42
    assert curves_data["demo_eval_seed"] == make_eval_seed(42, 0)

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


class _NoTrainFrozenAgent(_SpyAgent):
    """Agent whose ``train()`` must never be called during robustness evaluation."""

    name = "no_train_frozen"

    def train(self, env: GridQuestEnv, seed: int, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("train() must never be invoked during frozen robustness evaluation.")


class _MutatingAgent(_SpyAgent):
    """Mock misbehaving agent that mutates its policy inside ``select_action()``."""

    name = "mutating_agent"

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        # Mutate a valid probability row during evaluation to trigger the freeze guard
        self._policy[0] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return super().select_action(state, greedy=greedy, rng=rng)


def test_compute_ci95_hand_calculation_and_zero_variance() -> None:
    values = [10.0, 12.0, 14.0, 16.0, 18.0]
    mean, std, halfwidth = compute_ci95(values)

    expected_std = float(np.sqrt(10.0))
    expected_hw = float(stats.t.ppf(0.975, df=4) * (expected_std / np.sqrt(5.0)))
    assert mean == pytest.approx(14.0)
    assert std == pytest.approx(expected_std)
    assert halfwidth == pytest.approx(expected_hw)

    # Zero-variance deterministic baseline must return 0.0 (never NaN)
    z_mean, z_std, z_hw = compute_ci95([15.4] * 5)
    assert z_mean == pytest.approx(15.4)
    assert z_std == 0.0
    assert z_hw == 0.0
    assert np.isfinite(z_hw)

    # Single sample returns 0.0 spread
    assert compute_ci95([7.5]) == (7.5, 0.0, 0.0)

    with pytest.raises(ValueError):
        compute_ci95([])
    with pytest.raises(ValueError):
        compute_ci95([1.0, float("nan")])


def test_validate_single_factor_variants_enforces_exact_one_field_diff() -> None:
    diffs = validate_single_factor_variants(ENV_PRESETS)
    assert set(diffs.keys()) == {
        "variant_start_shift",
        "variant_slip_shift",
        "variant_reward_shift",
    }
    assert list(diffs["variant_start_shift"].keys()) == ["start_mode"]
    assert list(diffs["variant_slip_shift"].keys()) == ["slip_prob"]
    assert list(diffs["variant_reward_shift"].keys()) == ["coin_reward"]

    two_factor = dict(ENV_PRESETS)
    two_factor["bad_two_factor"] = EnvConfig(
        name="bad_two_factor",
        start_mode="fixed",
        slip_prob=0.25,
        coin_reward=0.2,
    )
    with pytest.raises(ValueError, match="exactly 1"):
        validate_single_factor_variants(two_factor)

    zero_factor = dict(ENV_PRESETS)
    zero_factor["bad_zero_factor"] = EnvConfig(name="bad_zero_factor")
    with pytest.raises(ValueError, match="exactly 1"):
        validate_single_factor_variants(zero_factor)


def test_freeze_guard_blocks_mutation_and_never_calls_train(tmp_path: Path) -> None:
    env = GridQuestEnv(ENV_PRESETS["variant_slip_shift"])

    # (a) Valid frozen agent passes freeze guard and never invokes train()
    frozen = _NoTrainFrozenAgent()
    records = evaluate_with_freeze_guard(
        frozen, env, train_seed=42, n_episodes=3, condition="variant_slip_shift", agent_id="frozen"
    )
    assert len(records) == 3

    # Also verify run_robustness_suite never invokes train() on loaded checkpoints
    ckpt_dir = tmp_path / "checkpoints"
    frozen.save(ckpt_dir / "frozen_seed42.npz")
    cfg = ExperimentConfig(
        train_seeds=(42,),
        eval_episodes_per_seed=2,
        gamma=0.99,
        output_dir=tmp_path,
    )
    suite_res = run_robustness_suite(
        config=cfg,
        agent_specs=(AgentSpec("frozen", _NoTrainFrozenAgent, "Frozen"),),
        generate_figures=False,
    )
    assert suite_res["freeze_checks_passed"] == 4

    # (b) Mutating agent must fail the programmatic freeze guard with RuntimeError
    mutator = _MutatingAgent()
    with pytest.raises(RuntimeError, match="Freeze guard violated"):
        evaluate_with_freeze_guard(
            mutator,
            env,
            train_seed=42,
            n_episodes=2,
            condition="variant_slip_shift",
            agent_id="mutator",
        )


def test_run_robustness_suite_smoke_in_tmp_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    custom_out = tmp_path / "custom_robustness"
    ckpt_dir = custom_out / "checkpoints"
    fig_dir = tmp_path / "figs"

    # Pre-save 2-seed frozen checkpoints for DP and _NoTrainFrozenAgent
    dp_agent = ValueIterationAgent(gamma=0.99)
    dp_agent.train(GridQuestEnv(ENV_PRESETS["baseline"]), seed=42)
    frozen_agent = _NoTrainFrozenAgent()
    for seed in (42, 101):
        dp_agent.save(ckpt_dir / f"dp_seed{seed}.npz")
        frozen_agent.save(ckpt_dir / f"spy_seed{seed}.npz")

    cfg = ExperimentConfig(
        train_seeds=(42, 101),
        eval_episodes_per_seed=5,
        gamma=0.99,
        output_dir=custom_out,
    )
    specs = (
        AgentSpec(key="dp", agent_cls=ValueIterationAgent, display_name="DP"),
        AgentSpec(key="spy", agent_cls=_NoTrainFrozenAgent, display_name="Spy"),
    )
    before_figs = set(plt.get_fignums())

    result = run_robustness_suite(
        figures_dir=fig_dir,
        config=cfg,
        agent_specs=specs,
        generate_figures=True,
    )

    assert not (tmp_path / "experiments").exists()
    assert set(plt.get_fignums()) == before_figs
    assert result["freeze_checks_passed"] == 2 * 2 * 4

    assert result["variant_configs_path"].exists()
    assert result["seeds_json_path"].exists()
    assert result["raw_csv_path"].exists()
    assert result["summary_csv_path"].exists()
    assert result["summary_md_path"].exists()

    variant_cfg_json = json.loads(result["variant_configs_path"].read_text(encoding="utf-8"))
    assert variant_cfg_json["single_factor_validated"] is True
    assert set(variant_cfg_json["presets"].keys()) == set(ENV_PRESETS.keys())

    seeds_json = json.loads(result["seeds_json_path"].read_text(encoding="utf-8"))
    assert seeds_json["train_seeds"] == [42, 101]
    assert seeds_json["n_eval_episodes"] == 5
    assert seeds_json["gamma"] == pytest.approx(0.99)

    raw_df = pd.read_csv(result["raw_csv_path"])
    assert len(raw_df) == 2 * 2 * 4 * 5
    assert tuple(raw_df.columns) == RAW_EPISODE_COLUMNS

    summary_df = pd.read_csv(result["summary_csv_path"])
    assert len(summary_df) == 2 * 4
    assert tuple(summary_df.columns) == ROBUSTNESS_SUMMARY_COLUMNS
    dp_base = summary_df[
        (summary_df["agent"] == "dp") & (summary_df["condition"] == "baseline")
    ].iloc[0]
    assert dp_base["mean_return"] == pytest.approx(15.40)
    assert dp_base["ci95_return_halfwidth"] == 0.0
    assert dp_base["delta_return_vs_baseline"] == pytest.approx(0.0)
    assert dp_base["rank_by_return"] == 1

    for fname in (
        "fig_robustness_return_ci.png",
        "fig_robustness_success_ci.png",
        "fig_robustness_delta_heatmap.png",
    ):
        fpath = fig_dir / fname
        assert fpath.exists()
        assert fpath.stat().st_size > 0
