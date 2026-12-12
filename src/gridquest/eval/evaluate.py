"""Unified 5-seed baseline training and held-out frozen-policy evaluation runner (Issue #8).

Trains all three RL agent families (Value Iteration, Q-Learning, and Tabular
Softmax REINFORCE with Baseline) on ``ENV_PRESETS["baseline"]`` under the exact
same ``gamma = ExperimentConfig.gamma`` (0.99) across all 5 canonical
``TRAIN_SEEDS``, freezes each learned policy into ``.npz`` checkpoints,
evaluates 100 dedicated held-out episodes per seed (500 per agent), exports
raw/summary CSV + Markdown tables + training curves JSON, and generates the
core baseline figures and seed-42 animated GIF demos.

Run headless via::

    MPLBACKEND=Agg python -m gridquest.eval.evaluate
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gridquest.agents import (
    EVAL_EPISODES_PER_SEED,
    BaseAgent,
    ExperimentConfig,
    QLearningAgent,
    ReinforceAgent,
    ValueIterationAgent,
    make_eval_seed,
    make_rng,
    validate_policy,
    validate_train_metrics,
)
from gridquest.env import ENV_PRESETS, GridQuestEnv
from gridquest.viz import (
    plot_convergence,
    plot_learning_curves,
    plot_value_heatmap,
    record_episode_gif,
)

RAW_EPISODE_COLUMNS: tuple[str, ...] = (
    "agent",
    "train_seed",
    "condition",
    "ep_idx",
    "eval_seed",
    "total_reward",
    "steps",
    "success",
    "hit_hazard",
    "coins_collected",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "agent",
    "n_seeds",
    "n_episodes_per_seed",
    "total_episodes",
    "gamma",
    "train_budget",
    "reward_seed_mean",
    "reward_seed_std",
    "success_rate_seed_mean",
    "success_rate_seed_std",
    "hazard_rate_seed_mean",
    "hazard_rate_seed_std",
    "coins_seed_mean",
    "coins_seed_std",
    "steps_seed_mean",
    "steps_seed_std",
    "reward_ep_mean",
    "reward_ep_std",
    "success_rate_ep_mean",
    "hazard_rate_ep_mean",
    "coins_ep_mean",
    "coins_ep_std",
    "steps_ep_mean",
    "steps_ep_std",
    "train_time_sec_mean",
    "train_time_sec_std",
)


@dataclass(frozen=True)
class AgentSpec:
    """Declarative specification for one agent family in the baseline suite."""

    key: str
    agent_cls: type[BaseAgent]
    display_name: str


DEFAULT_AGENT_SPECS: tuple[AgentSpec, ...] = (
    AgentSpec(key="dp", agent_cls=ValueIterationAgent, display_name="Value Iteration (DP)"),
    AgentSpec(key="td", agent_cls=QLearningAgent, display_name="Q-Learning (TD)"),
    AgentSpec(key="pg", agent_cls=ReinforceAgent, display_name="Softmax REINFORCE (PG)"),
)


def _safe_std(values: Sequence[float] | np.ndarray) -> float:
    """Sample standard deviation (``ddof=1``), returning ``0.0`` for a single sample."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def _describe_train_budget(agent: BaseAgent, metrics: Mapping[str, Any]) -> str:
    """Summarize the algorithm-specific training budget recorded for ``agent``."""
    if isinstance(agent, ValueIterationAgent):
        n_iters = int(metrics.get("n_iterations", len(metrics["convergence_curve"])))
        return f"{n_iters} sweeps (theta={agent.theta:g})"
    n_eps = int(getattr(agent, "n_episodes", len(metrics["convergence_curve"])))
    return f"{n_eps:,} episodes"


def evaluate_frozen_agent(
    agent: BaseAgent,
    env: GridQuestEnv,
    train_seed: int,
    n_episodes: int = EVAL_EPISODES_PER_SEED,
    greedy: bool = True,
    condition: str = "baseline",
) -> list[dict[str, Any]]:
    """Evaluate a frozen ``agent`` on ``n_episodes`` dedicated held-out episodes.

    Uses ``make_eval_seed(train_seed, ep_idx)`` for every episode so held-out
    evaluation streams never overlap training seeds and remain 100% paired and
    reproducible across algorithms.
    """
    if isinstance(n_episodes, bool) or not isinstance(n_episodes, int):
        raise ValueError(f"n_episodes must be an int, got {n_episodes!r}.")
    if not (1 <= n_episodes <= EVAL_EPISODES_PER_SEED):
        raise ValueError(
            f"n_episodes must be in [1, {EVAL_EPISODES_PER_SEED}], got {n_episodes}."
        )

    records: list[dict[str, Any]] = []
    for ep_idx in range(n_episodes):
        eval_seed = make_eval_seed(train_seed, ep_idx)
        rng = make_rng(eval_seed)
        state, info = env.reset(seed=eval_seed)

        total_reward = 0.0
        steps = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = int(agent.select_action(state, greedy=greedy, rng=rng))
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1

        coin_mask = int(info.get("coin_mask", 0))
        records.append(
            {
                "agent": agent.name,
                "train_seed": int(train_seed),
                "condition": condition,
                "ep_idx": ep_idx,
                "eval_seed": int(eval_seed),
                "total_reward": float(total_reward),
                "steps": int(steps),
                "success": bool(info.get("success", False)),
                "hit_hazard": bool(info.get("hit_hazard", False)),
                "coins_collected": coin_mask.bit_count(),
            }
        )

    return records


def summarize_baseline_results(
    raw_records: Sequence[dict[str, Any]],
    train_metadata: Mapping[str, Sequence[Mapping[str, Any]]],
    gamma: float,
) -> pd.DataFrame:
    """Aggregate raw held-out episode records into per-agent seed and episode summaries."""
    if not raw_records:
        raise ValueError("raw_records must be non-empty.")

    raw_df = pd.DataFrame(raw_records, columns=list(RAW_EPISODE_COLUMNS))
    canonical_order = [spec.agent_cls.name for spec in DEFAULT_AGENT_SPECS]
    present_agents = list(dict.fromkeys(raw_df["agent"].tolist()))
    ordered_agents = [a for a in canonical_order if a in present_agents] + [
        a for a in present_agents if a not in canonical_order
    ]

    summary_rows: list[dict[str, Any]] = []
    for agent_name in ordered_agents:
        agent_df = raw_df[raw_df["agent"] == agent_name]
        per_seed = (
            agent_df.groupby("train_seed", sort=True)
            .agg(
                reward_mean=("total_reward", "mean"),
                success_rate=("success", "mean"),
                hazard_rate=("hit_hazard", "mean"),
                coins_mean=("coins_collected", "mean"),
                steps_mean=("steps", "mean"),
                n_episodes=("ep_idx", "count"),
            )
            .reset_index()
        )

        meta_entries = list(train_metadata.get(agent_name, ()))
        train_times = [float(entry["train_time_sec"]) for entry in meta_entries]
        budgets = list(dict.fromkeys(str(entry["train_budget"]) for entry in meta_entries))
        train_budget = "; ".join(budgets) if budgets else "unknown"

        n_seeds = int(len(per_seed))
        n_ep_per_seed = int(per_seed["n_episodes"].iloc[0]) if n_seeds > 0 else 0
        total_episodes = int(len(agent_df))

        summary_rows.append(
            {
                "agent": agent_name,
                "n_seeds": n_seeds,
                "n_episodes_per_seed": n_ep_per_seed,
                "total_episodes": total_episodes,
                "gamma": float(gamma),
                "train_budget": train_budget,
                "reward_seed_mean": float(per_seed["reward_mean"].mean()),
                "reward_seed_std": _safe_std(per_seed["reward_mean"].to_numpy()),
                "success_rate_seed_mean": float(per_seed["success_rate"].mean()),
                "success_rate_seed_std": _safe_std(per_seed["success_rate"].to_numpy()),
                "hazard_rate_seed_mean": float(per_seed["hazard_rate"].mean()),
                "hazard_rate_seed_std": _safe_std(per_seed["hazard_rate"].to_numpy()),
                "coins_seed_mean": float(per_seed["coins_mean"].mean()),
                "coins_seed_std": _safe_std(per_seed["coins_mean"].to_numpy()),
                "steps_seed_mean": float(per_seed["steps_mean"].mean()),
                "steps_seed_std": _safe_std(per_seed["steps_mean"].to_numpy()),
                "reward_ep_mean": float(agent_df["total_reward"].mean()),
                "reward_ep_std": _safe_std(agent_df["total_reward"].to_numpy()),
                "success_rate_ep_mean": float(agent_df["success"].mean()),
                "hazard_rate_ep_mean": float(agent_df["hit_hazard"].mean()),
                "coins_ep_mean": float(agent_df["coins_collected"].mean()),
                "coins_ep_std": _safe_std(agent_df["coins_collected"].to_numpy()),
                "steps_ep_mean": float(agent_df["steps"].mean()),
                "steps_ep_std": _safe_std(agent_df["steps"].to_numpy()),
                "train_time_sec_mean": float(np.mean(train_times)) if train_times else 0.0,
                "train_time_sec_std": _safe_std(train_times) if train_times else 0.0,
            }
        )

    return pd.DataFrame(summary_rows, columns=list(SUMMARY_COLUMNS))


def format_baseline_summary_markdown(summary_df: pd.DataFrame) -> str:
    """Format ``summary_df`` into a clean Markdown table ready for Report Section 5."""
    if summary_df.empty:
        raise ValueError("summary_df must be non-empty.")

    gamma = float(summary_df["gamma"].iloc[0])
    n_seeds = int(summary_df["n_seeds"].iloc[0])
    n_ep = int(summary_df["n_episodes_per_seed"].iloc[0])
    total_ep = int(summary_df["total_episodes"].iloc[0])

    lines = [
        f"# Baseline Held-Out Evaluation Summary (`gamma = {gamma:.2f}`)",
        "",
        (
            f"All policies were trained exclusively on `ENV_PRESETS[\"baseline\"]` across "
            f"**{n_seeds} seeds**, frozen, and evaluated on **{n_ep} held-out episodes per seed** "
            f"(**{total_ep} episodes per agent**, `greedy=True`). Standard deviations use sample "
            f"std (`ddof=1`)."
        ),
        "",
        (
            "| Agent | Gamma | Budget | Eval Eps | Reward (Seed Mean ± Std) | "
            "Reward (All-Ep Mean ± Std) | Success Rate (Seed Mean ± Std) | "
            "Hazard Rate | Coins (Mean) | Steps (Mean) | Train Time (s) |"
        ),
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['agent']}` | {row['gamma']:.2f} | {row['train_budget']} | "
            f"{int(row['total_episodes'])} | "
            f"{row['reward_seed_mean']:.2f} ± {row['reward_seed_std']:.2f} | "
            f"{row['reward_ep_mean']:.2f} ± {row['reward_ep_std']:.2f} | "
            f"{100.0 * row['success_rate_seed_mean']:.1f}% ± "
            f"{100.0 * row['success_rate_seed_std']:.1f}% | "
            f"{100.0 * row['hazard_rate_seed_mean']:.1f}% | "
            f"{row['coins_seed_mean']:.2f} | "
            f"{row['steps_seed_mean']:.2f} | "
            f"{row['train_time_sec_mean']:.3f} ± {row['train_time_sec_std']:.3f} |"
        )

    lines.append("")
    return "\n".join(lines)


def _save_baseline_figures(
    figures_dir: Path,
    gamma: float,
    dp_agent: ValueIterationAgent | None,
    dp_residuals: Sequence[float] | None,
    dp_baseline_return: float | None,
    learning_curves: Mapping[str, list[list[float]]],
    seed42_agents: Mapping[str, tuple[AgentSpec, BaseAgent]],
    demo_seed: int,
    gif_fps: int,
    gif_dpi: int,
) -> list[Path]:
    """Generate the 3 analytical baseline PNGs and 3 seed-42 animated GIF demos."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. TD & PG mean +/- std learning curves + DP optimal dashed reference
    if learning_curves:
        ref_label = (
            f"DP optimal baseline (gamma={gamma:.2f}, R={dp_baseline_return:.2f})"
            if dp_baseline_return is not None
            else None
        )
        fig, _ = plot_learning_curves(
            learning_curves,
            smooth=100,
            xlabel="Training episode",
            ylabel="Episode return (100-ep moving average)",
            title=f"Baseline Training Learning Curves (5 seeds, gamma={gamma:.2f})",
            reference_value=dp_baseline_return,
            reference_label=ref_label,
        )
        try:
            lc_path = figures_dir / "fig_learning_curves.png"
            fig.savefig(lc_path, dpi=150, bbox_inches="tight")
            generated.append(lc_path)
        finally:
            plt.close(fig)

    # 2. DP Bellman residual convergence (log-scale y-axis)
    if dp_residuals is not None and len(dp_residuals) > 0:
        theta = dp_agent.theta if dp_agent is not None else 1e-8
        fig, _ = plot_convergence(
            dp_residuals,
            theta=theta,
            title=f"Value Iteration Bellman Residual Convergence (gamma={gamma:.2f})",
        )
        try:
            res_path = figures_dir / "fig_dp_bellman_residuals.png"
            fig.savefig(res_path, dpi=150, bbox_inches="tight")
            generated.append(res_path)
        finally:
            plt.close(fig)

    # 3. DP V*(r, c, mask=0) 6x6 heatmap with greedy policy arrows
    if dp_agent is not None:
        fig, _ = plot_value_heatmap(
            dp_agent.V,
            policy=dp_agent.get_policy(),
            coin_mask=0,
            title=f"Value Iteration V*(r, c, mask=0) & Greedy Policy (gamma={gamma:.2f})",
        )
        try:
            hm_path = figures_dir / "fig_dp_value_heatmap_mask0.png"
            fig.savefig(hm_path, dpi=150, bbox_inches="tight")
            generated.append(hm_path)
        finally:
            plt.close(fig)

    # 4. Seed-42 frozen greedy animated GIF demos
    demo_env = GridQuestEnv(ENV_PRESETS["baseline"])
    for key, (spec, agent) in seed42_agents.items():
        gif_path = figures_dir / f"demo_{key}_baseline.gif"
        record_episode_gif(
            env=demo_env,
            agent=agent,
            save_path=gif_path,
            seed=demo_seed,
            greedy=True,
            fps=gif_fps,
            title=f"{spec.display_name} — Baseline (seed {demo_seed})",
            dpi=gif_dpi,
        )
        generated.append(gif_path)

    return generated


def run_baseline_suite(
    output_dir: Path | str = Path("experiments"),
    figures_dir: Path | str = Path("report/figures"),
    config: ExperimentConfig | None = None,
    agent_specs: Sequence[AgentSpec] = DEFAULT_AGENT_SPECS,
    agent_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    generate_figures: bool = True,
    gif_fps: int = 4,
    gif_dpi: int = 85,
) -> dict[str, Any]:
    """Train, checkpoint, evaluate, summarize, and plot all baseline agents.

    Reads ``gamma = cfg.gamma`` (0.99 by default) from ``ExperimentConfig`` and
    passes ``gamma=cfg.gamma`` explicitly to every agent so all three RL
    families optimize the identical discounted MDP.
    """
    cfg = config if config is not None else ExperimentConfig()
    out_root = Path(output_dir)
    checkpoints_dir = out_root / "checkpoints"
    results_dir = out_root / "results"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_records: list[dict[str, Any]] = []
    train_metadata: dict[str, list[dict[str, Any]]] = {}
    training_curves_payload: dict[str, Any] = {
        "gamma": float(cfg.gamma),
        "train_seeds": list(cfg.train_seeds),
        "eval_episodes_per_seed": int(cfg.eval_episodes_per_seed),
        "agents": {},
    }
    learning_curves_for_plot: dict[str, list[list[float]]] = {}
    dp_agent_ref: ValueIterationAgent | None = None
    dp_residuals_ref: list[float] | None = None
    seed42_agents: dict[str, tuple[AgentSpec, BaseAgent]] = {}
    demo_seed = int(cfg.train_seeds[0])

    for spec in agent_specs:
        extra_kwargs = dict(agent_kwargs.get(spec.key, {})) if agent_kwargs else {}
        extra_kwargs["gamma"] = float(cfg.gamma)
        agent_name = spec.agent_cls.name
        train_metadata[agent_name] = []
        per_seed_curves: dict[str, Any] = {}
        curves_list: list[list[float]] = []

        for seed in cfg.train_seeds:
            train_env = GridQuestEnv(ENV_PRESETS["baseline"])
            agent = spec.agent_cls(**extra_kwargs)
            metrics = agent.train(train_env, seed=seed)
            validate_train_metrics(metrics)
            validate_policy(agent.get_policy())

            ckpt_path = checkpoints_dir / f"{spec.key}_seed{seed}.npz"
            agent.save(ckpt_path)

            budget_str = _describe_train_budget(agent, metrics)
            curve = [round(float(x), 6) for x in metrics["convergence_curve"]]
            train_entry: dict[str, Any] = {
                "train_seed": int(seed),
                "train_time_sec": float(metrics["train_time_sec"]),
                "train_budget": budget_str,
                "checkpoint": str(ckpt_path),
            }
            if "n_iterations" in metrics:
                train_entry["n_iterations"] = int(metrics["n_iterations"])
            if "converged" in metrics:
                train_entry["converged"] = bool(metrics["converged"])
            train_metadata[agent_name].append(train_entry)

            per_seed_curves[str(seed)] = {
                "train_time_sec": float(metrics["train_time_sec"]),
                "train_budget": budget_str,
                "convergence_curve": curve,
            }
            curves_list.append(curve)

            eval_env = GridQuestEnv(ENV_PRESETS["baseline"])
            ep_records = evaluate_frozen_agent(
                agent=agent,
                env=eval_env,
                train_seed=seed,
                n_episodes=cfg.eval_episodes_per_seed,
                greedy=True,
                condition="baseline",
            )
            raw_records.extend(ep_records)

            if seed == demo_seed:
                seed42_agents[spec.key] = (spec, agent)
                if isinstance(agent, ValueIterationAgent):
                    dp_agent_ref = agent
                    dp_residuals_ref = curve

        training_curves_payload["agents"][agent_name] = {
            "key": spec.key,
            "display_name": spec.display_name,
            "seeds": per_seed_curves,
        }
        if spec.key in {"td", "pg"}:
            learning_curves_for_plot[agent_name] = curves_list

    raw_df = pd.DataFrame(raw_records, columns=list(RAW_EPISODE_COLUMNS))
    summary_df = summarize_baseline_results(
        raw_records=raw_records,
        train_metadata=train_metadata,
        gamma=cfg.gamma,
    )
    summary_md = format_baseline_summary_markdown(summary_df)

    raw_csv_path = results_dir / "baseline_raw.csv"
    summary_csv_path = results_dir / "baseline_summary.csv"
    summary_md_path = results_dir / "baseline_summary.md"
    curves_json_path = results_dir / "baseline_training_curves.json"

    raw_df.to_csv(raw_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    summary_md_path.write_text(summary_md, encoding="utf-8")
    curves_json_path.write_text(
        json.dumps(training_curves_payload, separators=(",", ":")),
        encoding="utf-8",
    )

    generated_figures: list[Path] = []
    if generate_figures:
        dp_rows = summary_df[summary_df["agent"] == ValueIterationAgent.name]
        dp_return = float(dp_rows["reward_seed_mean"].iloc[0]) if not dp_rows.empty else None
        generated_figures = _save_baseline_figures(
            figures_dir=Path(figures_dir),
            gamma=cfg.gamma,
            dp_agent=dp_agent_ref,
            dp_residuals=dp_residuals_ref,
            dp_baseline_return=dp_return,
            learning_curves=learning_curves_for_plot,
            seed42_agents=seed42_agents,
            demo_seed=demo_seed,
            gif_fps=gif_fps,
            gif_dpi=gif_dpi,
        )

    return {
        "raw_df": raw_df,
        "summary_df": summary_df,
        "summary_md": summary_md,
        "raw_csv_path": raw_csv_path,
        "summary_csv_path": summary_csv_path,
        "summary_md_path": summary_md_path,
        "curves_json_path": curves_json_path,
        "figures": generated_figures,
    }


def main() -> None:
    """CLI entry point for ``python -m gridquest.eval.evaluate``."""
    result = run_baseline_suite()
    print(result["summary_md"])


if __name__ == "__main__":
    main()
