"""Zero-retraining 5-seed frozen-policy robustness benchmark across 4 conditions (Issue #9).

Loads the 15 baseline-trained checkpoints from Issue #8 (3 agents x 5 seeds)
without ever calling ``agent.train()``, programmatically verifies single-factor
environment shifts (Rubric 6.b) and bit-for-bit policy immutability across
every ``(agent, seed, condition)`` rollout (60 freeze-guard checks total),
evaluates 100 paired held-out episodes per seed per condition (6,000 total
episodes), computes 95% Student-t confidence intervals and deltas vs. baseline,
saves a self-contained reproducibility bundle, and exports publication-grade
robustness figures.

Run headless via::

    MPLBACKEND=Agg python -m gridquest.eval.robustness
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from gridquest.agents import (
    EVAL_EPISODES_PER_SEED,
    BaseAgent,
    ExperimentConfig,
    validate_policy,
)
from gridquest.env import ENV_PRESETS, EnvConfig, GridQuestEnv
from gridquest.eval.evaluate import (
    DEFAULT_AGENT_SPECS,
    RAW_EPISODE_COLUMNS,
    AgentSpec,
    _validate_agent_specs,
    evaluate_frozen_agent,
)
from gridquest.viz import (
    plot_robustness_bars,
    plot_robustness_delta_heatmap,
)

ROBUSTNESS_SUMMARY_COLUMNS: tuple[str, ...] = (
    "agent",
    "condition",
    "gamma",
    "n_seeds",
    "n_episodes_per_seed",
    "total_episodes",
    "mean_return",
    "std_return",
    "ci95_return_halfwidth",
    "delta_return_vs_baseline",
    "mean_success_rate",
    "std_success_rate",
    "ci95_success_halfwidth",
    "delta_success_vs_baseline",
    "mean_hazard_rate",
    "mean_coins",
    "mean_steps",
    "rank_by_return",
    "rank_by_success",
)


def compute_ci95(values: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    """Return ``(mean, std, ci95_halfwidth)`` using Student's t-distribution (``ddof=1``).

    Explicitly returns ``ci95_halfwidth = 0.0`` (never ``NaN``) when fewer than
    two samples are provided or when sample standard deviation is zero.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"values must be a non-empty 1D sequence, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite numbers.")

    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, 0.0, 0.0

    std = float(np.std(arr, ddof=1))
    if math.isclose(std, 0.0, abs_tol=1e-15):
        return mean, 0.0, 0.0

    t_crit = float(stats.t.ppf(0.975, df=arr.size - 1))
    halfwidth = float(t_crit * (std / np.sqrt(arr.size)))
    return mean, std, halfwidth


def validate_single_factor_variants(
    presets: Mapping[str, EnvConfig],
    baseline_key: str = "baseline",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Verify every non-baseline preset differs from baseline in exactly 1 ``EnvConfig`` field.

    Returns a nested diff dictionary mapping each variant name to the single
    changed field and its ``{"baseline": ..., "variant": ...}`` values.
    """
    if baseline_key not in presets:
        raise ValueError(f"presets must contain {baseline_key!r}.")

    baseline_cfg = presets[baseline_key]
    comparable_fields = [f.name for f in fields(EnvConfig) if f.name != "name"]
    variant_diffs: dict[str, dict[str, dict[str, Any]]] = {}

    for cond_name, cfg in presets.items():
        if cond_name == baseline_key:
            continue
        diffs: dict[str, dict[str, Any]] = {}
        for fname in comparable_fields:
            base_val = getattr(baseline_cfg, fname)
            var_val = getattr(cfg, fname)
            if base_val != var_val:
                diffs[fname] = {"baseline": base_val, "variant": var_val}
        if len(diffs) != 1:
            raise ValueError(
                f"Variant {cond_name!r} must differ from {baseline_key!r} in exactly 1 "
                f"EnvConfig field, found {len(diffs)}: {sorted(diffs)}."
            )
        variant_diffs[cond_name] = diffs

    return variant_diffs


def evaluate_with_freeze_guard(
    agent: BaseAgent,
    env: GridQuestEnv,
    train_seed: int,
    n_episodes: int = EVAL_EPISODES_PER_SEED,
    condition: str = "baseline",
    agent_id: str | None = None,
) -> list[dict[str, Any]]:
    """Run frozen held-out evaluation and raise ``RuntimeError`` if the policy mutates."""
    before_policy = agent.get_policy().copy()
    validate_policy(before_policy)

    records = evaluate_frozen_agent(
        agent=agent,
        env=env,
        train_seed=train_seed,
        n_episodes=n_episodes,
        greedy=True,
        condition=condition,
        agent_id=agent_id,
    )

    after_policy = agent.get_policy()
    if not np.array_equal(before_policy, after_policy):
        label = agent_id if agent_id is not None else agent.name
        raise RuntimeError(
            f"Freeze guard violated for agent={label!r}, seed={train_seed}, "
            f"condition={condition!r}: policy matrix changed during evaluation."
        )

    return records


def summarize_robustness_results(
    raw_records: Sequence[dict[str, Any]],
    gamma: float,
    conditions: Sequence[str] | None = None,
    baseline_key: str = "baseline",
) -> pd.DataFrame:
    """Aggregate raw frozen-policy episodes into per-(agent, condition) CI, delta, and rank rows."""
    if not raw_records:
        raise ValueError("raw_records must be non-empty.")

    raw_df = pd.DataFrame(raw_records, columns=list(RAW_EPISODE_COLUMNS))
    canonical_agents = [spec.key for spec in DEFAULT_AGENT_SPECS] + [
        spec.agent_cls.name for spec in DEFAULT_AGENT_SPECS
    ]
    present_agents = list(dict.fromkeys(raw_df["agent"].tolist()))
    ordered_agents = [a for a in canonical_agents if a in present_agents] + [
        a for a in present_agents if a not in canonical_agents
    ]

    present_conditions = list(dict.fromkeys(raw_df["condition"].tolist()))
    if conditions is None:
        ordered_conditions = present_conditions
    else:
        ordered_conditions = [c for c in conditions if c in present_conditions]

    if baseline_key not in ordered_conditions:
        raise ValueError(f"raw_records must include baseline condition {baseline_key!r}.")

    rows: list[dict[str, Any]] = []
    baseline_lookup: dict[str, tuple[float, float]] = {}

    # Compute baseline means first so deltas can be computed cleanly in one pass
    for agent_id in ordered_agents:
        base_df = raw_df[(raw_df["agent"] == agent_id) & (raw_df["condition"] == baseline_key)]
        if base_df.empty:
            raise ValueError(
                f"Agent {agent_id!r} is missing baseline records for {baseline_key!r}."
            )
        per_seed_base = base_df.groupby("train_seed", sort=True).agg(
            ret=("total_reward", "mean"),
            suc=("success", "mean"),
        )
        base_ret, _, _ = compute_ci95(per_seed_base["ret"].to_numpy())
        base_suc, _, _ = compute_ci95(per_seed_base["suc"].to_numpy())
        baseline_lookup[agent_id] = (base_ret, base_suc)

    for cond in ordered_conditions:
        for agent_id in ordered_agents:
            sub = raw_df[(raw_df["agent"] == agent_id) & (raw_df["condition"] == cond)]
            if sub.empty:
                raise ValueError(f"Missing records for agent={agent_id!r}, condition={cond!r}.")
            per_seed = sub.groupby("train_seed", sort=True).agg(
                ret=("total_reward", "mean"),
                suc=("success", "mean"),
                haz=("hit_hazard", "mean"),
                coins=("coins_collected", "mean"),
                steps=("steps", "mean"),
                n_ep=("ep_idx", "count"),
            )
            mean_ret, std_ret, ci_ret = compute_ci95(per_seed["ret"].to_numpy())
            mean_suc, std_suc, ci_suc = compute_ci95(per_seed["suc"].to_numpy())
            base_ret, base_suc = baseline_lookup[agent_id]

            rows.append(
                {
                    "agent": agent_id,
                    "condition": cond,
                    "gamma": float(gamma),
                    "n_seeds": int(len(per_seed)),
                    "n_episodes_per_seed": int(per_seed["n_ep"].iloc[0]),
                    "total_episodes": int(len(sub)),
                    "mean_return": mean_ret,
                    "std_return": std_ret,
                    "ci95_return_halfwidth": ci_ret,
                    "delta_return_vs_baseline": float(mean_ret - base_ret),
                    "mean_success_rate": mean_suc,
                    "std_success_rate": std_suc,
                    "ci95_success_halfwidth": ci_suc,
                    "delta_success_vs_baseline": float(mean_suc - base_suc),
                    "mean_hazard_rate": float(per_seed["haz"].mean()),
                    "mean_coins": float(per_seed["coins"].mean()),
                    "mean_steps": float(per_seed["steps"].mean()),
                    "rank_by_return": 0,
                    "rank_by_success": 0,
                }
            )

    summary_df = pd.DataFrame(rows, columns=list(ROBUSTNESS_SUMMARY_COLUMNS))

    # Assign 1-based competition ranks within each condition (1 = best, ties share rank)
    for cond in ordered_conditions:
        mask = summary_df["condition"] == cond
        ret_rounded = summary_df.loc[mask, "mean_return"].round(9)
        suc_rounded = summary_df.loc[mask, "mean_success_rate"].round(9)
        summary_df.loc[mask, "rank_by_return"] = (
            ret_rounded.rank(ascending=False, method="min").astype(int)
        )
        summary_df.loc[mask, "rank_by_success"] = (
            suc_rounded.rank(ascending=False, method="min").astype(int)
        )

    return summary_df


def format_robustness_summary_markdown(
    summary_df: pd.DataFrame,
    freeze_checks_passed: int | None = None,
) -> str:
    """Format ``summary_df`` into a clean Markdown report table with rank-shift summary."""
    if summary_df.empty:
        raise ValueError("summary_df must be non-empty.")

    uniform_gamma = summary_df["gamma"].nunique() == 1
    uniform_seeds = summary_df["n_seeds"].nunique() == 1
    uniform_ep = summary_df["n_episodes_per_seed"].nunique() == 1
    uniform_total = summary_df["total_episodes"].nunique() == 1

    heading = (
        f"# Frozen-Policy Robustness Benchmark Summary (`gamma = {float(summary_df['gamma'].iloc[0]):.2f}`)"
        if uniform_gamma
        else "# Frozen-Policy Robustness Benchmark Summary"
    )

    freeze_note = (
        f" All **{freeze_checks_passed}** programmatic freeze-guard assertions passed "
        f"(zero retraining, zero fine-tuning, zero re-planning)."
        if freeze_checks_passed is not None
        else " All policies were loaded from baseline checkpoints and kept strictly frozen."
    )

    if uniform_seeds and uniform_ep and uniform_total:
        n_seeds = int(summary_df["n_seeds"].iloc[0])
        n_ep = int(summary_df["n_episodes_per_seed"].iloc[0])
        total_ep = int(summary_df["total_episodes"].iloc[0])
        grand_total = int(summary_df["total_episodes"].sum())
        intro = (
            f"Each baseline-trained agent was evaluated across **{n_seeds} seeds × {n_ep} "
            f"held-out episodes** (**{total_ep} episodes/agent/condition**, **{grand_total:,} "
            f"total episodes**, `greedy=True`). Confidence intervals are 95% Student-t CIs "
            f"over per-seed means (`ddof=1`).{freeze_note}"
        )
    else:
        intro = (
            "Each baseline-trained agent was evaluated on dedicated held-out episodes "
            "(`greedy=True`). Per-row seed and episode counts are listed below. Confidence "
            f"intervals are 95% Student-t CIs over per-seed means (`ddof=1`).{freeze_note}"
        )

    lines = [
        heading,
        "",
        intro,
        "",
        (
            "| Condition | Agent | Seeds | Eps/Seed | Eval Eps | "
            "Mean Return ± 95% CI | Δ Return | Success Rate ± 95% CI | "
            "Δ Success (pp) | Hazard Rate | Coins | Steps | Rank (Ret / Suc) |"
        ),
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['condition']}` | `{row['agent']}` | "
            f"{int(row['n_seeds'])} | {int(row['n_episodes_per_seed'])} | "
            f"{int(row['total_episodes'])} | "
            f"{row['mean_return']:.2f} ± {row['ci95_return_halfwidth']:.2f} | "
            f"{row['delta_return_vs_baseline']:+.2f} | "
            f"{100.0 * row['mean_success_rate']:.1f}% ± "
            f"{100.0 * row['ci95_success_halfwidth']:.1f}% | "
            f"{100.0 * row['delta_success_vs_baseline']:+.1f} | "
            f"{100.0 * row['mean_hazard_rate']:.1f}% | "
            f"{row['mean_coins']:.2f} | "
            f"{row['mean_steps']:.2f} | "
            f"#{int(row['rank_by_return'])} / #{int(row['rank_by_success'])} |"
        )

    # Explicit rank-shift summary per condition
    lines.extend(["", "## Method Rankings by Condition", ""])
    conditions_seen = list(dict.fromkeys(summary_df["condition"].tolist()))
    rank_orders_ret: dict[str, list[str]] = {}
    for cond in conditions_seen:
        sub = summary_df[summary_df["condition"] == cond].sort_values(
            by=["rank_by_return", "agent"]
        )
        ret_str = ", ".join(
            f"#{int(r['rank_by_return'])} `{r['agent']}` ({r['mean_return']:.2f})"
            for _, r in sub.iterrows()
        )
        suc_sub = summary_df[summary_df["condition"] == cond].sort_values(
            by=["rank_by_success", "agent"]
        )
        suc_str = ", ".join(
            f"#{int(r['rank_by_success'])} `{r['agent']}` ({100.0 * r['mean_success_rate']:.1f}%)"
            for _, r in suc_sub.iterrows()
        )
        rank_orders_ret[cond] = [
            f"{int(r['rank_by_return'])}:{r['agent']}" for _, r in sub.iterrows()
        ]
        lines.append(f"- **`{cond}`** — Return: {ret_str} | Success: {suc_str}")

    if "baseline" in rank_orders_ret:
        base_order = rank_orders_ret["baseline"]
        shifted = [c for c, order in rank_orders_ret.items() if c != "baseline" and order != base_order]
        if shifted:
            shifted_fmt = ", ".join(f"`{c}`" for c in shifted)
            lines.append(
                f"\n**Rank Shift Detected:** Return rankings changed relative to `baseline` on {shifted_fmt}."
            )
        else:
            lines.append("\n**Rank Stability:** Return rankings remained unchanged across all variants.")

    lines.append("")
    return "\n".join(lines)


def _save_robustness_figures(
    raw_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    figures_dir: Path,
    agent_keys: Sequence[str],
    conditions: Sequence[str],
    gamma: float,
) -> list[Path]:
    """Generate the 3 publication-grade robustness figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    return_series: dict[str, dict[str, list[float]]] = {}
    success_pct_series: dict[str, dict[str, list[float]]] = {}
    for agent_id in agent_keys:
        return_series[agent_id] = {}
        success_pct_series[agent_id] = {}
        for cond in conditions:
            sub = raw_df[(raw_df["agent"] == agent_id) & (raw_df["condition"] == cond)]
            per_seed = sub.groupby("train_seed", sort=True).agg(
                ret=("total_reward", "mean"),
                suc=("success", "mean"),
            )
            return_series[agent_id][cond] = [float(v) for v in per_seed["ret"].to_numpy()]
            success_pct_series[agent_id][cond] = [
                100.0 * float(v) for v in per_seed["suc"].to_numpy()
            ]

    # 1. Grouped bar chart: Mean Return +/- 95% CI
    fig, _ = plot_robustness_bars(
        return_series,
        conditions=conditions,
        ylabel="Mean held-out return",
        title=f"Frozen-Policy Robustness: Mean Return ± 95% CI (gamma={gamma:.2f})",
    )
    try:
        ret_path = figures_dir / "fig_robustness_return_ci.png"
        fig.savefig(ret_path, dpi=150, bbox_inches="tight")
        generated.append(ret_path)
    finally:
        plt.close(fig)

    # 2. Grouped bar chart: Success Rate (%) +/- 95% CI
    fig, ax = plot_robustness_bars(
        success_pct_series,
        conditions=conditions,
        ylabel="Success rate (%)",
        title=f"Frozen-Policy Robustness: Success Rate ± 95% CI (gamma={gamma:.2f})",
    )
    ax.set_ylim(0.0, 108.0)
    try:
        suc_path = figures_dir / "fig_robustness_success_ci.png"
        fig.savefig(suc_path, dpi=150, bbox_inches="tight")
        generated.append(suc_path)
    finally:
        plt.close(fig)

    # 3. Delta heatmap vs. baseline across the shifted variants
    variants = [c for c in conditions if c != "baseline"]
    if variants:
        delta_ret: dict[str, dict[str, float]] = {}
        delta_suc_pp: dict[str, dict[str, float]] = {}
        for agent_id in agent_keys:
            delta_ret[agent_id] = {}
            delta_suc_pp[agent_id] = {}
            for var in variants:
                row = summary_df[
                    (summary_df["agent"] == agent_id) & (summary_df["condition"] == var)
                ].iloc[0]
                delta_ret[agent_id][var] = float(row["delta_return_vs_baseline"])
                delta_suc_pp[agent_id][var] = 100.0 * float(row["delta_success_vs_baseline"])

        fig, _ = plot_robustness_delta_heatmap(
            delta_return=delta_ret,
            delta_success_pp=delta_suc_pp,
            variants=variants,
            title=f"Frozen-Policy Performance Shift vs. Baseline (gamma={gamma:.2f})",
        )
        try:
            hm_path = figures_dir / "fig_robustness_delta_heatmap.png"
            fig.savefig(hm_path, dpi=150, bbox_inches="tight")
            generated.append(hm_path)
        finally:
            plt.close(fig)

    return generated


def _select_presets(
    conditions: Sequence[str],
    presets: Mapping[str, EnvConfig] | None,
) -> dict[str, EnvConfig]:
    """Resolve and validate the ordered mapping of requested environment presets."""
    active_presets = dict(ENV_PRESETS if presets is None else presets)
    selected_presets: dict[str, EnvConfig] = {}
    for cond_name in conditions:
        if cond_name not in active_presets:
            raise ValueError(
                f"Unknown condition {cond_name!r}; available: {sorted(active_presets)}."
            )
        selected_presets[cond_name] = active_presets[cond_name]
    return selected_presets


def _load_frozen_agent(spec: AgentSpec, seed: int, checkpoints_dir: Path) -> BaseAgent:
    """Load and validate one frozen baseline checkpoint without calling ``train()``."""
    ckpt_path = checkpoints_dir / f"{spec.key}_seed{seed}.npz"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing frozen checkpoint {ckpt_path}; run Issue #8 baseline evaluation first."
        )
    agent = spec.agent_cls()
    agent.load(ckpt_path)
    validate_policy(agent.get_policy())
    return agent


def _evaluate_agent_across_conditions(
    agent: BaseAgent,
    agent_key: str,
    seed: int,
    eval_episodes_per_seed: int,
    selected_presets: Mapping[str, EnvConfig],
) -> tuple[list[dict[str, Any]], int]:
    """Evaluate one frozen checkpoint across all conditions with freeze-guard checks."""
    records: list[dict[str, Any]] = []
    checks = 0
    for cond_name, env_cfg in selected_presets.items():
        env = GridQuestEnv(env_cfg)
        records.extend(
            evaluate_with_freeze_guard(
                agent=agent,
                env=env,
                train_seed=seed,
                n_episodes=eval_episodes_per_seed,
                condition=cond_name,
                agent_id=agent_key,
            )
        )
        checks += 1
    return records, checks


def _evaluate_all_checkpoints(
    agent_specs: Sequence[AgentSpec],
    train_seeds: Sequence[int],
    eval_episodes_per_seed: int,
    checkpoints_dir: Path,
    selected_presets: Mapping[str, EnvConfig],
) -> tuple[list[dict[str, Any]], int]:
    """Load every frozen checkpoint and roll out all conditions."""
    raw_records: list[dict[str, Any]] = []
    freeze_checks_passed = 0
    for spec in agent_specs:
        for seed in train_seeds:
            agent = _load_frozen_agent(spec, seed, checkpoints_dir)
            records, checks = _evaluate_agent_across_conditions(
                agent=agent,
                agent_key=spec.key,
                seed=seed,
                eval_episodes_per_seed=eval_episodes_per_seed,
                selected_presets=selected_presets,
            )
            raw_records.extend(records)
            freeze_checks_passed += checks
    return raw_records, freeze_checks_passed


def run_robustness_suite(
    output_dir: Path | str | None = None,
    checkpoints_dir: Path | str | None = None,
    figures_dir: Path | str = Path("report/figures"),
    config: ExperimentConfig | None = None,
    agent_specs: Sequence[AgentSpec] = DEFAULT_AGENT_SPECS,
    presets: Mapping[str, EnvConfig] | None = None,
    generate_figures: bool = True,
) -> dict[str, Any]:
    """Run the zero-retraining frozen-policy robustness benchmark across all conditions."""
    _validate_agent_specs(agent_specs)

    cfg = config if config is not None else ExperimentConfig()
    resolved_output_dir = Path(output_dir) if output_dir is not None else Path(cfg.output_dir)
    resolved_checkpoints_dir = (
        Path(checkpoints_dir)
        if checkpoints_dir is not None
        else resolved_output_dir / "checkpoints"
    )
    results_dir = resolved_output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    selected_presets = _select_presets(cfg.conditions, presets)
    variant_diffs = validate_single_factor_variants(selected_presets, baseline_key="baseline")

    raw_records, freeze_checks_passed = _evaluate_all_checkpoints(
        agent_specs=agent_specs,
        train_seeds=cfg.train_seeds,
        eval_episodes_per_seed=cfg.eval_episodes_per_seed,
        checkpoints_dir=resolved_checkpoints_dir,
        selected_presets=selected_presets,
    )

    raw_df = pd.DataFrame(raw_records, columns=list(RAW_EPISODE_COLUMNS))
    summary_df = summarize_robustness_results(
        raw_records=raw_records,
        gamma=cfg.gamma,
        conditions=cfg.conditions,
        baseline_key="baseline",
    )
    summary_md = format_robustness_summary_markdown(
        summary_df=summary_df,
        freeze_checks_passed=freeze_checks_passed,
    )

    # Save full reproducibility bundle
    variant_configs_payload: dict[str, Any] = {
        "baseline_key": "baseline",
        "single_factor_validated": True,
        "presets": {name: asdict(env_cfg) for name, env_cfg in selected_presets.items()},
        "single_factor_diffs_vs_baseline": variant_diffs,
    }
    seeds_payload: dict[str, Any] = {
        "train_seeds": list(cfg.train_seeds),
        "n_eval_episodes": int(cfg.eval_episodes_per_seed),
        "gamma": float(cfg.gamma),
        "conditions": list(cfg.conditions),
        "eval_seed_formula": "10_000 + train_seed * 100 + ep_idx",
        "paired_across_conditions": True,
        "child_seed_derivation": (
            "np.random.SeedSequence(eval_seed).spawn(2) -> "
            "independent uint32 env_seed for env.reset(seed=env_seed) and "
            "agent_seed for make_rng(agent_seed)"
        ),
        "freeze_checks_passed": freeze_checks_passed,
    }

    variant_configs_path = results_dir / "variant_configs.json"
    seeds_json_path = results_dir / "seeds.json"
    raw_csv_path = results_dir / "robustness_raw.csv"
    summary_csv_path = results_dir / "robustness_summary.csv"
    summary_md_path = results_dir / "robustness_summary.md"

    variant_configs_path.write_text(
        json.dumps(variant_configs_payload, indent=2) + "\n", encoding="utf-8"
    )
    seeds_json_path.write_text(json.dumps(seeds_payload, indent=2) + "\n", encoding="utf-8")
    raw_df.to_csv(raw_csv_path, index=False)
    summary_df.to_csv(summary_csv_path, index=False)
    summary_md_path.write_text(summary_md, encoding="utf-8")

    generated_figures: list[Path] = []
    if generate_figures:
        generated_figures = _save_robustness_figures(
            raw_df=raw_df,
            summary_df=summary_df,
            figures_dir=Path(figures_dir),
            agent_keys=[spec.key for spec in agent_specs],
            conditions=cfg.conditions,
            gamma=cfg.gamma,
        )

    return {
        "raw_df": raw_df,
        "summary_df": summary_df,
        "summary_md": summary_md,
        "freeze_checks_passed": freeze_checks_passed,
        "variant_configs_path": variant_configs_path,
        "seeds_json_path": seeds_json_path,
        "raw_csv_path": raw_csv_path,
        "summary_csv_path": summary_csv_path,
        "summary_md_path": summary_md_path,
        "figures": generated_figures,
    }


def main() -> None:
    """CLI entry point for ``python -m gridquest.eval.robustness``."""
    result = run_robustness_suite()
    print(result["summary_md"])


if __name__ == "__main__":
    main()
