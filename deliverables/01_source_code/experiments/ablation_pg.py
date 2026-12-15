"""Issue #7 ablation: REINFORCE with vs. without a state-value baseline.

Both conditions use the *same* agent class, the same environment preset, the
same training seeds, the same episode budget, and the same entropy schedule.
The only experimental difference is ``use_baseline``.

**Measurement scope:** this experiment reports *raw stochastic on-policy
training returns* produced by the behaviour policy during training. It does not
run a held-out greedy evaluation and therefore cannot by itself establish that
either condition learns a better final greedy policy.

**Independence:** a brand-new :class:`~gridquest.agents.ReinforceAgent` is
constructed for every ``(condition, seed)`` pair. No weights, baseline values,
RNG state, or training history are shared between runs.

Outputs (written to ``experiments/ablation_pg/`` by default):

* ``raw_returns.csv``       raw per-episode return for every condition and seed
* ``aggregated_stats.csv``  per-episode cross-seed mean and population std
* ``learning_curves.png``   mean learning curves with +/-1 population-std bands
* ``summary.json``          configuration, three distinct dispersion measures,
                            and train times

Full run (default agent budget, 500-episode final window)::

    python experiments/ablation_pg.py

Quick smoke run (all seeds, small budget)::

    python experiments/ablation_pg.py --episodes 50 --final-window 50 \
        --output-dir /tmp/ablation_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

from gridquest.agents import TRAIN_SEEDS, ReinforceAgent
from gridquest.env import ENV_PRESETS, GridQuestEnv

CONDITIONS: dict[str, bool] = {
    "with_baseline": True,
    "without_baseline": False,
}
ENV_PRESET = "baseline"
DEFAULT_OUTPUT_DIR = Path("experiments") / "ablation_pg"
DEFAULT_FINAL_WINDOW = 500
MEASUREMENT_NOTE = (
    "Reports raw stochastic on-policy training returns from the baseline "
    "environment. No held-out greedy-policy evaluation is performed, so these "
    "numbers do not establish that either condition learns a better final policy."
)
STATISTICS_NOTE = (
    "All standard deviations are population standard deviations (ddof=0). "
    "'cross_seed_population_std_per_episode' is computed across the five seeds "
    "at each episode index and is the band shown in the plot. "
    "'final_window_cross_seed_std_of_means' is computed across the five per-seed "
    "final-window means. 'pooled_std_all_episodes' is computed over all raw "
    "episode returns pooled across seeds and therefore mixes within-seed noise "
    "with between-seed variation."
)
# These fields must match across conditions; only ``use_baseline`` may differ.
FAIRNESS_FIELDS = (
    "lr_policy",
    "lr_baseline",
    "gamma",
    "entropy_coef",
    "entropy_coef_end",
    "n_episodes",
)

AgentFactory = Callable[[bool], ReinforceAgent]


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help=(
            "Training episodes per seed. Defaults to the agent's current "
            "budget. Use a small value (e.g. 50) for a smoke test."
        ),
    )
    parser.add_argument(
        "--final-window",
        type=int,
        default=DEFAULT_FINAL_WINDOW,
        help=(
            "Number of trailing episodes used for final-performance statistics "
            f"(default: {DEFAULT_FINAL_WINDOW}). Clamped to the episode budget."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for CSV, JSON, and PNG outputs (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser.parse_args()


def make_agent(use_baseline: bool, n_episodes: int) -> ReinforceAgent:
    """Build a fresh agent for one run, overriding only the training budget."""
    return ReinforceAgent(use_baseline=use_baseline, n_episodes=n_episodes)


def build_agent_templates(agent_factory: AgentFactory) -> dict[str, ReinforceAgent]:
    """Build one throw-away agent per condition for fairness checks/metadata.

    These templates are **not** trained. ``run_experiment`` calls
    ``agent_factory`` again for every seed so each run starts from fresh
    parameters.
    """
    return {
        name: agent_factory(use_baseline)
        for name, use_baseline in CONDITIONS.items()
    }


def verify_fairness(agents: dict[str, ReinforceAgent]) -> None:
    """Assert that every hyperparameter except ``use_baseline`` is identical."""
    for field in FAIRNESS_FIELDS:
        values = {getattr(agent, field) for agent in agents.values()}
        if len(values) != 1:
            raise RuntimeError(
                f"Unfair ablation: conditions differ on {field!r}: {values}."
            )
    flags = {agent.use_baseline for agent in agents.values()}
    if flags != set(CONDITIONS.values()):
        raise RuntimeError(
            f"Expected conditions with distinct use_baseline flags, got {flags}."
        )


def run_one(agent: ReinforceAgent, seed: int, episodes: int) -> tuple[np.ndarray, float]:
    """Train one fresh condition/seed agent on the baseline environment."""
    env = GridQuestEnv(ENV_PRESETS[ENV_PRESET])
    metrics = agent.train(env, seed=seed, n_episodes=episodes)
    curve = np.asarray(metrics["convergence_curve"], dtype=np.float64)
    return curve, float(metrics["train_time_sec"])


def run_experiment(
    agent_factory: AgentFactory,
    conditions: dict[str, bool],
    episodes: int,
    final_window: int,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[int, float]]]:
    """Run every condition on every canonical seed with a fresh agent per run."""
    curves: dict[str, dict[int, np.ndarray]] = {}
    train_times: dict[str, dict[int, float]] = {}

    for name, use_baseline in conditions.items():
        curves[name] = {}
        train_times[name] = {}
        for seed in TRAIN_SEEDS:
            # Fresh agent: no weights, baseline, RNG, or history carry over.
            agent = agent_factory(use_baseline)
            curve, elapsed = run_one(agent, seed, episodes)
            curves[name][seed] = curve
            train_times[name][seed] = elapsed
            window = min(final_window, int(curve.size))
            tail = float(np.mean(curve[-window:])) if window else float("nan")
            print(
                f"[{name}] seed={seed:3d} episodes={curve.size:5d} "
                f"final_{window}_mean={tail:7.3f} train_time={elapsed:7.2f}s",
                flush=True,
            )
    return curves, train_times


def aggregate_curves(
    curves: dict[str, dict[int, np.ndarray]]
) -> dict[str, dict[str, np.ndarray]]:
    """Compute per-episode cross-seed mean and population std for each condition."""
    stats: dict[str, dict[str, np.ndarray]] = {}
    for name, per_seed in curves.items():
        lengths = {curve.size for curve in per_seed.values()}
        if len(lengths) != 1:
            raise ValueError(f"Condition {name!r} has inconsistent curve lengths: {lengths}.")
        matrix = np.stack([per_seed[seed] for seed in TRAIN_SEEDS])
        stats[name] = {
            "mean": matrix.mean(axis=0),
            # NumPy's default ddof=0 is the population standard deviation.
            "population_std": matrix.std(axis=0),
        }
    return stats


def save_raw_csv(path: Path, curves: dict[str, dict[int, np.ndarray]]) -> None:
    """Write long-form raw episode returns: condition, seed, episode, return."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "seed", "episode", "return"])
        for name, per_seed in curves.items():
            for seed, curve in per_seed.items():
                for episode, value in enumerate(curve, start=1):
                    writer.writerow([name, seed, episode, float(value)])


def save_aggregated_csv(
    path: Path, stats: dict[str, dict[str, np.ndarray]]
) -> None:
    """Write per-episode cross-seed statistics for each condition."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["condition", "episode", "mean_return", "cross_seed_population_std"]
        )
        for name, stat in stats.items():
            for episode, (mean, std) in enumerate(
                zip(stat["mean"], stat["population_std"], strict=True), start=1
            ):
                writer.writerow([name, episode, float(mean), float(std)])


def plot_learning_curves(
    path: Path, stats: dict[str, dict[str, np.ndarray]], episodes: int
) -> None:
    """Plot cross-seed mean returns with +/-1 population-standard-deviation bands."""
    colors = {"with_baseline": "tab:blue", "without_baseline": "tab:orange"}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, stat in stats.items():
        mean = stat["mean"]
        std = stat["population_std"]
        x = np.arange(1, mean.size + 1)
        color = colors.get(name)
        ax.plot(x, mean, color=color, linewidth=1.6, label=name)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.20)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return (raw training return)")
    ax.set_title(
        f"REINFORCE ablation on '{ENV_PRESET}' "
        f"({len(TRAIN_SEEDS)} seeds x {episodes} episodes)"
    )
    ax.grid(alpha=0.3)
    ax.legend(
        title="Condition (bands = +/-1 cross-seed population std)",
        loc="best",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build_summary(
    curves: dict[str, dict[int, np.ndarray]],
    train_times: dict[str, dict[int, float]],
    templates: dict[str, ReinforceAgent],
    episodes: int,
    requested_final_window: int,
) -> dict[str, Any]:
    """Build the JSON summary of configuration and cross-seed statistics."""
    window = min(requested_final_window, episodes)
    summary: dict[str, Any] = {
        "issue": 7,
        "environment": ENV_PRESET,
        "environment_note": "Deterministic baseline preset; no other conditions are used.",
        "measurement_note": MEASUREMENT_NOTE,
        "statistics_note": STATISTICS_NOTE,
        "training_seeds": list(TRAIN_SEEDS),
        "episodes_per_seed": episodes,
        "final_window_requested": requested_final_window,
        "final_window_episodes": window,
        "only_experimental_difference": "use_baseline",
        "conditions": {},
    }

    for name, per_seed in curves.items():
        template = templates[name]
        final_means = [
            float(np.mean(per_seed[seed][-window:])) for seed in TRAIN_SEEDS
        ]
        all_returns = np.concatenate([per_seed[seed] for seed in TRAIN_SEEDS])
        summary["conditions"][name] = {
            "use_baseline": template.use_baseline,
            "hyperparameters": {
                "lr_policy": template.lr_policy,
                "lr_baseline": template.lr_baseline,
                "gamma": template.gamma,
                "entropy_coef": template.entropy_coef,
                "entropy_coef_end": template.entropy_coef_end,
                "n_episodes": template.n_episodes,
            },
            "final_window_mean_return_per_seed": final_means,
            "final_window_cross_seed_mean": float(np.mean(final_means)),
            "final_window_cross_seed_std_of_means": float(np.std(final_means)),
            "all_episodes_mean_return": float(np.mean(all_returns)),
            "pooled_std_all_episodes": float(np.std(all_returns)),
            "train_time_sec_per_seed": [
                float(train_times[name][seed]) for seed in TRAIN_SEEDS
            ],
        }
    return summary


def print_summary(summary: dict[str, Any]) -> None:
    """Print a concise, neutral comparison of return level and variability."""
    print("\nSummary (raw training returns; cross-seed statistics)")
    print(f"  environment          : {summary['environment']}")
    print(f"  seeds                : {summary['training_seeds']}")
    print(f"  episodes per seed    : {summary['episodes_per_seed']}")
    print(
        f"  final window         : last {summary['final_window_episodes']} episodes "
        f"(requested {summary['final_window_requested']})"
    )
    for name, stats in summary["conditions"].items():
        per_seed = ", ".join(
            f"{value:.3f}" for value in stats["final_window_mean_return_per_seed"]
        )
        print(
            f"  {name:16s}: final-window mean "
            f"{stats['final_window_cross_seed_mean']:.3f}, "
            f"std of per-seed means "
            f"{stats['final_window_cross_seed_std_of_means']:.3f}, "
            f"pooled std {stats['pooled_std_all_episodes']:.3f} "
            f"(per seed: {per_seed})"
        )
    with_base = summary["conditions"]["with_baseline"]
    without_base = summary["conditions"]["without_baseline"]
    difference = (
        with_base["final_window_cross_seed_mean"]
        - without_base["final_window_cross_seed_mean"]
    )
    print(f"\n  Direct difference (with_baseline - without_baseline): {difference:+.3f}")
    print(
        "  This is a descriptive comparison of raw stochastic training returns; "
        "inspect the plotted variability bands and do not treat it as evidence "
        "about held-out greedy-policy quality."
    )
    print(f"\n  {summary['measurement_note']}")


def _is_within(path: Path, root: Path) -> bool:
    """Return whether ``path`` is a descendant of ``root``."""
    return root in path.parents


def _prepare_output_dir(output_dir: Path) -> Path:
    """Validate and create an output directory under the project or temp root."""
    if ".." in output_dir.parts:
        raise SystemExit(f"--output-dir must not contain parent traversal: {output_dir}")
    try:
        resolved_output_dir = output_dir.resolve()
        project_root = Path(__file__).resolve().parents[1]
        temp_root = Path(tempfile.gettempdir()).resolve()
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"Cannot resolve --output-dir {output_dir}: {exc}") from exc

    allowed_roots = (project_root, temp_root)
    if not any(_is_within(resolved_output_dir, root) for root in allowed_roots):
        raise SystemExit(
            "--output-dir must resolve inside the project directory or system "
            f"temporary directory: {output_dir}"
        )
    if resolved_output_dir.exists() and not resolved_output_dir.is_dir():
        raise SystemExit(f"--output-dir exists and is not a directory: {output_dir}")
    try:
        resolved_output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SystemExit(f"Cannot create --output-dir {output_dir}: {exc}") from exc
    try:
        resolved_output_dir = resolved_output_dir.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"Cannot resolve --output-dir {output_dir}: {exc}") from exc
    if not any(_is_within(resolved_output_dir, root) for root in allowed_roots):
        raise SystemExit(
            "--output-dir resolved outside the project directory and system "
            f"temporary directory: {output_dir}"
        )
    return resolved_output_dir


def main() -> int:
    """Run the ablation experiment end to end."""
    args = parse_args()

    default_episodes = ReinforceAgent().n_episodes
    episodes = default_episodes if args.episodes is None else args.episodes
    if episodes <= 0:
        raise SystemExit(f"--episodes must be positive, got {episodes}.")
    if args.final_window <= 0:
        raise SystemExit(
            f"--final-window must be positive, got {args.final_window}."
        )
    effective_window = min(args.final_window, episodes)

    agent_factory: AgentFactory = lambda use_baseline: make_agent(  # noqa: E731
        use_baseline, episodes
    )
    templates = build_agent_templates(agent_factory)
    verify_fairness(templates)

    output_dir = _prepare_output_dir(args.output_dir)

    print(
        f"Running baseline-env ablation: {list(CONDITIONS)} | "
        f"seeds={list(TRAIN_SEEDS)} | episodes={episodes} | "
        f"final_window={effective_window}"
    )
    curves, train_times = run_experiment(
        agent_factory, CONDITIONS, episodes, effective_window
    )
    stats = aggregate_curves(curves)

    save_raw_csv(output_dir / "raw_returns.csv", curves)
    save_aggregated_csv(output_dir / "aggregated_stats.csv", stats)
    plot_learning_curves(output_dir / "learning_curves.png", stats, episodes)
    summary = build_summary(
        curves, train_times, templates, episodes, args.final_window
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print_summary(summary)
    print(f"\nOutputs written to: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
