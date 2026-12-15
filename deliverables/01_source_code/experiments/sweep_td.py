from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from gridquest.agents.base import TRAIN_SEEDS, make_eval_seed
from gridquest.agents.q_learning import QLearningAgent
from gridquest.env.gridworld import ENV_PRESETS, GridQuestEnv


def evaluate_greedy_baseline(
    agent: QLearningAgent,
    train_seed: int,
    n_episodes: int = 10,
) -> tuple[float, float, float]:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    returns: list[float] = []
    successes: list[float] = []
    steps_list: list[int] = []

    for ep_idx in range(n_episodes):
        state, _ = env.reset(seed=make_eval_seed(train_seed, ep_idx))
        total_reward = 0.0
        steps = 0
        success = False
        while True:
            action = agent.select_action(state, greedy=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            state = next_state
            if terminated or truncated:
                success = bool(info["success"])
                break
        returns.append(total_reward)
        successes.append(1.0 if success else 0.0)
        steps_list.append(steps)

    return float(np.mean(returns)), float(np.mean(successes)), float(np.mean(steps_list))


def run_sweep(
    alphas: tuple[float, ...] = (0.1, 0.2, 0.3, 0.5),
    epsilon_decays: tuple[float, ...] = (0.9985, 0.999, 0.9995),
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    n_episodes: int = 5000,
    q_init: float = 15.0,
    output_dir: Path = Path("experiments"),
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    for alpha in alphas:
        for eps_decay in epsilon_decays:
            greedy_returns: list[float] = []
            success_rates: list[float] = []
            mean_steps: list[float] = []
            last100_returns: list[float] = []
            final_td_errors: list[float] = []
            train_times: list[float] = []

            for seed in TRAIN_SEEDS:
                env = GridQuestEnv(ENV_PRESETS["baseline"])
                agent = QLearningAgent(
                    alpha=alpha,
                    gamma=gamma,
                    epsilon_start=epsilon_start,
                    epsilon_end=epsilon_end,
                    epsilon_decay=eps_decay,
                    n_episodes=n_episodes,
                    q_init=q_init,
                )
                metrics = agent.train(env, seed=seed)
                g_ret, g_succ, g_steps = evaluate_greedy_baseline(agent, train_seed=seed)

                greedy_returns.append(g_ret)
                success_rates.append(g_succ)
                mean_steps.append(g_steps)
                last100_returns.append(float(np.mean(metrics["episode_returns"][-100:])))
                final_td_errors.append(float(np.mean(metrics["td_errors"][-100:])))
                train_times.append(float(metrics["train_time_sec"]))

            results.append(
                {
                    "alpha": alpha,
                    "epsilon_decay": eps_decay,
                    "gamma": gamma,
                    "q_init": q_init,
                    "n_episodes": n_episodes,
                    "seeds": list(TRAIN_SEEDS),
                    "mean_greedy_return": float(np.mean(greedy_returns)),
                    "std_greedy_return": float(np.std(greedy_returns)),
                    "success_rate": float(np.mean(success_rates)),
                    "mean_steps": float(np.mean(mean_steps)),
                    "mean_last100_train_return": float(np.mean(last100_returns)),
                    "mean_final_td_error": float(np.mean(final_td_errors)),
                    "mean_train_time_sec": float(np.mean(train_times)),
                }
            )

    results.sort(
        key=lambda row: (
            row["mean_greedy_return"],
            row["success_rate"],
            row["mean_last100_train_return"],
            -row["mean_steps"],
        ),
        reverse=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sweep_td_results.json"
    csv_path = output_dir / "sweep_td_results.csv"

    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    fieldnames = [
        "alpha",
        "epsilon_decay",
        "gamma",
        "q_init",
        "n_episodes",
        "mean_greedy_return",
        "std_greedy_return",
        "success_rate",
        "mean_steps",
        "mean_last100_train_return",
        "mean_final_td_error",
        "mean_train_time_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})

    return results


def main() -> None:
    results = run_sweep()
    header = (
        f"{'alpha':>6} | {'eps_dec':>7} | {'greedy_ret':>13} | "
        f"{'succ':>5} | {'steps':>5} | {'train_100':>9} | {'td_err':>7} | {'time(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        ret_str = f"{row['mean_greedy_return']:.2f}+/-{row['std_greedy_return']:.2f}"
        print(
            f"{row['alpha']:>6.2f} | {row['epsilon_decay']:>7.4f} | {ret_str:>13} | "
            f"{row['success_rate']:>5.2f} | {row['mean_steps']:>5.1f} | "
            f"{row['mean_last100_train_return']:>9.2f} | "
            f"{row['mean_final_td_error']:>7.4f} | {row['mean_train_time_sec']:>7.3f}"
        )


if __name__ == "__main__":
    main()
