# 08 — Unified 5-Seed Held-Out Baseline Evaluation Pipeline (Complete Code & RL Guide)

> **Who is this for?** Anyone — even if you have **never studied Machine Learning, Reinforcement Learning, or statistical benchmarking before**. This guide walks through [`src/gridquest/eval/evaluate.py`](../../src/gridquest/eval/evaluate.py) in plain English so you can understand why we freeze policies, why we track both per-seed and per-episode standard deviations, and how all three RL families are compared fairly under `gamma = 0.99`.

---

## 1. Big Picture: Why a Separate Held-Out Evaluation Pipeline Matters

Suppose you want to compare three students taking the same math test:
- **Value Iteration (DP)** studies the complete textbook formula sheet (`get_transition_model()`).
- **Q-Learning (TD)** practices 5,000 times with trial-and-error guesses ($\epsilon$-greedy exploration).
- **Tabular Softmax REINFORCE (PG)** practices 10,000 times by tweaking move probabilities after each round.

If you judge Q-Learning by averaging its last 100 *practice* rounds, its score looks artificially lower because it was still taking random exploratory moves ($\epsilon = 0.05$). Conversely, if you only show a single lucky practice run, you hide whether an algorithm is unstable across different random starting seeds.

Our unified evaluation pipeline in `src/gridquest/eval/evaluate.py` fixes both problems in four steps:

```mermaid
flowchart LR
    Train["1. Train on baseline<br/>(5 seeds x 3 agents, gamma=0.99)"] --> Freeze["2. Freeze & Save<br/>15 .npz checkpoints"]
    Freeze --> Eval["3. Held-Out Eval<br/>100 episodes/seed (greedy=True)<br/>= 500 eps per agent"]
    Eval --> Outputs["4. Export CSV / MD / JSON<br/>+ 3 PNG figures + 3 GIF demos"]
```

---

## 2. Identical MDP Alignment (`gamma = 0.99`)

One easy mistake in multi-algorithm benchmarks is accidentally training one method with $\gamma = 0.95$ and another with $\gamma = 0.99$. In GridQuest-RL, that changes the **true optimal policy itself**:
- At $\gamma = 0.95$, skipping `C1=(0, 4)` (10 steps, `R = 14.00`) is optimal.
- At $\gamma = 0.99$, collecting all 3 coins `C2 -> C3 -> C1 -> G` (18 steps, `R = 15.40`, $V^*_{0.99}(s_0) = 13.570462$) is optimal.

`run_baseline_suite()` reads `gamma = cfg.gamma` (`0.99`) directly from `ExperimentConfig` (`src/gridquest/agents/base.py`) and passes `gamma=float(cfg.gamma)` explicitly into `ValueIterationAgent`, `QLearningAgent`, and `ReinforceAgent`. It also records the exact `gamma`, training budget (`20 sweeps`, `5,000 episodes`, `10,000 episodes`), and wall-clock `train_time_sec` in `experiments/results/baseline_summary.csv` so every algorithmic trade-off is documented transparently.

---

## 3. Freezing Policies & Held-Out Rollouts (`evaluate_frozen_agent`)

```python
def evaluate_frozen_agent(
    agent: BaseAgent,
    env: GridQuestEnv,
    train_seed: int,
    n_episodes: int = EVAL_EPISODES_PER_SEED,
    greedy: bool = True,
    condition: str = "baseline",
    agent_id: str | None = None,
) -> list[dict[str, Any]]:
    ...
    for ep_idx in range(n_episodes):
        eval_seed = make_eval_seed(train_seed, ep_idx)
        env_ss, agent_ss = np.random.SeedSequence(eval_seed).spawn(2)
        env_seed = int(env_ss.generate_state(1, dtype=np.uint32)[0])
        agent_seed = int(agent_ss.generate_state(1, dtype=np.uint32)[0])
        agent_rng = make_rng(agent_seed)
        state, info = env.reset(seed=env_seed)
        while not (terminated or truncated):
            action = int(agent.select_action(state, greedy=greedy, rng=agent_rng))
            state, reward, terminated, truncated, info = env.step(action)
```

### Plain-English Explanation
- **Zero training-noise leakage:** `evaluate_frozen_agent()` never calls `agent.train()` or updates any table. It calls `agent.select_action(state, greedy=True, rng=agent_rng)`, which deterministically picks the learned `argmax` action across all three RL families (including Softmax REINFORCE).
- **Zero seed leakage & independent RNG streams:** Each held-out episode uses `make_eval_seed(train_seed, ep_idx) = 10_000 + train_seed * 100 + ep_idx`, then spawns two independent child seeds via `np.random.SeedSequence(eval_seed).spawn(2)`—one for `env.reset()` and one for `agent.select_action()`—so environment randomness and agent randomness never correlate while remaining 100% reproducible and disjoint from `TRAIN_SEEDS = (42, 101, 202, 303, 404)`.
- **Canonical identity & per-episode schema:** Each agent specification in `run_baseline_suite()` is identified by its unique `spec.key` (`"dp"`, `"td"`, `"pg"`), preventing collisions even when two specs share the same `agent_cls`. Every episode logs one flat dictionary with 10 columns (`agent`, `train_seed`, `condition`, `ep_idx`, `eval_seed`, `total_reward`, `steps`, `success`, `hit_hazard`, `coins_collected`), exported to `experiments/results/baseline_raw.csv` (`3 × 5 × 100 = 1,500` rows).

---

## 4. Per-Seed Variability vs. Across-Episode Variability (`summarize_baseline_results`)

In `experiments/results/baseline_summary.csv`, we report **two** standard deviations for every agent:

| Metric | How It Is Computed | What Question It Answers |
| :--- | :--- | :--- |
| **Per-Seed Mean & Std** (`reward_seed_mean`, `reward_seed_std`) | First average the 100 held-out episodes inside each seed to get 5 numbers $(\bar{R}_{42}, \bar{R}_{101}, \bar{R}_{202}, \bar{R}_{303}, \bar{R}_{404})$, then take their mean and sample std (`ddof=1`). | *"How consistently does the learning algorithm converge across different random training runs?"* |
| **All-Episode Mean & Std** (`reward_ep_mean`, `reward_ep_std`) | Take the mean and sample std (`ddof=1`) directly across all 500 individual held-out episodes. | *"How much spread is there across individual game outcomes (combining both seed differences and environment randomness)?"* |

### Why Both Matter
- On our deterministic `baseline`, a frozen greedy policy behaves identically across all 100 episodes of a given seed. So if all 5 seeds converge to the same optimal `15.40` path, both `reward_seed_std` and `reward_ep_std` are `0.00`.
- If 4 seeds converge to `15.40` and 1 seed settles on the 2-coin `14.00` path, `reward_seed_std` directly quantifies that **training instability across seeds** (and avoids artificially shrinking the error bar by treating 500 correlated episodes as 500 independent trainings!).
- Later in Issue `#9` (`variant_start_shift` and `variant_slip_shift`), episodes within the same seed also vary randomly—making the distinction between seed-level variance and episode-level variance even more informative.

---

## 5. Artifacts Generated by `python -m gridquest.eval.evaluate`

Running `MPLBACKEND=Agg python -m gridquest.eval.evaluate` produces the full Milestone 3 baseline deliverable set:

1. **15 Frozen Checkpoints (`experiments/checkpoints/{dp,td,pg}_seed{42,101,202,303,404}.npz`):** Compact NumPy archives (`12–22 KB` each) saved right after training and reused directly by Issue `#9`'s zero-retraining robustness benchmark.
2. **Quantitative Tables & Logs (`experiments/results/`):**
   - `baseline_raw.csv` — all `1,500` individual held-out episodes.
   - `baseline_summary.csv` — machine-readable per-agent summary (per-seed & all-episode stats, `gamma`, budget, wall-clock `train_time_sec`).
   - `baseline_summary.md` — clean Markdown table ready for Report §5 (with per-agent `Seeds`, `Eps/Seed`, and `Eval Eps` columns).
   - `baseline_training_curves.json` — full unrounded per-seed training curves and timing metadata (preserving DP Bellman residuals below `1e-6`).
3. **Core Visual Deliverables (`report/figures/`):**
   - `fig_learning_curves.png` — TD & PG 5-seed mean ± std training return curves (100-episode moving average) with a horizontal dashed DP optimal reference line (`gamma = 0.99`).
   - `fig_dp_bellman_residuals.png` — Value Iteration Bellman residual convergence on a log-scale y-axis with the $\theta = 10^{-8}$ threshold.
   - `fig_dp_value_heatmap_mask0.png` — 6×6 $V^*(r, c, \text{mask}=0)$ value heatmap with `(0, 0)` top-left, overlaid numeric values, and greedy policy arrows.
   - `demo_dp_baseline.gif`, `demo_td_baseline.gif`, `demo_pg_baseline.gif` — compact frozen greedy animated replays rolled out from the first configured training checkpoint (`cfg.train_seeds[0]`) using its held-out evaluation seed `make_eval_seed(cfg.train_seeds[0], 0)` (`fps=4`).

---

## 6. Viva / Presentation Q&A Prep

### Q1. Why do we evaluate across 5 independent training seeds × 100 held-out episodes instead of reporting a single lucky training run?
- **Plain English:** A single training run can get lucky (or unlucky) depending on its initial random moves. Training 5 completely independent times tests whether the algorithm **reliably** learns a strong strategy rather than stumbling into one by chance. Freezing each trained agent and testing it on 100 fresh held-out episodes removes random exploration noise ($\epsilon$-greedy or softmax sampling) from the score and creates a large, paired benchmark (`500` episodes per algorithm) that carries straight into stochastic shift testing (`variant_start_shift`, `variant_slip_shift`) without changing the harness.
- **Technical:** Reporting per-seed mean ± std over `TRAIN_SEEDS = (42, 101, 202, 303, 404)` isolates algorithmic seed variance from within-episode variance, prevents train–test leakage via disjoint `make_eval_seed(train_seed, ep_idx) >= 10_000`, and enables valid Student-$t$ 95% confidence intervals over the 5 independent training runs.

### Q2. Under our baseline metrics (mean return, success rate, training time), which agent performed best—and what trade-off does each method make?
- **Value Iteration (DP)** is the clear baseline ceiling: it reaches the exact global optimum (`15.40` return, `100%` success, `3.00` coins in `18` steps) with `0.00` seed variance in **under `0.1` seconds** (`20` sweeps). **Trade-off:** it requires the complete, exact transition model `P(s', r | s, a)`, which is unavailable in most real-world problems.
- **Q-Learning (TD)** matches DP's exact `15.40` global optimum and `100%` success across all 5 seeds without needing any transition model, using optimistic initialization ($Q_0 = 15.0$) and `5,000` episodes (~a few seconds per seed). **Trade-off:** off-policy value bootstrapping requires careful exploration/learning-rate tuning (`alpha`, `epsilon_decay`) and thousands of environment interactions.
- **Tabular Softmax REINFORCE with Baseline (PG)** is fully model-free and learns a smooth parameterized policy directly from Monte Carlo episode returns, requiring a larger on-policy budget (`10,000` episodes) and exhibiting higher training variance / slower wall-clock time than TD due to full-episode Monte Carlo updates—highlighting the classic **bias–variance and sample-efficiency trade-off** between model-based DP, bootstrapping TD, and Monte Carlo policy gradients.
