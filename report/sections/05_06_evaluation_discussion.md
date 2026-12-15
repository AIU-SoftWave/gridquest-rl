# Sections 5–6: Experimental Evaluation, Robustness Analysis & Discussion

---

## 5. Experimental Evaluation & Robustness Analysis

### 5.1 Evaluation Protocol

All three reinforcement learning families—model-based Dynamic Programming (`dp`, `ValueIterationAgent`; Bellman, 1957), model-free Temporal-Difference control (`td`, `QLearningAgent`; Watkins & Dayan, 1992), and Policy Gradient (`pg`, `ReinforceAgent`; Williams, 1992)—are evaluated under a single shared MDP contract (`ExperimentConfig` in `src/gridquest/agents/base.py`). Every agent optimizes the identical discount factor $\gamma = 0.99$ (so the 18-step, three-coin baseline route is globally optimal, as proved in Section 2.7), operates under a fixed episode horizon `max_steps = 60`, and shares the same success definition: reaching the terminal exit $G = (5, 5)$ (`terminated = True`, `success = True`) without entering any hazard pit (`hit_hazard = False`) or timing out (`truncated = False`).

To guarantee strict train–evaluation separation and eliminate training-exploration noise (such as $\epsilon$-greedy or softmax sampling) from reported scores, evaluation follows a four-stage frozen-policy protocol:

1. **Baseline-only multi-seed training:** Each algorithm is trained exclusively on `ENV_PRESETS["baseline"]` across the five canonical seeds `TRAIN_SEEDS = [42, 101, 202, 303, 404]` (`experiments/results/seeds.json`).
2. **Checkpoint freezing:** After `train()` finishes for `(agent, seed)`, both the training metrics and the `(288, 4)` row-stochastic policy are validated (`validate_train_metrics()`, `validate_policy()`) and serialized to `experiments/checkpoints/{dp,td,pg}_seed{s}.npz` (`15` checkpoints total).
3. **Paired held-out rollouts:** Each frozen checkpoint is evaluated with `greedy=True` (deterministic `argmax` tie-breaking across all three families) over `100` dedicated held-out episodes per training seed—yielding `500` baseline evaluation episodes per agent (`1,500` baseline episodes total) and `6,000` frozen-policy episodes across all four conditions in the robustness suite. Episode `ep_idx` $\in \{0, \dots, 99\}$ derives a disjoint evaluation seed `eval_seed = 10_000 + train_seed * 100 + ep_idx`, paired identically across algorithms and conditions, and spawns two independent 32-bit child streams via `np.random.SeedSequence(eval_seed).spawn(2)`—one for `env.reset(seed=env_seed)` and one for `agent.select_action(..., rng=agent_rng)`.
4. **Programmatic freeze guard:** During robustness evaluation (`src/gridquest/eval/robustness.py`), `agent.train()` is never invoked. Before every `(agent, seed, condition)` rollout, `evaluate_with_freeze_guard()` snapshots `before_policy = agent.get_policy().copy()` and raises `RuntimeError` afterward unless `np.array_equal(before_policy, agent.get_policy())` holds. All `60` freeze-guard checks (`3` agents $\times$ `5` seeds $\times$ `4` conditions) passed.

Both evaluation suites are fully reproducible headlessly via:

```bash
MPLBACKEND=Agg python -m gridquest.eval.evaluate
MPLBACKEND=Agg python -m gridquest.eval.robustness
```

All raw per-episode logs, aggregated tables, configuration dumps, and checkpoints are archived under `experiments/results/` and `experiments/checkpoints/`.

---

### 5.2 Baseline Results & Comparative Analysis

Table 6 reports held-out baseline performance across all five training seeds (`500` held-out episodes per agent, $\gamma = 0.99$), transcribed directly from `experiments/results/baseline_summary.csv`. Both across-seed variability (mean $\pm$ sample std `ddof=1` of the five per-seed means) and all-episode variability (mean $\pm$ sample std across all `500` episodes) are shown alongside wall-clock training time and method-specific training budgets.

**Table 6:** Held-out baseline evaluation summary (`ENV_PRESETS["baseline"]`, $\gamma = 0.99$, `5` seeds $\times$ `100` held-out episodes = `500` episodes per agent, `greedy=True`). Standard deviations use sample std (`ddof=1`). Source: `experiments/results/baseline_summary.csv`.

| Agent | Gamma | Budget | Eval Eps | Reward (Seed Mean $\pm$ Std) | Reward (All-Ep Mean $\pm$ Std) | Success Rate (Seed Mean $\pm$ Std) | Hazard Rate | Coins (Mean) | Steps (Mean) | Train Time (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dp` | 0.99 | 20 sweeps ($\theta = 10^{-8}$) | 500 | $15.40 \pm 0.00$ | $15.40 \pm 0.00$ | $100.0\% \pm 0.0\%$ | $0.0\%$ | 3.00 | 18.00 | $0.018 \pm 0.000$ |
| `td` | 0.99 | 5,000 episodes | 500 | $15.40 \pm 0.00$ | $15.40 \pm 0.00$ | $100.0\% \pm 0.0\%$ | $0.0\%$ | 3.00 | 18.00 | $3.253 \pm 0.122$ |
| `pg` | 0.99 | 10,000 episodes | 500 | $13.44 \pm 0.61$ | $13.44 \pm 0.54$ | $100.0\% \pm 0.0\%$ | $0.0\%$ | 2.00 | 12.80 | $10.446 \pm 4.602$ |

Figure 3 compares the five-seed training trajectories of the two model-free learners (`td` and `pg`) against the DP global optimum (`15.40`), Figure 4 shows Value Iteration's Bellman residual convergence on a logarithmic scale, and Figure 5 visualizes the converged $V^*(r, c, \text{mask}=0)$ value landscape and greedy policy arrows. Animated baseline replays for seed `42` (rolled out on held-out `eval_seed = 14200`) are archived as `report/figures/demo_dp_baseline.gif`, `report/figures/demo_td_baseline.gif`, and `report/figures/demo_pg_baseline.gif`.

![](../figures/fig_learning_curves.png)

**Figure 3:** Baseline training learning curves (`100`-episode trailing moving average, mean $\pm$ std across `5` seeds, $\gamma = 0.99$) for Q-Learning (`td`, `5,000` episodes) and Softmax REINFORCE with Baseline (`pg`, `10,000` episodes), compared against the dashed Value Iteration global optimum ($R_{\text{total}} = 15.40$).

![](../figures/fig_dp_bellman_residuals.png)

**Figure 4:** Value Iteration Bellman residual $\max_{s \in \mathcal{S}} |V_{k+1}(s) - V_k(s)|$ per synchronous sweep on `baseline` ($\gamma = 0.99$). Exact convergence ($\Delta_{20} = 0.0 < \theta = 10^{-8}$) is reached after `20` sweeps.

![](../figures/fig_dp_value_heatmap_mask0.png)

**Figure 5:** Optimal state-value function $V^*(r, c, \text{mask}=0)$ and greedy policy arrows computed by Value Iteration ($\gamma = 0.99$). Coordinates follow matrix orientation with $S=(0,0)$ at top-left ($V^*(s_0) = 13.570462$) and $G=(5,5)$ at bottom-right.

Four comparative findings emerge from Table 6 and Figures 3–5:

1. **Optimality and return:** Both `dp` and `td` converge to the exact 18-step, three-coin global optimum (`C2 -> C3 -> C1 -> G`, undiscounted return `15.40 ± 0.00`, discounted value $V^*_{0.99}(s_0) = 13.570462$). For `td`, optimistic initialization ($Q_0 = 15.0$) and slow $\epsilon$-decay ($\lambda_\epsilon = 0.9985$) are essential to explore past the two-coin local optimum (`14.00`). By contrast, `pg` converges to shorter two-coin local optima (`13.44 ± 0.61` seed mean, `2.00` coins, `12.80` mean steps): Monte Carlo policy-gradient updates under delayed coin-detour rewards lock onto high-probability two-coin corridors before consistently discovering the extra eight-step detour to `C1=(0,4)`.
2. **Success and safety:** On the deterministic baseline, all three families achieve `100.0% ± 0.0%` goal success and `0.0%` hazard collisions across all `500` held-out episodes.
3. **Sample efficiency and wall-clock compute:** Exploiting the exact transition table `get_transition_model()`, `dp` finishes in `20` sweeps (`0.018 ± 0.000 s`)—approximately **185× faster** than `td` (`5,000` episodes, `3.253 ± 0.122 s`) and **595× faster** than `pg` (`10,000` episodes, `10.446 ± 4.602 s`). Between the model-free learners, off-policy bootstrapping (`td`) reaches higher return in half the episode budget and **3.2× less wall-clock time** than on-policy Monte Carlo `pg`.
4. **Multi-seed stability:** Both `dp` (deterministic planning) and `td` (all five seeds converging to `15.40`) achieve `0.00` across-seed standard deviation. Meanwhile, `pg` exhibits seed-level variance of `± 0.61` (`± 0.54` across `500` episodes), reflecting convergence to distinct two-coin routes across seeds (`seed 303`: `14.00` in `10` steps; `seeds 42, 202, 404`: `13.60` in `12` steps; `seed 101`: `12.40` in `18` steps).

---

### 5.3 Bonus Robustness Under Unseen Environments

To test zero-shot transfer without retraining, fine-tuning, or re-planning, we evaluate all `15` frozen baseline checkpoints across four conditions: `baseline` plus three held-out single-factor perturbations validated programmatically by `validate_single_factor_variants()` (`experiments/results/variant_configs.json`). Table 7 confirms that every variant alters exactly one `EnvConfig` parameter relative to `baseline`.

**Table 7:** Single-factor environment shift specification (`ENV_PRESETS`). Every shifted variant modifies exactly one parameter relative to `baseline` while holding `step_penalty = -0.2`, `goal_reward = +10.0`, `hazard_penalty = -10.0`, and `max_steps = 60` fixed. Source: `experiments/results/variant_configs.json`.

| Condition | Changed Field | Baseline Value | Variant Value | Stress-Test Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| `baseline` | *(none)* | — | — | Training & reference condition (`S=(0,0)`, deterministic, `coin_reward=3.0`) |
| `variant_start_shift` | `start_mode` | `"fixed"` | `"random_valid"` | Initial cell sampled uniformly over all 27 valid walkable cells (`coin_mask = 0`) |
| `variant_slip_shift` | `slip_prob` | `0.0` | `0.25` | 25% probability of perpendicular slip (`12.5%` left, `12.5%` right) on every step |
| `variant_reward_shift` | `coin_reward` | `3.0` | `0.2` | Coin bonus cut 15× (`+0.2`), making multi-step coin detours net negative |

Table 8 summarizes all `6,000` frozen-policy episodes (`3` agents $\times$ `5` seeds $\times$ `4` conditions $\times$ `100` episodes) from `experiments/results/robustness_summary.csv`, reporting per-seed mean $\pm$ 95% Student-$t$ confidence intervals ($df = 4$, $t_{0.975, 4} \approx 2.776$), deltas relative to `baseline` ($\Delta_v = \bar{x}_v - \bar{x}_{\text{baseline}}$), hazard rates, coins, steps, and within-condition competition ranks (`1` = best).

**Table 8:** Zero-retraining frozen-policy robustness benchmark (`gamma = 0.99`, `5` seeds $\times$ `100` held-out episodes = `500` episodes per `(agent, condition)`, `6,000` episodes total, `60/60` freeze-guard checks passed). Confidence intervals are 95% Student-$t$ CIs over per-seed means (`ddof=1`). Source: `experiments/results/robustness_summary.csv`.

| Condition | Agent | Mean Return $\pm$ 95% CI | $\Delta$ Return | Success Rate $\pm$ 95% CI | $\Delta$ Success (pp) | Hazard Rate | Coins | Steps | Rank (Ret / Suc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `dp` | $15.40 \pm 0.00$ | $+0.00$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 3.00 | 18.00 | #1 / #1 |
| `baseline` | `td` | $15.40 \pm 0.00$ | $+0.00$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 3.00 | 18.00 | #1 / #1 |
| `baseline` | `pg` | $13.44 \pm 0.75$ | $+0.00$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 2.00 | 12.80 | #3 / #1 |
| `variant_start_shift` | `dp` | $15.58 \pm 0.01$ | $+0.18$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 3.00 | 17.10 | #1 / #1 |
| `variant_start_shift` | `td` | $-4.83 \pm 1.53$ | $-20.23$ | $21.2\% \pm 5.6\%$ | $-78.8$ | $3.4\%$ | 1.04 | 48.63 | #3 / #3 |
| `variant_start_shift` | `pg` | $-2.84 \pm 4.07$ | $-16.28$ | $35.0\% \pm 16.8\%$ | $-65.0$ | $3.8\%$ | 0.74 | 40.93 | #2 / #2 |
| `variant_slip_shift` | `dp` | $0.03 \pm 1.55$ | $-15.37$ | $35.8\% \pm 7.0\%$ | $-64.2$ | $64.2\%$ | 2.08 | 16.84 | #2 / #2 |
| `variant_slip_shift` | `td` | $-1.56 \pm 1.81$ | $-16.96$ | $31.0\% \pm 6.4\%$ | $-69.0$ | $60.2\%$ | 1.86 | 21.09 | #3 / #3 |
| `variant_slip_shift` | `pg` | $2.49 \pm 1.82$ | $-10.95$ | $54.2\% \pm 12.3\%$ | $-45.8$ | $43.2\%$ | 1.70 | 18.51 | #1 / #1 |
| `variant_reward_shift` | `dp` | $7.00 \pm 0.00$ | $-8.40$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 3.00 | 18.00 | #2 / #1 |
| `variant_reward_shift` | `td` | $7.00 \pm 0.00$ | $-8.40$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 3.00 | 18.00 | #2 / #1 |
| `variant_reward_shift` | `pg` | $7.84 \pm 0.75$ | $-5.60$ | $100.0\% \pm 0.0\%$ | $+0.0$ | $0.0\%$ | 2.00 | 12.80 | #1 / #1 |

Figures 6–8 visualize these cross-condition shifts and their 95% confidence intervals.

![](../figures/fig_robustness_return_ci.png)

**Figure 6:** Mean held-out return ($\pm$ 95% Student-$t$ CI over `5` seeds) across `baseline` and all three single-factor shift variants for `dp`, `td`, and `pg` ($\gamma = 0.99$).

![](../figures/fig_robustness_success_ci.png)

**Figure 7:** Held-out goal success rate ($\pm$ 95% Student-$t$ CI over `5` seeds) across `baseline` and all three shift variants ($\gamma = 0.99$).

![](../figures/fig_robustness_delta_heatmap.png)

**Figure 8:** Performance shift relative to `baseline` ($\Delta$ mean return on left; $\Delta$ success rate in percentage points on right) across the three unseen variants.

#### Per-Variant Performance & Ranking Shifts

Crucially, **return rankings flipped relative to `baseline` (`dp = td > pg`) on all three shifted variants**:

- **Start-State Shift (`variant_start_shift`: `dp > pg > td`):** Value Iteration retains `100.0% ± 0.0%` success and *improves* mean return to `15.58 ± 0.01` ($\Delta = +0.18$, `17.10` mean steps) because synchronous Bellman sweeps compute optimal actions for all `216` active non-terminal states—and random valid starts lie slightly closer to coins/goal on average than `(0, 0)`. In sharp contrast, both model-free learners collapse (`td`: `-4.83 ± 1.53`, `21.2% ± 5.6%` success, $\Delta = -78.8\text{ pp}$, `48.63` mean steps; `pg`: `-2.84 ± 4.07`, `35.0% ± 16.8%` success, $\Delta = -65.0\text{ pp}$, `40.93` mean steps). Because baseline training always started at `(0, 0)`, off-trajectory `(cell, mask)` pairs remained unvisited, trapping greedy policies in wall-bump timeout loops (`td` drops from `#1` to `#3`).
- **Transition-Slip Shift (`variant_slip_shift`: `pg > dp > td`):** Introducing `slip_prob = 0.25` causes severe hazard collisions across all three algorithms (`43.2%–64.2%` hazard rate). Notably, `pg` reverses rank from `#3` on baseline to **`#1`** (`2.49 ± 1.82` return, `54.2% ± 12.3%` success, `43.2%` hazard rate), outperforming both `dp` (`0.03 ± 1.55`, `35.8% ± 7.0%` success, `64.2%` hazard) and `td` (`-1.56 ± 1.81`, `31.0% ± 6.4%` success, `60.2%` hazard). Because `pg`'s shorter two-coin trajectory (`12.8` baseline steps) exposes the agent to fewer slip opportunities near hazards `H1`–`H3` than `dp`/`td`'s longer 18-step three-coin route, its baseline suboptimality becomes a safety advantage under unmodeled transition noise.
- **Reward-Schedule Shift (`variant_reward_shift`: `pg > dp = td`):** Cutting `coin_reward` 15× from `3.0` to `0.2` preserves `100.0%` success for all agents, but `pg` again flips from `#3` to **`#1`** (`7.84 ± 0.75`, $\Delta = -5.60$) ahead of `dp` and `td` (`7.00 ± 0.00`, $\Delta = -8.40$). Frozen `dp` and `td` still execute the eight-step detour to `C1=(0,4)`—paying `-1.60` in step penalties (`8 × -0.2`) for only `+0.20` coin reward (a `-1.40` net loss relative to the `+8.40` ten-step two-coin optimum)—whereas `pg` already skipped `C1`.

#### Overall Robustness Assessment

No single family dominates every shift, revealing a clear **coverage vs. exposure trade-off**:
- **Best overall generalist (`dp`):** Value Iteration achieves the highest grand mean across all four conditions (`9.50` mean return, `83.95%` mean success vs. `5.23` / `72.30%` for `pg` and `4.00` / `63.05%` for `td`) and across the three unseen shifts alone (`7.54` mean return, `78.60%` success vs. `2.50` / `63.07%` for `pg` and `0.21` / `50.73%` for `td`), driven by complete state-space coverage on `variant_start_shift`.
- **Lowest degradation under dynamics and reward misspecification (`pg`):** Softmax REINFORCE ranks `#1` on both `variant_slip_shift` and `variant_reward_shift` with the smallest return drops ($\Delta = -10.95$ and $-5.60$), illustrating that optimal specialization to a deterministic baseline reward/transition model (`dp`, `td`) can increase fragility when dynamics or reward weights change unexpectedly.

#### Concrete Verified Failure Cases

Three representative failure episodes from `experiments/results/robustness_raw.csv` were independently re-executed and parity-verified via `experiments/analyze_failure_cases.py` (full step-by-step traces in `docs/failure_cases.md`):

1. **Case 1 — Unvisited-State Blind Spot (`variant_start_shift`, `seed=42`, `ep_idx=15`, `eval_seed=14215`):** Spawning directly on `C3=(4, 3)` with `coin_mask=000` (`state_id = 216`, never visited during fixed-start baseline training) leaves `td`'s Q-row untouched at `[15.0, 15.0, 15.0, 15.0]` and `pg`'s logits at `[0.0, 0.0, 0.0, 0.0]`. Greedy `argmax` tie-breaking moves `UP`: `td` subsequently lands on `(5, 3, 100)` (`state_id = 268`) and bumps `DOWN` into the bottom border for `57` consecutive steps (`steps = 60`, `total_reward = -9.00`), while `pg` reaches `(1, 4, 000)` (`state_id = 80`) and bumps `DOWN` into wall `(2, 4)` for `56` consecutive steps (`steps = 60`, `total_reward = -12.00`). On the exact same `eval_seed`, frozen `dp` collects all three coins and reaches `G` in `18` steps (`+15.40`). *(Animated comparison archived in `report/figures/failure_case1_start_shift.gif`.)*
2. **Case 2 — Risk-Blind Deterministic Pathing (`variant_slip_shift`, `td`, `seed=42`, `ep_idx=20`, `eval_seed=14220`):** Frozen `td` collects all three coins and reaches `(4, 5)` at step `20` (`+5.00`) one square above `G=(5, 5)`. On step `21`, intending `DOWN` into `G` (`Q = 9.800`) suffers a perpendicular `LEFT` slip into the hazard bottleneck `(4, 4)` (`+4.80`), sandwiched between `H2=(3, 4)` and `H3=(5, 4)`. On step `22`, selecting `RIGHT` (`Q = 9.502`) back toward `(4, 5)` slips `UP` into `H2=(3, 4)` (`-10.2` terminal reward, finishing at `-5.40` in `22` steps). *(Animated trajectory archived in `report/figures/failure_case2_slip_hazard.gif`.)*
3. **Case 3 — Frozen Reward Misspecification (`variant_reward_shift`, `ep_idx=0`, `eval_seed=14200` / `20100`):** Figure 9 contrasts the frozen 18-step three-coin `dp`/`td` route (`+7.00`, losing `-1.40` on the eight-step `C1` detour after `C3`) and `pg` seed `101`'s 18-step backtracking route (`+6.80`, `-1.60` below optimal) against `pg` seed `303`'s ten-step two-coin route (`+8.40`, collecting on-path `C2` and `C3` with zero detour).

![](../figures/failure_case3_reward_detour.png)

**Figure 9:** Concrete trajectory comparison on `variant_reward_shift` (`coin_reward = 0.2`, `ep_idx = 0`): frozen 18-step `dp`/`td` detour to `C1` (`+7.00`, left), frozen 18-step `pg` seed `101` backtrack (`+6.80`, center), and the optimal 10-step on-path two-coin route achieved by `pg` seed `303` (`+8.40`, right).

#### Reproducibility Artifacts

Every number and figure in Section 5 can be reproduced end-to-end from the repository root with:

```bash
MPLBACKEND=Agg python -m gridquest.eval.evaluate
MPLBACKEND=Agg python -m gridquest.eval.robustness
MPLBACKEND=Agg python experiments/analyze_failure_cases.py
```

Key archived artifacts: `experiments/results/baseline_raw.csv`, `experiments/results/baseline_summary.csv`, `experiments/results/baseline_training_curves.json`, `experiments/results/robustness_raw.csv`, `experiments/results/robustness_summary.csv`, `experiments/results/variant_configs.json`, `experiments/results/seeds.json`, and `docs/failure_cases.md`.

---

## 6. Challenges, Limitations, Conclusion & References

### 6.1 Methodological & Representation Limitations

1. **Exponential tabular state explosion:** Restoring the Markov property via a $K$-bit coin mask yields encoded state-space size $|\mathcal{S}_{\text{encoded}}| = H \cdot W \cdot 2^K$. For our $6 \times 6$, $K = 3$ board, $|\mathcal{S}_{\text{encoded}}| = 36 \times 8 = 288$ (`216` active non-terminal states), making exact Bellman sweeps and tabular Q/logit tables trivial. Scaling to a $50 \times 50$ grid with $K = 20$ collectible items, however, explodes to:
   $$|\mathcal{S}_{\text{encoded}}| = 50 \times 50 \times 2^{20} = 2{,}621{,}440{,}000 \approx 2.62 \times 10^9 \text{ states.}$$
   Storing a single `float64` state-value table $V(s)$ alone would require `20.97 GB` (`19.53 GiB`) of RAM (`83.89 GB` / `78.12 GiB` for a four-action $Q(s, a)$ table), and each DP Bellman sweep scales as $O(|\mathcal{S}|^2 |\mathcal{A}|)$ in dense form—rendering tabular DP, Q-Learning, and tabular REINFORCE computationally intractable without function approximation (Sutton & Barto, 2018).
2. **Model dependence vs. exploration coverage:** Value Iteration relies on an exact, stationary transition model $P(s', r \mid s, a)$ (Bellman, 1957). When the deployment physics diverge from the assumed model (`slip_prob = 0.25` vs. `0.0`), DP suffers a `64.2%` hazard rate because it never priced transition risk into its backups. Conversely, tabular model-free methods (`td`, `pg`) need no transition model, but training from a single fixed start `S=(0, 0)` leaves off-trajectory states like `s = 216` completely unvisited, causing catastrophic generalization collapse (`21.2%–35.0%` success) on `variant_start_shift`.
3. **Policy-gradient variance and compute sensitivity:** As established in the baseline ablation (Section 3.3, Table 3), removing the learned value baseline severely degrades REINFORCE stability. Even *with* the online state-value baseline and linear entropy annealing, Monte Carlo policy gradients (Williams, 1992) still exhibit substantially higher seed-to-seed variance (`± 0.61` on baseline; `± 4.07` 95% CI on `variant_start_shift`), require `2×` more episodes (`10,000` vs. `5,000`) and `3.2×` more wall-clock compute (`10.45 s` vs. `3.25 s`) than Q-Learning, and still converge to two-coin local optima (`13.44`) rather than the global three-coin optimum (`15.40`).
4. **Reward-shaping and horizon sensitivity:** The baseline reward schedule (`step_penalty = -0.2`, `coin_reward = +3.0`) gives the eight-step detour to `C1=(0, 4)` a narrow net undiscounted margin of $+3.0 - 8 \times 0.2 = +1.40$ (and discounted margin $13.570462 - 12.987554 = +0.582908$ at $\gamma = 0.99$, which reverses at $\gamma = 0.95$). When `coin_reward` drops to `+0.2` in `variant_reward_shift`, that margin flips to $-1.40$, exposing how scalar value/policy tables hard-code training reward weights and cannot adapt without replanning or reward-conditioned representations.

### 6.2 Conclusion & Future Work

GridQuest-RL provides a clean, fully reproducible controlled testbed comparing exact Dynamic Programming, off-policy Temporal-Difference learning, and on-policy Policy Gradients on the same $\gamma = 0.99$ MDP (`6,000` frozen-policy episodes, `60/60` freeze-guard checks passed). On the deterministic baseline, `dp` (`0.018 s`) and optimistically initialized `td` (`3.253 s`) both achieve the exact `15.40` three-coin optimum with zero seed variance, while `pg` (`10.446 s`) achieves `100.0%` success via shorter two-coin routes (`13.44 ± 0.61`). Under unseen single-factor shifts, however, rankings flip on every variant: `dp` dominates state-space generalization (`100.0%` success on `variant_start_shift`), while `pg`'s shorter, lower-exposure trajectories unexpectedly take `#1` under both `variant_slip_shift` (`+2.49`, `54.2%` success) and `variant_reward_shift` (`+7.84`).

Four concrete engineering directions address the limitations identified above:

- **Neural function approximation (DQN / PPO):** Replace dense `(288, 4)` tables with compact spatial and coin-mask features (e.g., normalized coordinates, local obstacle/hazard sensors, and remaining-coin indicators) to scale gracefully to large $H \times W$ grids and generalize smoothly across unvisited start states.
- **Actor-Critic variance reduction (A2C / GAE):** Replace full-episode Monte Carlo returns in REINFORCE with bootstrapped advantage estimation (Generalized Advantage Estimation) to cut gradient variance, lower episode budgets, and escape two-coin local optima.
- **Domain randomization & exploring starts:** Randomize initial states and inject mild action-slip noise during training so model-free policies visit the entire reachable state space and learn safety margins around hazard corridors like `(4, 4)`.
- **Risk-sensitive & reward-adaptive objectives:** Incorporate Conditional Value-at-Risk (CVaR) or pessimistic Bellman backups for stochastic safety, and Successor Features with Generalized Policy Improvement (SF+GPI) or reward-conditioned policies $\pi(a \mid s, w_{\text{coin}})$ for zero-shot adaptation to reward shifts.

### 6.3 References

- Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
