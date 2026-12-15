# GridQuest-RL — 15-Minute Defense & Individual Viva Q&A Cheat Sheet

> **Purpose:** Concise, evidence-backed **3-bullet model answers** for the live AIE322 oral defense so every teammate can confidently answer both whole-project fundamentals and cross-role questions. All metrics below are verified verbatim against `experiments/results/baseline_summary.csv`, `experiments/results/robustness_summary.csv`, and `docs/failure_cases.md`.

---

## Part A — 5 Whole-Project Fundamental Questions

### Q1. Why did you add a 3-bit coin mask to the `(row, col)` state, and how many states are actually active?
- **Markov property:** Without tracking which coins have already been collected, entering a coin cell (`C1=(0,4)`, `C2=(2,1)`, `C3=(4,3)`) would yield `+3.0` on the first visit and `0.0` on revisits—making rewards history-dependent and non-Markovian.
- **Bitmask encoding:** Encoding `state_id = ((row * 6 + col) << 3) | coin_mask` (`coin_mask` $\in \{0, \dots, 7\}$, $2^3 = 8$) turns every state into a complete sufficient statistic for future transitions and rewards.
- **Exact state breakdown:** Out of `36 × 8 = 288` encoded indices, `27` walkable non-terminal cells yield **`216` active non-terminal states**, plus `32` terminal successor states (`G` + `H1–H3`) and `40` unreachable wall indices (`5 × 8`).

### Q2. Why does the entire benchmark fix $\gamma = 0.99$ instead of $\gamma = 0.95$?
- **Policy flip under discounting:** At $\gamma = 0.95$, heavy discounting makes the `8`-step detour to `C1=(0,4)` unattractive, so the `10`-step `2`-coin route (`R_total = 14.00`, $V^*_{0.95}(s_0) = 9.610218$) beats the `18`-step `3`-coin route.
- **Three-coin optimality at $\gamma = 0.99$:** Raising $\gamma$ to `0.99` preserves long-horizon credit so the `18`-step `3`-coin path (`C2 → C3 → C1 → G`, `R_total = 15.40`, $V^*_{0.99}(s_0) = 13.570462$) strictly beats the `10`-step `2`-coin path ($G_0 = 12.987554$).
- **Fair algorithmic challenge:** Fixing `ExperimentConfig.gamma = 0.99` across `dp`, `td`, and `pg` tests whether model-free learners can escape the strong `14.00` two-coin local optimum to find the true `15.40` global optimum.

### Q3. How did you prevent data leakage between training, tuning, and evaluation—and prove zero retraining in the bonus benchmark?
- **Disjoint paired seeding:** All agents train strictly on `ENV_PRESETS["baseline"]` over `TRAIN_SEEDS = (42, 101, 202, 303, 404)`, while evaluation derives non-overlapping episode seeds via `make_eval_seed(train_seed, ep_idx) = 10_000 + train_seed * 100 + ep_idx` and spawns independent `env` and `agent` RNG streams via `np.random.SeedSequence(eval_seed).spawn(2)`.
- **Strict baseline-only tuning:** Both the `12`-config Q-Learning sweep (`experiments/sweep_td.py`) and the REINFORCE ablation (`experiments/ablation_pg.py`) used only `baseline`; all three shift variants stayed completely unseen until final frozen evaluation.
- **Programmatic freeze guard:** `src/gridquest/eval/robustness.py` never imports or calls `train()`; it loads the `15` `.npz` checkpoints and asserts `np.array_equal(before_policy, agent.get_policy())` around every rollout (`60/60` checks passed across `6,000` episodes).

### Q4. How do DP, TD, and PG compare on the deterministic baseline across optimality, compute, and stability?
- **Optimality:** Both `dp` (`ValueIterationAgent`) and optimistically initialized `td` (`QLearningAgent`) achieve the exact `15.40 ± 0.00` three-coin optimum across all `500` held-out episodes (`100.0%` success, `18.00` steps), whereas `pg` (`ReinforceAgent`) achieves `100.0%` success on shorter `2`-coin local optima (`13.44 ± 0.61`, `12.80` steps).
- **Sample & compute efficiency:** Using the exact transition model, `dp` converges in `20` sweeps (`0.018 ± 0.000 s`), ~`185×` faster than `td` (`5,000` episodes, `3.253 ± 0.122 s`) and ~`595×` faster than `pg` (`10,000` episodes, `10.446 ± 4.602 s`).
- **Multi-seed stability:** `dp` and `td` exhibit `0.00` across-seed std, whereas `pg` has `± 0.61` across-seed std (`seed 303`: `14.00`; `seeds 42/202/404`: `13.60`; `seed 101`: `12.40`) due to high-variance Monte Carlo gradient estimates.

### Q5. (Section 7 Viva Synthesis) What was the most surprising frozen-policy robustness discovery, and what single 1-week improvement would help most?
- **Most surprising discovery:** Return rankings **inverted on all three shifted variants** relative to baseline (`dp = td > pg`): `pg`'s baseline suboptimality (skipping `C1` for a shorter `12.8`-step route) unexpectedly made it **`#1` on both `variant_slip_shift`** (`2.49 ± 1.82`, `54.2%` success vs. DP `0.03` / `35.8%` and TD `-1.56` / `31.0%`) **and `variant_reward_shift`** (`7.84 ± 0.75` vs. `7.00 ± 0.00` for DP/TD).
- **Coverage vs. exposure trade-off:** `dp` remains the strongest overall generalist (`9.50` grand mean across 4 conditions; `100.0%` / `15.58 ± 0.01` on `variant_start_shift`), while fixed-start model-free agents collapse to `21.2%–35.0%` on unseen start cells due to untouched table rows (`s = 216`).
- **Highest-impact 1-week improvement:** Add **exploring starts + mild slip domain randomization** (`p_slip ~ U[0, 0.15]`) during model-free training paired with an **Actor-Critic (A2C/PPO) or compact feature-based DQN**—fixing unvisited start-state blind spots, pricing hazard-corridor risk, and escaping tabular $H \cdot W \cdot 2^K$ scaling in one upgrade.

---

## Part B — 15 Role-Specific Questions (3 per Teammate)

### Role 1: `@AbooSalh` — Team Lead & Environment Architect (`role:env`)

#### Q1.1 How do you guarantee zero mismatch between `GridQuestEnv.step()` and `get_transition_model()`?
- **Single source of truth:** Both `step()` and `get_transition_model()` delegate movement, wall bouncing, one-time coin pickup, and terminal checks to the same helper `_resolve_deterministic_move()`.
- **Exact slip merging:** For `slip_prob > 0`, `get_transition_model()` weights intended `(1 - p)` and perpendicular `(a ± 1) % 4` (`p / 2` each) outcomes, merging identical `(next_state, reward, terminated)` tuples so probabilities sum to `1.0` exactly.
- **Automated parity tests:** `tests/test_env.py` checks transition normalization across all `216 × 4 = 864` active state–action pairs and verifies exact empirical match against `step()`.

#### Q1.2 Why is `coin_mask` initialized to `0` on `reset()` even when `variant_start_shift` spawns directly on a coin cell?
- **Consistent "on-entry" reward semantics:** Coins are awarded only upon transitioning *into* a coin cell during `step()`, never for free during `reset()`, matching standard Gym/MDP transition-reward definitions.
- **Exact state-space coverage:** Spawning on `C3=(4,3)` with `coin_mask = 000` produces reachable state `s = 216`, which exposed our Case 1 blind spot (`td` and `pg` never visited `s = 216` from `(0,0)`).
- **Clever DP exploitation:** Because DP plans over all `216` active states, at `(4, 3, 000)` it intentionally bumps wall `(4, 2)` via `LEFT` on step `1` to re-enter `(4, 3)` and collect `C3` (`+2.80`), still finishing in `18` steps (`+15.40`).

#### Q1.3 Why does the `BaseAgent` contract require a `(288, 4)` row-stochastic policy and a `greedy` flag in `select_action()`?
- **Algorithm-agnostic evaluation:** Exposing `train()`, `select_action(state, greedy, rng)`, `get_policy()`, and `save()`/`load()` lets `evaluate.py` and `robustness.py` run identical frozen-policy code across DP, TD, and PG.
- **Bit-for-bit reproducibility:** `greedy=True` enforces deterministic `int(np.argmax(...))` (lowest-index tie-break) across all three families, eliminating evaluation sampling noise while `greedy=False` supports stochastic training/sampling via `rng`.
- **Integrity checks:** `validate_policy()` enforces shape `(288, 4)`, finiteness, non-negativity, and row sums `== 1.0` (`rtol=0.0`), catching NaNs or zeroed rows before serialization (`allow_pickle=False`).

---

### Role 2: `@yomnaElmenawy` — Dynamic Programming & Analytical Plots (`role:dp`)

#### Q2.1 Why does Value Iteration converge in exactly `20` sweeps on `baseline`, and why is `V*(s)` identical across all 5 seeds?
- **Shortest-horizon propagation:** On the deterministic baseline, the longest optimal path from any active state to `G` (including all 3 coins) has finite length; synchronous Bellman optimality backups propagate exact values backward in `19` sweeps and verify $\Delta_{20} = 0.0 < \theta = 10^{-8}$ on sweep `20`.
- **Contraction guarantee:** Since $\gamma = 0.99 < 1$, the Bellman optimality operator is a $\gamma$-contraction in the sup-norm, guaranteeing unique convergence to $V^*$ from $V_0 = \mathbf{0}$ in `0.018 s`.
- **Zero sampling:** Because DP reads the deterministic transition matrix directly and breaks ties deterministically (`np.argmax`), the `seed` argument has no effect—yielding bit-identical $V^*$, $Q^*$, and $\pi^*$ across all `5` seeds.

#### Q2.2 Why does Value Iteration win `variant_start_shift` (`15.58 ± 0.01`, `100%`) yet drop to `35.8%` success on `variant_slip_shift`?
- **Global state coverage:** Synchronous sweeps update all `216` non-terminal states simultaneously—even states never reached from `(0,0)`—so DP acts optimally from all `27` random start cells (`17.10` mean steps, `+0.18` higher return than baseline).
- **Model mismatch under slip:** The frozen DP policy was planned using `baseline`'s deterministic transition matrix (`slip_prob = 0.0`), so it never priced the `25%` perpendicular slip risk near hazards `H1–H3`.
- **Exposure amplification:** Because DP's `18`-step three-coin route repeatedly passes adjacent to `H1`, `H2`, and `H3`, `64.2%` of episodes terminate in a hazard under `slip_prob = 0.25` (`0.03 ± 1.55` mean return).

#### Q2.3 How do your analytical plots in `src/gridquest/viz/plots.py` avoid misleading visual comparisons?
- **Fixed agent color mapping:** `AGENT_COLORS` binds each algorithm to a consistent color (`value_iteration` blue, `q_learning` orange, `reinforce` aqua) regardless of condition rank, preventing rank-flip confusion.
- **Exact precision & log floor:** `plot_convergence()` plots unrounded Bellman residuals on a log y-axis (flooring exact `0.0` at `1e-16` with an explicit annotation), preserving the `< 1e-6` convergence tail down to $\theta = 10^{-8}$.
- **Explicit uncertainty bars:** Multi-seed learning curves display `mean ± 1 std` across the `5` seeds, and robustness bars display `95%` Student-$t$ confidence intervals ($df = 4$, $t_{0.975, 4} \approx 2.776$) alongside a diverging delta heatmap (`plot_robustness_delta_heatmap`).

---

### Role 3: `@Abdullrahmanalkady-cmd` — Temporal-Difference & Tuning (`role:td`)

#### Q3.1 Why was optimistic initialization ($Q_0 = 15.0$) crucial for Q-Learning to beat the `14.00` local optimum?
- **Two-coin trap:** Under standard zero initialization ($Q_0 = 0$), once Q-Learning discovers the `10`-step `2`-coin route (`R_total = 14.00`, discounted `12.987554`), greedy exploitation rarely explores the `8`-step detour up to `C1=(0,4)`.
- **Systematic exploration bonus:** Initializing all `288 × 4` entries to `Q_0 = 15.0` makes unvisited actions look better than early `2`-coin estimates, forcing the agent to visit off-path cells and discover the `15.40` three-coin optimum (`V* = 13.570462`).
- **Sweep verification:** In `experiments/sweep_td.py` (`12` configs × `5` seeds), all `12` configs with $Q_0 = 15.0$ achieved `15.40 ± 0.00`; `alpha = 0.20, epsilon_decay = 0.9985` won rank `#1` via highest final-100 training return (`13.77`) and low final TD error (`0.0057`).

#### Q3.2 Why does Q-Learning bootstrap on `truncated=True` (`max_steps=60`) but NOT on `terminated=True` (`G` or `H`)?
- **True vs. artificial endings:** Entering `G` or `H` permanently ends the MDP (`future value = 0`), so $(1 - \mathbf{1}_{\text{term}})$ sets the target to pure immediate reward $y_t = r_{t+1}$.
- **Horizon cutoff preservation:** Hitting `max_steps = 60` is a simulator time limit, not a zero-value absorbing state; zeroing bootstrapping on truncation would falsely teach the agent that boundary cells have zero future value.
- **Exact Bellman alignment:** Keeping `gamma * max(Q[s'])` on `truncated=True` keeps Q-Learning's fixed point aligned with the infinite-horizon discounted Bellman equation solved by Value Iteration.

#### Q3.3 Walk through both Case 2 (`ep_idx=20`) and Supplementary Case 2b (`ep_idx=39`) for Q-Learning under `variant_slip_shift`.
- **Case 2 (`eval_seed=14220`, bottleneck slip):** After collecting all `3` coins (`+5.00` at `(4,5)` on step `20`), `td` commands `DOWN` toward `G` (`Q = 9.800`) but slips `LEFT` into `(4,4)`; on step `22`, `RIGHT` (`Q = 9.502`) slips `UP` into `H2=(3,4)` (`-10.2`, finishing `-5.40`).
- **Case 2b (`eval_seed=14239`, early mid-route slip):** After grabbing `C2=(2,1)` at step `3`, `td` reaches `(3,2,010)` at step `5` (`Q = [-10.2, 12.2087, 11.8867, 11.5689]`), commands `RIGHT` directly beneath `H1=(2,2)`, and slips `UP` into `H1` on step `6` (`-8.20`).
- **Aggregate impact:** Because deterministic training assumed zero slip, `td` treats hazard-adjacent tiles as safe, dropping `-69.0 pp` in success (`100.0% → 31.0%`) with a `60.2%` hazard rate (`-1.56 ± 1.81` return).

---

### Role 4: `@Mostafa-abozead` — Policy Gradient & Stability (`role:pg`)

#### Q4.1 What did your `experiments/ablation_pg.py` study prove about subtracting a state-value baseline $b(s)$?
- **Unbiased variance reduction:** Subtracting $b(s_t)$ before updating $b(s_t) \leftarrow b(s_t) + 0.10(G_t - b(s_t))$ leaves $\mathbb{E}[\nabla_\theta \log \pi_\theta(a|s) b(s)] = 0$ unbiased while centering advantages $A_t = G_t - b(s_t)$.
- **Eliminates catastrophic collapse:** Without $b(s)$, `3/5` seeds collapsed into `60`-step timeout loops (`-12.00`, `-9.00`, `-9.00`; final-500 mean `-0.43 ± 11.78`), whereas *with* $b(s)$ all `5/5` seeds converged reliably (`13.40 ± 0.56`).
- **Speedup from shorter episodes:** Removing timeout collapses also cut worst-case seed training time from `47.6 s` down to `10.0–27.8 s` in the ablation (`10.446 ± 4.602 s` in the unified benchmark).

#### Q4.2 Why did Softmax REINFORCE stop at `13.44 ± 0.61` (`2` coins) instead of finding the `15.40` three-coin optimum?
- **Monte Carlo credit-assignment variance:** Unlike one-step TD bootstrapping, REINFORCE waits for full episode returns $G_t$, making it noisy to assign credit to the specific `8`-step detour toward `C1=(0,4)` late in an episode.
- **Entropy-annealing commitment:** Once linear entropy regularization decays from `0.03` toward `0.001`, softmax probabilities sharpen around the dominant goal-reaching `2`-coin route (`seed 303`: `10` steps / `14.00`; `seeds 42, 202, 404`: `12` steps / `13.60`; `seed 101`: `18` steps / `12.40`).
- **No optimistic pull:** Starting from uniform zero logits ($\theta_0 = \mathbf{0}$) provides no optimistic pull toward rarely visited detour states once a reliable `+13.6`–`+14.0` corridor is found.

#### Q4.3 Why did REINFORCE flip from `#3` on baseline to `#1` on BOTH `variant_slip_shift` and `variant_reward_shift`?
- **Lower hazard exposure (`variant_slip_shift`):** By taking shorter `2`-coin routes (`12.80` baseline steps vs. `18.00` for DP/TD), `pg` spends fewer steps next to hazards `H1–H3`, cutting hazard rate to `43.2%` (vs. `64.2%` DP, `60.2%` TD) and achieving `#1` return (`2.49 ± 1.82`, `54.2%` success).
- **Avoids unprofitable `C1` detour (`variant_reward_shift`):** When `coin_reward` drops `15×` to `+0.2`, the `8`-step `C1` detour loses `-1.40` (`-1.60` steps + `+0.20` coin). Frozen `dp`/`td` drop to `7.00 ± 0.00`, whereas `pg` already skipped `C1` on `4/5` seeds and ranks `#1` (`7.84 ± 0.75`; `seed 303` hits exact `+8.40` optimum).
- **Seed-level caveat (`Case 3`):** `pg` is not immune—`seed 101` (`eval_seed=20100`) still backtracks `18` steps for `C1` (`+6.80`), proving why reward-conditioned policies or SF+GPI are needed for guaranteed adaptation.

---

### Role 5: `@Omaral-Mukhtar` — Evaluation, 2D Renderer & Robustness Lead (`role:eval-viz`)

#### Q5.1 Why did you build the 2D renderer in pure Matplotlib (`MPLBACKEND=Agg`) + `PillowWriter` instead of Pygame?
- **Headless CI compatibility:** GitHub Actions runners have no display server; `MPLBACKEND=Agg` renders pixel-accurate `6×6` frames and `.gif` animations deterministically with zero X11/SDL dependencies.
- **Exact matrix orientation & bitmask fidelity:** Mapping `(row, col)` to `(x=col, y=row)` with `ax.invert_yaxis()` puts `S=(0,0)` top-left and `G=(5,5)` bottom-right, while drawing coins only when `(coin_mask & (1 << bit)) == 0` (at lower `zorder` than the agent) visualizes pickups and `variant_start_shift` coin spawns cleanly.
- **Resource safety & compactness:** `record_episode_gif()` holds the terminal frame for extra ticks so Goal/Hazard endings are legible, keeps baseline GIFs under `150 KB`, and always calls `plt.close(fig)` inside `try ... finally`.

#### Q5.2 Why do we report BOTH per-seed std / 95% Student-$t$ CI AND all-episode std—and how does `compute_ci95()` handle zero variance?
- **Preventing pseudo-replication:** The `100` episodes from one trained seed share the same frozen policy and are not independent training runs; treating `500` episodes as `500` independent samples artificially shrinks error bars.
- **Proper inference unit ($n = 5$ seeds):** `robustness.py` aggregates each seed's `100`-episode mean first, then computes `mean ± t_{0.975, 4} * s / sqrt(5)` ($t_{0.975, 4} \approx 2.776$), reflecting true algorithm-level variability across random training runs.
- **Zero-variance guard:** When all `5` seeds yield identical means (e.g., deterministic `dp`/`td` on `baseline` and `variant_reward_shift`), `math.isclose(std, 0.0, abs_tol=1e-15)` explicitly returns `0.0` halfwidth instead of `NaN`.

#### Q5.3 How does `robustness.py` programmatically prove that all 3 shifts are single-factor and zero-retraining?
- **Single-factor config diff:** `validate_single_factor_variants(ENV_PRESETS)` compares every field of each variant's `EnvConfig` against `baseline` and raises `ValueError` unless **exactly 1 field differs** (`start_mode`, `slip_prob`, or `coin_reward`), dumping the verified diff to `experiments/results/variant_configs.json`.
- **Zero-retraining architecture:** `robustness.py` loads the `15` pre-trained checkpoints from `experiments/checkpoints/` via `agent.load()` and never calls `agent.train()`; `tests/test_eval.py` enforces this by raising an error if a mock agent's `train()` is ever touched.
- **Explicit runtime freeze guard:** Before and after every `(agent, seed, condition)` evaluation block, `evaluate_with_freeze_guard()` checks `if not np.array_equal(before_policy, agent.get_policy()): raise RuntimeError(...)` (active even under `python -O`), passing all `60/60` checks across `6,000` episodes.
