# Sections 3–4: Algorithms, Architecture & Experimental Setup

---

## 3. Reinforcement Learning Algorithms

All three RL agent families operate on the 6×6 `GridQuestEnv` discrete MDP with state space $|\mathcal{S}| = 288$ (36 grid cells $\times$ 8 3-bit coin masks; 216 reachable non-terminal states) and action space $|\mathcal{A}| = 4$ (`UP`, `RIGHT`, `DOWN`, `LEFT`).

### 3.1 Dynamic Programming — Value Iteration (DP)

**Algorithm Overview.** Value Iteration is a **model-based** dynamic programming method. Unlike the TD and PG agents, it never interacts with the environment through episodes: it plans directly with the exact transition dynamics $P(s', r \mid s, a)$ and computes the optimal state-value function $V^*(s)$ for every state at once. Because it has full knowledge of the MDP, it serves as the **optimal reference (upper bound)** against which the model-free agents are compared.

**Model-Based Assumption.** The agent reads the complete model from `env.get_transition_model()`, a mapping

$$P[s][a] = \big[(p_i,\; s'_i,\; r_i,\; d_i)\big]_i,$$

where each tuple gives the probability $p_i$ of landing in $s'_i$ with reward $r_i$ and termination flag $d_i \in \{0, 1\}$. The mapping is defined only over the 216 reachable non-terminal states. Goal and hazard states appear only as successors, and wall cells never appear at all. Their values are fixed at $V(s) = 0$. In the deterministic `baseline` preset every action has a single outcome with $p = 1$. Under `variant_slip_shift`, an action has up to three outcomes (intended direction with $0.75$, each perpendicular direction with $0.125$).

**Bellman Optimality Backup.** Starting from $V_0(s) = 0$, each sweep $k$ applies the Bellman optimality operator to every non-terminal state:

$$V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{i} p_i \Big[ r_i + \gamma \,(1 - d_i)\, V_k(s'_i) \Big].$$

The $(1 - d_i)$ factor removes the bootstrap term on true termination (goal or hazard), matching the terminal handling of the TD update in Section 3.2. Updates are **synchronous**: all states in sweep $k+1$ read the frozen copy $V_k$, so the result does not depend on state ordering.

**Convergence Criterion.** After each sweep we record the Bellman residual (sup-norm change)

$$\Delta_k = \max_{s \in \mathcal{S}} \big| V_{k+1}(s) - V_k(s) \big|,$$

and stop once $\Delta_k < \theta$ with $\theta = 10^{-8}$, or after a safety cap of $10{,}000$ sweeps (reported as `converged = False`). For $\gamma < 1$ the Bellman optimality operator is a $\gamma$-contraction in the sup-norm, so $V_k \to V^*$ geometrically from any initialization. The sequence $(\Delta_k)$ is returned as the `convergence_curve` metric and plotted on a log scale.

**Policy Extraction.** From the converged values we compute the action values and a deterministic greedy policy:

$$Q(s, a) = \sum_{i} p_i \Big[ r_i + \gamma \,(1 - d_i)\, V(s'_i) \Big], \qquad \pi(a \mid s) = \mathbb{1}\Big[a = \arg\max_{a'} Q(s, a')\Big].$$

Ties are broken deterministically toward the lowest action index (`np.argmax`). Non-terminal rows of the `(288, 4)` policy are one-hot. Terminal and wall rows, which are never acted in, are kept uniform ($0.25$ each) so that every row satisfies the row-stochastic `get_policy()` contract. Because planning involves no sampling, the `seed` argument to `train()` has no effect and all training seeds yield bit-identical $V$ and $\pi$.

**Verification Against the Analytical Optimum.** On `baseline` with $\gamma = 0.99$, Value Iteration reaches $\Delta_k = 0$ after **20 sweeps** (about $0.02$ s). It recovers $V^*(s_0) = 13.570462$ at the start state $s_0 = (0, 0, \text{coin\_mask}=0)$, exactly the hand-derived optimum in `docs/mdp_specification.md` §5.2. The greedy rollout follows the 18-step route `C2 → C3 → C1 → G`, collecting all three coins for an undiscounted return of $15.40$. As a cross-check, rerunning at $\gamma = 0.95$ reproduces the §5.1 optimum $V^*(s_0) = 9.610218$ (10-step, two-coin route), confirming that the choice of $\gamma$ changes the optimal policy itself. Both values are enforced in `tests/test_value_iteration.py`.

---

### 3.2 Temporal-Difference Control — Tabular Q-Learning (TD)

**Algorithm Overview.** Q-Learning is a **model-free, off-policy** temporal-difference (TD) control algorithm that learns the optimal action-value function $Q^*(s, a)$ directly from environment interactions $(s_t, a_t, r_t, s_{t+1})$ without requiring access to the exact transition dynamics $P(s', r \mid s, a)$.

**Tabular Representation & Optimistic Initialization.** We maintain a dense table $Q \in \mathbb{R}^{288 \times 4}$ initialized optimistically to $Q_0(s, a) = 15.0$:

$$Q_0(s, a) = 15.0 \quad \forall s \in \mathcal{S},\; a \in \mathcal{A}.$$

Under $\gamma = 0.99$, the global optimum collects all three coins (`C2 -> C3 -> C1 -> G`, undiscounted return `15.40` in `18` steps, $V^*(s_0) = 13.570462$), whereas skipping `C1=(0, 4)` produces a 2-coin local optimum (undiscounted return `14.00` in `10` steps, discounted value $12.987554$). Optimistic initialization encourages systematic exploration of the 8-step detour to `C1` before greedy exploitation settles.

**TD Update Rule.** After executing action $a_t$ in state $s_t$, observing reward $r_t$ and next state $s_{t+1}$ (with terminal indicator $\mathbb{I}_{\text{term}}$), the TD target $y_t$, TD error $\delta_t$, and table update are:

$$y_t = r_t + \gamma (1 - \mathbb{I}_{\text{term}}) \max_{a' \in \mathcal{A}} Q(s_{t+1}, a')$$

$$\delta_t = y_t - Q(s_t, a_t)$$

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \, \delta_t$$

Note that bootstrapping is zeroed out strictly on true environment termination (`terminated=True`, i.e., reaching the goal or hitting a hazard), while horizon truncation (`truncated=True` at `max_steps = 60`) preserves the bootstrap term.

**Exploration Strategy ($\epsilon$-Greedy with Exponential Decay).** During training, the behavior policy selects a uniformly random action with probability $\epsilon_k$ and a uniformly tie-broken greedy action from $\arg\max_a Q(s_t, a)$ with probability $1 - \epsilon_k$. After each episode $k$, $\epsilon_k$ decays exponentially toward a floor $\epsilon_{\text{end}}$:

$$\epsilon_{k+1} = \max\left(\epsilon_{\text{end}},\; \epsilon_k \cdot \lambda_\epsilon\right), \quad \epsilon_0 = 1.0.$$

**Frozen Evaluation Policy.** Once training completes, exploration is disabled ($\epsilon = 0$) and the frozen deterministic policy $\pi(a \mid s) \in \{0, 1\}^{288 \times 4}$ assigns probability $1.0$ to $\arg\max_a Q(s, a)$ (deterministic tie-break) for every state $s \in \mathcal{S}$ and $0.0$ to all other actions.

---

### 3.3 Policy Gradient — Tabular Softmax REINFORCE with Baseline (PG)

> **Owner:** `@Mostafa-abozead` (`role:pg`) — *To be completed in PG report PR.*

<!-- Softmax parameterization, Monte-Carlo return G_t, baseline subtraction, and gradient ascent update -->

---

## 4. Software Architecture & Hyperparameter Setup

### 4.1 Unified Agent Architecture (`BaseAgent` Contract)

To guarantee fair comparison and interchangeable evaluation across DP, TD, and PG, every algorithm subclasses `BaseAgent` (`src/gridquest/agents/base.py`) and implements a unified contract:

| Interface Method | Contract & Guarantees |
| :--- | :--- |
| `train(env, seed, **kwargs)` | Trains solely on the `baseline` preset using `make_rng(seed)` and returns a validated metrics dictionary containing `train_time_sec`, `convergence_curve`, and algorithm-specific diagnostics (e.g., per-episode `episode_returns`, `td_errors`, `epsilons`). |
| `select_action(state, greedy, rng)` | When `greedy=True`, deterministically selects `int(np.argmax(...))` for bit-for-bit reproducible frozen evaluation; when `greedy=False`, samples stochastically using `rng` (with uniform tie-breaking among equal-max Q-values). |
| `get_policy()` | Returns a validated `(288, 4)` row-stochastic NumPy array representing $\pi(a \mid s)$ across all 288 states (including unreachable wall/terminal rows). |
| `save(path)` / `load(path)` | Persists and restores frozen parameters to `.npz` checkpoints with exact bit-for-bit greedy action parity. |

For **Value Iteration** (`src/gridquest/agents/value_iteration.py`), `ValueIterationAgent` is implemented in pure NumPy and plans over the exact transition model, storing the `(288,)` value table `V`, the `(288, 4)` action-value table `Q`, the one-hot policy, and $\gamma$ in `.npz` checkpoints.

For **Q-Learning** (`src/gridquest/agents/q_learning.py`), `QLearningAgent` is implemented in pure NumPy with zero external RL libraries, storing the `(288, 4)` `q_table` alongside hyperparameters (`alpha`, `gamma`, `epsilon_*`, `n_episodes`, `q_init`) in `.npz` checkpoints.

### 4.2 Seeding & Anti-Leakage Protocol

- **Training Seeds:** All model-free agents and sweeps are trained across the 5 canonical seeds `TRAIN_SEEDS = (42, 101, 202, 303, 404)`.
- **Held-Out Evaluation Seeds:** Evaluation episodes derive non-overlapping deterministic seeds via `make_eval_seed(train_seed, episode_idx) = 10_000 + train_seed * 100 + episode_idx` (`EVAL_EPISODES_PER_SEED = 100`).
- **Strict Baseline-Only Tuning:** All hyperparameter tuning is conducted exclusively on `ENV_PRESETS["baseline"]`. The three robustness shift variants (`variant_start_shift`, `variant_slip_shift`, `variant_reward_shift`) remain strictly held-out during training and tuning.

### 4.3 TD (Q-Learning) Hyperparameter Sweep & Final Configuration

We performed a baseline-only grid search (`experiments/sweep_td.py`) over learning rate $\alpha \in \{0.10, 0.20, 0.30, 0.50\}$ and exponential decay factor $\lambda_\epsilon \in \{0.9985, 0.9990, 0.9995\}$ (12 configurations $\times$ 5 `TRAIN_SEEDS`, with $\gamma = 0.99$, $Q_0 = 15.0$, $\epsilon_{\text{start}} = 1.0$, $\epsilon_{\text{end}} = 0.05$, and $5{,}000$ episodes per seed). Full sweep logs are archived in `experiments/sweep_td_results.csv` and `experiments/sweep_td_results.json`.

**Top Sweep Configurations (Baseline, 5-Seed Mean, $\gamma = 0.99$, $Q_0 = 15.0$):**

| Rank | $\alpha$ | $\lambda_\epsilon$ | Greedy Return (Mean $\pm$ Std) | Success Rate | Mean Steps | Last-100 Train Return | Final Mean $|\delta_t|$ | Train Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Selected)** | **0.20** | **0.9985** | **15.40 $\pm$ 0.00** | **1.00** | **18.0** | **13.77** | **0.0057** | **7.149** |
| 2 | 0.50 | 0.9985 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.73 | 0.0006 | 6.092 |
| 3 | 0.10 | 0.9985 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.64 | 0.0091 | 2.995 |
| 4 | 0.20 | 0.9990 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.59 | 0.0059 | 6.859 |
| 5 | 0.10 | 0.9990 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.45 | 0.0093 | 8.758 |
| 12 (Last) | 0.10 | 0.9995 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 10.66 | 0.0387 | 7.221 |

**Selection Rationale:** All 12 configurations escaped the 2-coin `14.00` local optimum and converged to the true 3-coin global optimum (**`15.40 +/- 0.00`** in **`18.0` steps**) across all 5 seeds. We selected **`alpha = 0.20`, `epsilon_decay = 0.9985`** because it achieved the highest late-training stability (`13.77` mean return over the final 100 training episodes) while keeping residual TD error low (`0.0057`).

### 4.4 Consolidated Hyperparameter Summary

| Parameter | DP (Value Iteration) | TD (Q-Learning) | PG (Softmax REINFORCE) |
| :--- | :---: | :---: | :---: |
| Discount factor ($\gamma$) | `0.99` | `0.99` | `0.99` |
| Learning rate ($\alpha$) | N/A | `0.20` | *TBD (`@Mostafa-abozead`)* |
| Initialization | $V_0 = 0$ | Optimistic $Q_0 = 15.0$ | Zero logits $\theta_0 = 0$ |
| Exploration schedule | N/A (Model-based) | $\epsilon$: `1.0` $\to$ `0.05`, decay `0.9985`/ep | Softmax $\pi_\theta(a \mid s)$ |
| Training budget | Sweeps until $\Delta_k < 10^{-8}$ (20 on `baseline`; cap `10,000`) | `5,000` episodes / seed | *TBD (`@Mostafa-abozead`)* |
| Training seeds | Deterministic | `(42, 101, 202, 303, 404)` | `(42, 101, 202, 303, 404)` |
