# Sections 3–4: Algorithms, Architecture & Experimental Setup

---

## 3. Reinforcement Learning Algorithms

All three RL agent families operate on the 6×6 `GridQuestEnv` discrete MDP with state space $|\mathcal{S}| = 288$ (36 grid cells $\times$ 8 3-bit coin masks; 216 reachable non-terminal states) and action space $|\mathcal{A}| = 4$ (`UP`, `RIGHT`, `DOWN`, `LEFT`).

### 3.1 Dynamic Programming — Value Iteration (DP)

> **Owner:** `@yomnaElmenawy` (`role:dp`) — *To be completed in DP report PR.*

<!-- Bellman optimality backup equation, convergence threshold theta, and model-based assumptions -->

---

### 3.2 Temporal-Difference Control — Tabular Q-Learning (TD)

**Algorithm Overview.** Q-Learning is a **model-free, off-policy** temporal-difference (TD) control algorithm that learns the optimal action-value function $Q^*(s, a)$ directly from environment interactions $(s_t, a_t, r_t, s_{t+1})$ without requiring access to the exact transition dynamics $P(s', r \mid s, a)$.

**Tabular Representation & Optimistic Initialization.** We maintain a dense table $Q \in \mathbb{R}^{288 \times 4}$ initialized optimistically to $Q_0(s, a) = 15.0$:

$$Q_0(s, a) = 15.0 \quad \forall s \in \mathcal{S},\; a \in \mathcal{A}.$$

Under $\gamma = 0.99$, the global optimum collects all three coins (`C2 -> C3 -> C1 -> G`, discounted return `15.40` in `18` steps), whereas skipping `C1=(0, 4)` produces a 2-coin local optimum (`14.00` in `10` steps). Optimistic initialization encourages systematic exploration of the 8-step detour to `C1` before greedy exploitation settles.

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
| Initialization | N/A | Optimistic $Q_0 = 15.0$ | Zero logits $\theta_0 = 0$ |
| Exploration schedule | N/A (Model-based) | $\epsilon$: `1.0` $\to$ `0.05`, decay `0.9985`/ep | Softmax $\pi_\theta(a \mid s)$ |
| Training budget | *TBD (`@yomnaElmenawy`)* | `5,000` episodes / seed | *TBD (`@Mostafa-abozead`)* |
| Training seeds | Deterministic | `(42, 101, 202, 303, 404)` | `(42, 101, 202, 303, 404)` |
