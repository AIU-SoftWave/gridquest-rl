# 06 — Tabular Q-Learning & Hyperparameter Sweep (Complete Code & RL Guide)

> **Who is this for?** Anyone — even if you have **never studied Reinforcement Learning or Temporal-Difference (TD) control before**. This guide walks through every building block of [`src/gridquest/agents/q_learning.py`](../../src/gridquest/agents/q_learning.py) and [`experiments/sweep_td.py`](../../experiments/sweep_td.py) in plain English.

---

## 1. Big Picture: How Q-Learning Learns Without a Map

Unlike Dynamic Programming (Value Iteration), which reads the exact transition table $P(s', r \mid s, a)$ from the environment, **Q-Learning** is **model-free**: the agent starts knowing nothing about walls, hazards, coins, or slip probabilities. It learns solely by interacting with `GridQuestEnv` step by step:

1. Observe the current discrete state $s_t \in \{0, \dots, 287\}$.
2. Pick an action $a_t \in \{\text{UP}, \text{RIGHT}, \text{DOWN}, \text{LEFT}\}$ using an $\epsilon$-greedy policy.
3. Execute `env.step(a_t)` and observe reward $r_t$, next state $s_{t+1}$, and flags `terminated`, `truncated`.
4. Update its lookup table $Q(s_t, a_t)$ using the Bellman Temporal-Difference (TD) update rule.

```mermaid
flowchart LR
    State["State s_t (0..287)"] -- "select_action(greedy=False)" --> Action["Action a_t (0..3)"]
    Action -- "env.step(a_t)" --> Trans["(r_t, s_{t+1}, terminated, truncated)"]
    Trans -- "update()" --> QTable["Q-Table (288 x 4)<br/>Q(s,a) += alpha * td_error"]
    QTable -- "get_policy() / greedy=True" --> Policy["Frozen Deterministic Policy pi(a|s)"]
```

---

## 2. State & Action Representation & Optimistic Initialization (`q_learning.py`)

`GridQuestEnv` has `36` grid cells ($6 \times 6$) and `3` collectible coins (`C1`, `C2`, `C3`), giving $36 \times 2^3 = 288$ discrete states and `4` actions:

- `self.q_table` is a dense `float64` NumPy matrix of shape `(288, 4)`.
- **Why Optimistic Initialization (`q_init = 15.0`) Matters:** Under $\gamma = 0.99$, the global optimum collects all three coins (`C2 -> C3 -> C1 -> G`, return **`15.40`** in **`18` steps**), whereas skipping `C1=(0, 4)` yields a tempting 2-coin local optimum (`14.00` in `10` steps). Initializing `q_table` to `15.0` encourages systematic exploration of the 8-step detour to `C1` before greedy exploitation locks onto the shorter 2-coin path.
- Hyperparameters are validated in `_validate_hyperparams()` both during `__init__()` and whenever overrides are passed to `train()`.

---

## 3. The Bellman TD Update Rule (`update`)

```python
def update(
    self,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    terminated: bool,
) -> float:
    best_next = 0.0 if terminated else float(np.max(self.q_table[next_state]))
    target = reward + self.gamma * best_next
    td_error = target - float(self.q_table[state, action])
    self.q_table[state, action] += self.alpha * td_error
    return td_error
```

Why each line matters:
1. **Off-Policy Target (`np.max(self.q_table[next_state])`):** Even when the behavior policy takes random exploratory moves, the target always bootstraps from the **highest-valued** action at `next_state`.
2. **`terminated` vs. `truncated`:** When `terminated=True` (reaching the Goal or falling into a Hazard), the episode truly ended so `best_next = 0.0`. When `truncated=True` (hitting the 60-step horizon), future value still exists so bootstrapping remains active.
3. **TD Error ($\delta_t$) & Step Size ($\alpha$):** `td_error` measures the surprise between the observed target and our old estimate; `alpha` (`0.20`) controls how fast `q_table[state, action]` moves toward that target.

---

## 4. Exploration vs. Exploitation (`select_action`)

```python
def select_action(
    self,
    state: int,
    greedy: bool = True,
    rng: np.random.Generator | None = None,
) -> int:
    q = self.q_table[state]
    if greedy:
        return int(np.argmax(q))
    gen = rng if rng is not None else self._rng
    if float(gen.random()) < self.epsilon:
        return int(gen.integers(0, self.n_actions))
    max_q = float(q.max())
    candidates = np.flatnonzero(np.isclose(q, max_q))
    return int(gen.choice(candidates))
```

- **Slow Exponential $\epsilon$-Decay:** Starts at $\epsilon_0 = 1.0$ and decays after every episode via $\epsilon_{k+1} = \max(\epsilon_{\text{end}}, \epsilon_k \cdot \lambda_\epsilon)$ with $\lambda_\epsilon = 0.9985$ over `5,000` episodes down to $\epsilon_{\text{end}} = 0.05$.
- **Random Tie-Breaking During Training (`greedy=False`):** When multiple actions share `max_q` (such as all `15.0` at initialization), `gen.choice(candidates)` breaks ties uniformly instead of biasing toward action `0` (`UP`).
- **Deterministic Frozen Evaluation (`greedy=True`):** Uses `int(np.argmax(q))` to satisfy the `BaseAgent` deterministic evaluation contract.

---

## 5. Training Loop, Policy Extraction & `.npz` Checkpoints

- **`train(env, seed, **kwargs)`:** Seeds an isolated `np.random.Generator` via `make_rng(seed)`, initializes `q_table` to `q_init`, runs `n_episodes` (`5,000`) on `env`, and returns validated metrics (`train_time_sec`, `convergence_curve`, `episode_returns`, `td_errors`, `epsilons`, `episode_steps`, `success_flags`).
- **`get_policy()`:** Converts `q_table` into a validated `(288, 4)` row-stochastic one-hot matrix $\pi(a \mid s)$ for unified evaluation and plotting.
- **`save(path)` / `load(path)`:** Serializes `q_table` and all hyperparameters (including `q_init`) into a `.npz` archive and restores them with bit-for-bit greedy action parity.

---

## 6. Baseline-Only Hyperparameter Sweep (`experiments/sweep_td.py`)

To prevent data leakage from the three robustness shift variants (`variant_start_shift`, `variant_slip_shift`, `variant_reward_shift`), `sweep_td.py` tunes exclusively on `ENV_PRESETS["baseline"]` across the 5 canonical seeds `TRAIN_SEEDS = (42, 101, 202, 303, 404)`:

- **Grid Searched:** $\alpha \in \{0.10, 0.20, 0.30, 0.50\} \times \lambda_\epsilon \in \{0.9985, 0.9990, 0.9995\}$ (`12` configurations $\times$ `5` seeds, `5,000` episodes each, $\gamma = 0.99$, $Q_0 = 15.0$).
- **Held-Out Evaluation:** After each training run, greedy performance is averaged over `10` episodes seeded via `make_eval_seed(train_seed, ep_idx)`.
- **Artifacts Saved:** `experiments/sweep_td_results.csv` and `experiments/sweep_td_results.json`.

| Rank | $\alpha$ | $\lambda_\epsilon$ | Greedy Return (Mean $\pm$ Std) | Success Rate | Mean Steps | Last-100 Train Return | Final Mean $|\delta_t|$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Selected)** | **0.20** | **0.9985** | **15.40 $\pm$ 0.00** | **1.00** | **18.0** | **13.77** | **0.0057** |
| 2 | 0.50 | 0.9985 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.73 | 0.0006 |
| 3 | 0.10 | 0.9985 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.64 | 0.0091 |
| 4 | 0.20 | 0.9990 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.59 | 0.0059 |
| 5 | 0.10 | 0.9990 | 15.40 $\pm$ 0.00 | 1.00 | 18.0 | 13.45 | 0.0093 |

**Why `alpha = 0.20, epsilon_decay = 0.9985` won:** Every tested configuration escaped the 2-coin `14.00` local optimum and converged to the true 3-coin global optimum (**`15.40 +/- 0.00`** in **`18.0` steps**) across all 5 seeds; `alpha = 0.20, epsilon_decay = 0.9985` achieved the highest late-training stability (`13.77` mean return over the final 100 episodes).
