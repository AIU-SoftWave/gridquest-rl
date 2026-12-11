# 05 — Value Iteration (Dynamic Programming) & Analytical Plots

> **Who is this for?** Anyone on the team, including people who have never seen Dynamic Programming. It walks through [`src/gridquest/agents/value_iteration.py`](../../src/gridquest/agents/value_iteration.py) and [`src/gridquest/viz/plots.py`](../../src/gridquest/viz/plots.py) in plain English.

---

## 1. Big Picture: What Does Value Iteration Do?

Value Iteration answers one question for every state: **"If I start here and play perfectly from now on, how much total (discounted) reward will I collect?"** That number is the **value** $V(s)$. Once every state knows its value, the best action is simply the one that leads to the best mix of immediate reward and next-state value.

Unlike Q-Learning and REINFORCE, Value Iteration **never plays an episode**. It reads the exact rules of the game from `env.get_transition_model()` and plans with them. This is why it is called *model-based* planning, and why it is our "upper bound" reference agent.

```mermaid
flowchart LR
    Env["GridQuestEnv"] -- "get_transition_model()" --> P["P[s][a] → (prob, s', r, done)"]
    P -- "repeat Bellman backup until ΔV < θ" --> V["V(s) for 288 states"]
    V -- "argmax over actions" --> Pi["one-hot policy π(a|s)"]
```

---

## 2. The Transition Model We Plan With

`P = env.get_transition_model()` is a dictionary:

```text
P[s][a] -> [(prob, next_s, reward, terminated), ...]
```

- Keys `s` are only the **216 non-terminal states** (27 walkable cells × 8 coin masks).
- `next_s` may be a goal or hazard state. Those are **not** keys in `P`: the game ends there.
- In `baseline` each list has one entry with `prob = 1.0`. In `variant_slip_shift` an action has up to 3 outcomes (0.75 intended, 0.125 for each side).

Example from the start cell `(0, 0)` with no coins (`state 0`):

```text
P[0] = {0: [(1.0,  0, -0.2, False)],   # UP    -> bumps the edge, stays
        1: [(1.0,  8, -0.2, False)],   # RIGHT -> (0, 1)
        2: [(1.0, 48, -0.2, False)],   # DOWN  -> (1, 0)
        3: [(1.0,  0, -0.2, False)]}   # LEFT  -> bumps the edge, stays
```

The state ID packs `(row, col, coin_mask)` as `((row * 6 + col) << 3) | coin_mask`. The **coin mask** is 3 bits, one per coin (C1 = bit 0, C2 = bit 1, C3 = bit 2), so it remembers *which* coins were collected, not just how many.

---

## 3. The Bellman Optimality Backup

Each sweep updates every non-terminal state with:

$$V_{k+1}(s) = \max_a \sum_{(p,\,s',\,r,\,d)} p\,\big[r + \gamma \cdot V_k(s') \cdot (1-d)\big]$$

| Piece | Meaning |
| :--- | :--- |
| $p$ | probability of that outcome (handles slip) |
| $r$ | immediate reward (step −0.2, coin +3, goal +10, hazard −10, added together) |
| $\gamma = 0.99$ | discount: reward later is worth slightly less than reward now |
| $(1-d)$ | if the move ends the episode, there is **no future value** to add |
| $\max_a$ | pick the best of the 4 actions |

In code (`_q_values`):

```python
for a, outcomes in P_s.items():
    for prob, next_s, reward, done in outcomes:
        q[a] += prob * (reward + self.gamma * V[next_s] * (1.0 - float(done)))
```

### A 3-cell walk-through

Corridor `[A] [B] [Goal]`, step −1, goal +10, $\gamma = 0.9$, start from $V = 0$:

| Sweep | V(A) | V(B) | Why |
| :---: | :---: | :---: | :--- |
| 0 | 0 | 0 | nothing known yet |
| 1 | −1 | 9 | B sees the goal next to it; A still only sees B's old value 0 |
| 2 | 7.1 | 9 | A now sees B = 9: −1 + 0.9 × 9 = 7.1 |
| 3 | 7.1 | 9 | nothing changed → **converged** |

Good news travels backwards from the goal by one cell per sweep. That is exactly what happens on the 6×6 board.

---

## 4. The Training Loop (`train`)

1. Read `P` once.
2. **Synchronous sweep:** `V_new = V.copy()`, then compute every `V_new[s]` from the **old** `V`. (Same as the table above.)
3. Record `delta = max |V_new − V|`, the **Bellman residual**, into `convergence_curve`.
4. Stop when `delta < theta` (`1e-8`) or after `max_iters` sweeps.
5. **Policy extraction:** for each state, put probability 1 on `argmax_a Q(s, a)` (lowest action index wins ties, so it is deterministic). The 72 wall/terminal rows stay uniform `0.25` so `get_policy()` passes `validate_policy`.

`seed` is accepted for the `BaseAgent` contract but unused: with an exact model, Value Iteration is fully deterministic.

Returned metrics: `train_time_sec`, `convergence_curve` (residual per sweep), `n_iterations`, `converged`.

---

## 5. Results on the Four Conditions ($\gamma = 0.99$, $\theta = 10^{-8}$)

| Condition | Sweeps | V(start) | Greedy return | Coins | Reached goal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 20 | 13.57 | 15.40 | 3 / 3 | yes |
| `variant_start_shift` | 20 | 13.57 at (0,0) | depends on start | 3 / 3 (seed 0) | yes |
| `variant_slip_shift` | 171 | 3.85 | 10.00 (one rollout) | 2 / 3 | yes |
| `variant_reward_shift` | 11 | 7.61 | 8.40 | 2 / 3 | yes |

How to read it:
- **V(start) < return in baseline** because $V$ is *discounted* ($\gamma^t$ shrinks later rewards) while the return is a plain sum.
- **Slip needs ~9× more sweeps** and has a much lower value: every move can go sideways, so the planner keeps its distance from the hazards and some coins stop being worth the risk.
- **Reward shift** (coin = +0.2) converges fastest: a coin barely pays for one extra step, so the planner only grabs coins that are on the way.
- `start_shift` uses the **same MDP** as baseline (only the start distribution changes), so its values are identical. Value Iteration already plans for every cell, which is why it is robust to start shifts.

---

## 6. The Plots (`viz/plots.py`)

All functions return `(fig, ax)`, accept an optional `ax=`, and never call `plt.show()`.

| Function | Shows | Input |
| :--- | :--- | :--- |
| `plot_value_heatmap(V, policy, coin_mask)` | $V(\text{row}, \text{col} \mid \text{mask})$ with greedy arrows; walls dark, `H`/`G` labelled, uncollected coins marked `C` | `V` shape `(288,)`, `policy` shape `(288, 4)` |
| `plot_convergence(deltas, theta)` | Bellman residual per sweep on a **log** y-axis, dashed θ line | `metrics["convergence_curve"]` |
| `plot_learning_curves(curves, smooth)` | mean line ± std band over seeds, one line per agent | `{agent: array (n_seeds, n_points)}` |
| `plot_robustness_bars(results)` | grouped bars per condition with **95% t-confidence intervals** | `{agent: {condition: per-seed values}}` |
| `mean_ci95(values)` | `(mean, half_width)` with $t_{0.975,\,n-1} \cdot s / \sqrt{n}$ | 1D values |

Design choices:
- **Heatmap colors:** if all values share a sign, a single blue ramp over the actual range (otherwise every cell looks the same, since baseline values only span 13.2–14.4). If values cross zero, a symmetric red–gray–blue scale centred on 0, so equal color strength means equal magnitude.
- **Convergence on a log scale:** the residual shrinks by about a factor γ per sweep, which shows up as a straight line.
- **Agent colors are fixed** (`value_iteration` blue, `q_learning` orange, `reinforce` aqua), so the same agent has the same color in every figure.
- **95% CI uses Student-t**, not 1.96, because we only have 5 seeds.

```python
from gridquest.agents import ValueIterationAgent
from gridquest.env import GridQuestEnv
from gridquest.viz import plot_value_heatmap, plot_convergence

agent = ValueIterationAgent()
metrics = agent.train(GridQuestEnv(), seed=42)
fig, _ = plot_value_heatmap(agent.V, agent.get_policy(), coin_mask=0)
fig.savefig("experiments/vi_heatmap_mask0.png", dpi=150, bbox_inches="tight")
fig, _ = plot_convergence(metrics["convergence_curve"], theta=agent.theta)
fig.savefig("experiments/vi_convergence.png", dpi=150, bbox_inches="tight")
```

---

## 7. Tests

`tests/test_value_iteration.py` checks the contract (metrics, a valid one-hot policy, save/load), and correctness:
- converged values satisfy the Bellman equation (residual < 1e-6) on **all four presets**;
- a hand-computed value: `(4, 5)` with all coins → `V = −0.2 + 10 = 9.8`, action DOWN;
- the baseline greedy rollout collects all 3 coins and reaches the goal;
- the residual shrinks by at most γ per sweep (the contraction property).

`tests/test_plots.py` renders every plot headlessly and checks its content (arrow count, log scale, mean line values, CI against `scipy.stats.t.interval`, fixed agent colors).

---

## 8. How to Explain This in 60 Seconds (Presentation Cheat Sheet)

1. Value Iteration is **planning, not learning from experience**: it reads the exact rules `P(s', r | s, a)`.
2. It repeats one update, "best action = reward now + γ × value of where I land", over all 216 states until nothing changes by more than 10⁻⁸.
3. Terminal moves add **no future value**, which is how the goal and hazards anchor the values.
4. Baseline converges in **20 sweeps**; slip needs **171** because uncertain moves spread value slowly.
5. The heatmap shows the values and arrows; the convergence plot shows the residual dropping on a straight line (log scale), the γ-contraction.
6. It is our reference: model-free agents (Q-Learning, REINFORCE) should approach its return without ever seeing `P`.
