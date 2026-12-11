# 06 — Tabular Q-Learning & Hyperparameter Sweep (Complete Code & RL Guide)

> **Who is this for?** Anyone — even if you have **never studied Reinforcement Learning or Temporal-Difference (TD) control before**. This guide walks through every piece of [`src/gridquest/agents/q_learning.py`](../../src/gridquest/agents/q_learning.py) and [`experiments/sweep_td.py`](../../experiments/sweep_td.py) in plain English.

---

## 1. Big Picture: How Q-Learning Learns Without a Map

Unlike Dynamic Programming (Value Iteration), which reads the exact transition table $P(s', r \mid s, a)$ from the environment, **Q-Learning** is **model-free**: the agent starts knowing nothing about walls, hazards, coins, or slip probabilities. It learns solely by interacting with `GridQuestEnv` step by step:

1. Observe current state $s_t \in \{0, \dots, 287\}$.
2. Choose an action $a_t \in \{\text{UP}, \text{RIGHT}, \text{DOWN}, \text{LEFT}\}$.
3. Receive reward $r_t$, next state $s_{t+1}$, and flags `terminated`, `truncated`.
4. Update its cheat-sheet table $Q(s_t, a_t)$ using the Bellman TD update rule.

```mermaid
flowchart LR
    State["State s_t (0..287)"] -- "select_action(greedy=False)" --> Action["Action a_t (0..3)"]
    Action -- "env.step(a_t)" --> Trans["(r_t, s_{t+1}, terminated, truncated)"]
    Trans -- "update()" --> QTable["Q-Table (288 x 4)<br/>Q(s,a) += alpha * td_error"]
    QTable -- "get_policy() / greedy=True" --> Policy["Frozen Deterministic Policy pi(a|s)"]