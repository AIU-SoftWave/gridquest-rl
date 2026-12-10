# 02 — Shared `BaseAgent` Contract & Reproducible Seeding (Zero-Prerequisites Guide)

> **Who is this for?** Anyone — even if you have **never studied Machine Learning or Software Architecture before**. After reading this guide, you will understand what an RL "agent" is, why all three of our AI algorithms share one common blueprint (`BaseAgent`), why we separate training seeds from evaluation seeds, and how every function in [`src/gridquest/agents/base.py`](../../src/gridquest/agents/base.py) works.

---

## 1. What Is an "Agent" in Reinforcement Learning?

In [Guide 01 (`01-gridworld-mdp.md`)](./01-gridworld-mdp.md), we built the **game board** (`GridQuestEnv`).
An **Agent** is the **AI player** that learns how to win that game!

In our project, we compare **three completely different AI brains**:
1. **Value Iteration (Dynamic Programming)** — reads the full probability rulebook (`get_transition_model()`) and mathematically calculates the best score from every square.
2. **Q-Learning (Temporal-Difference)** — plays thousands of games by trial and error, gradually updating a cheat sheet `Q[state, action]` of how good each button press is.
3. **Tabular Softmax REINFORCE (Policy Gradient)** — directly adjusts the probabilities of pressing each button based on whether an entire game went better or worse than expected.

Even though their *internal brains* work totally differently, from the **outside** every player does the exact same 5 things:
1. **Learn** from the game (`train`)
2. **Pick a move** given the current board (`select_action`)
3. **Show its strategy** (`get_policy`)
4. **Save its brain to disk** (`save`)
5. **Reload its brain from disk** (`load`)

---

## 2. Why Use an Abstract Base Class (`BaseAgent`)?

Think of `BaseAgent` like a **universal electrical plug standard**:
- A toaster (Value Iteration), a lamp (Q-Learning), and a laptop charger (REINFORCE) all have completely different insides, **but they all use the same 3-prong plug**.
- Because they all plug into the same wall socket (`BaseAgent`), our evaluation and robustness scripts (`#8`, `#9`) can test all three agents with **one single loop** — no messy `if agent == "q_learning": ... elif agent == "dp": ...` hacks!

In Python, inheriting from `ABC` (Abstract Base Class) and marking methods with `@abstractmethod` enforces this rule automatically:
- If you try to create `BaseAgent()` directly → Python raises a `TypeError`.
- If a teammate forgets to implement even one of the 5 required methods → Python immediately raises a `TypeError` instead of crashing halfway through a 500-episode benchmark!

---

## 3. What Is a Policy Matrix $\pi(a \mid s)$ of Shape `(288, 4)`?

A **policy** (written $\pi$, pronounced *"pie"*) is simply the agent's strategy: *"When I am in state $s$, what is the probability I press action $a$?"*

In our game, there are `288` possible encoded states and `4` possible actions (`UP`, `RIGHT`, `DOWN`, `LEFT`), so `get_policy()` always returns a `288 × 4` table of probabilities:

```text
State ID |  UP  | RIGHT | DOWN | LEFT | Row Sum
---------+------+-------+------+------+--------
State 0  | 0.00 | 1.00  | 0.00 | 0.00 |  1.00   ← Deterministic greedy agent (100% RIGHT)
State 1  | 0.05 | 0.80  | 0.10 | 0.05 |  1.00   ← Stochastic agent (REINFORCE)
```

### Why Force Even Deterministic Agents to Return a `(288, 4)` Matrix?
- A deterministic choice ("always press `RIGHT`") is just a special case of a probability distribution: `[0.0, 1.0, 0.0, 0.0]` (a **one-hot row**).
- By using one unified `(288, 4)` format for every agent, our visualizers and evaluators can plot policy arrows, measure policy randomness (entropy), and run rollouts identically for all three RL families.

To catch bugs early, `validate_policy(policy)` checks 4 mathematical rules:
1. It is a NumPy array of shape `(288, 4)`.
2. No `NaN` or `Inf` values (catches exploding math!).
3. Every probability is `>= 0.0`.
4. Every row sums to `1.0` (within `1e-6`).

---

## 4. Why Separate Training Seeds from Evaluation Seeds?

Imagine a teacher who gives students a practice exam, and then uses the **exact same questions** on the final exam. A student could memorize the answers without actually understanding the subject!

In Reinforcement Learning, randomness (random starting squares, icy floor slips, random exploration moves) is controlled by a **random seed** — a starting number that makes a computer's "random" dice rolls 100% repeatable.

In `base.py`, we lock two completely separate seed streams:
1. **Training Seeds (`TRAIN_SEEDS`):** `(42, 101, 202, 303, 404)` — 5 independent training runs per algorithm so we can report **mean ± standard deviation** instead of getting lucky on one run.
2. **Held-Out Evaluation Seeds (`make_eval_seed`):** For each of the 5 trained agents, we test its **frozen** policy on `100` fresh episodes (`5 × 100 = 500` total episodes per condition) using:

$$\text{eval\_seed}(\text{train\_seed}, \text{episode\_idx}) = 10{,}000 + \text{train\_seed} \times 100 + \text{episode\_idx}$$

### Why `make_eval_seed()` Checks Input Bounds
- Because `train_seed >= 0` and `0 <= episode_idx < 100`, every evaluation seed is guaranteed to be `>= 10_000` (so it **never** overlaps `TRAIN_SEEDS`), and `(42, 99) → 14_299` can **never** collide with `(43, 0) → 14_300`.
- And `make_rng(seed)` creates a private `np.random.Generator` object so two parts of the code never accidentally steal random numbers from each other.

---

## 5. Frozen Policies, `.npz` Checkpoints, and `ExperimentConfig`

### Frozen Policies & `.npz` Files
During our robustness benchmark (`#9`), we train each agent **only on `baseline`**, freeze its learned parameters, save them to a `.npz` file (NumPy's compressed archive format), and reload them to test on the 3 shifted worlds (`start_shift`, `slip_shift`, `reward_shift`) **without any retraining**.
- `BaseAgent._prepare_save_path(path)` is a built-in helper that verifies the filename ends in `.npz` and automatically creates missing parent folders (like `experiments/checkpoints/`) so `save()` never crashes with `FileNotFoundError`.

### `ExperimentConfig`
A `@dataclass(frozen=True)` (read-only) object that stores the shared experiment settings (`train_seeds`, `eval_episodes_per_seed`, `gamma=0.99`, the 4 `conditions`, and `output_dir`) and validates them at startup so invalid configs fail fast.

---

## 6. How to Explain This in 60 Seconds (Presentation Cheat Sheet)

> *"In Issue #2, we built the shared `BaseAgent` interface and reproducibility foundation. Even though Value Iteration, Q-Learning, and Softmax REINFORCE learn in completely different ways, they all implement the same 5 methods — `train`, `select_action`, `get_policy`, `save`, and `load` — and return a unified `(288, 4)` policy probability matrix validated by `validate_policy()`. To prevent train–test leakage and guarantee 100% reproducibility, we separate our 5 canonical `TRAIN_SEEDS` from 500 collision-free held-out evaluation seeds generated by `10_000 + train_seed * 100 + episode_idx`, and freeze our shared settings in an immutable `ExperimentConfig`."*
