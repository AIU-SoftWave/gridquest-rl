# GridQuest-RL: Comparative Evaluation and Zero-Retraining Robustness of Value Iteration, Q-Learning, and Softmax REINFORCE

**Course:** AIE322 — Reinforcement Learning  
**University:** Alamein International University (AIU)  
**Team:** `@AbooSalh`, `@yomnaElmenawy`, `@Abdullrahmanalkady-cmd`, `@Mostafa-abozead`, `@Omaral-Mukhtar`  
**Date:** 15 Dec 2026  
**Repository:** [AIU-SoftWave/gridquest-rl](https://github.com/AIU-SoftWave/gridquest-rl)

---

## Abstract

We compare exact Dynamic Programming (Value Iteration), off-policy Temporal-Difference control (Tabular Q-Learning), and on-policy Policy Gradient (Tabular Softmax REINFORCE with Baseline) on GridQuest-RL, a 6×6 treasure-hunt gridworld (`216` active non-terminal states, $\gamma = 0.99$, `6,000` frozen-policy evaluation episodes across `5` seeds). On the deterministic baseline, Value Iteration (`0.018 s`) and optimistically initialized Q-Learning (`3.253 s`) both achieve the exact 18-step three-coin optimum (`15.40 ± 0.00` mean ± 95% Student-$t$ CI), whereas Softmax REINFORCE (`10.446 s`) achieves `100.0%` goal completion via shorter two-coin local optima (`13.44 ± 0.75` mean ± 95% CI). Under single-factor held-out shifts with frozen policies, rankings flip across every variant: Value Iteration retains `100.0%` success on unseen start states (`15.58 ± 0.01`) while model-free learners collapse (`21.2%–35.0%`), whereas REINFORCE ranks first under 25% action slip (`2.49 ± 1.82`, `54.2%` success) and reduced coin rewards (`7.84 ± 0.75`) due to shorter path exposure.

---

## 1. Project Objective and Game Description

### 1.1 Research Objective

Reinforcement learning (RL) offers three complementary routes to a policy. Model-based dynamic programming (DP) plans directly with an explicit transition model; temporal-difference (TD) control learns action values from sampled experience; and policy-gradient (PG) methods optimize a parameterized policy directly. Comparing these families is difficult in high-dimensional or pixel-based domains, where differences in representation, tuning budget, and environment stochasticity can dominate the algorithmic comparison. GridQuest-RL removes those confounds. It is a compact, fully specified episodic MDP for which the exact transition model and the optimal value function are known, so DP can supply a ground-truth reference while TD and PG operate on exactly the same state space, action set, reward function, and evaluation protocol.

The project addresses three questions. First, under a common tabular representation and a fixed model-free training budget, how closely do TD and PG policies approach the exact DP optimum? Second, after training on the deterministic baseline, how much do the frozen policies degrade when a single factor of the environment changes: the initial-state distribution, the transition dynamics, or the coin reward? Third, what trade-offs in convergence, stability, sample efficiency, and robustness emerge between the three families? The robustness protocol is deliberately zero-retraining: no policy is fine-tuned, re-planned, or re-tuned on any shift condition.

### 1.2 Game Description

GridQuest-RL is a 6×6 treasure-hunt gridworld. The agent starts at $S=(0,0)$ in the top-left corner and must reach $G=(5,5)$ in the bottom-right corner. The board contains five impassable walls, three terminal hazard pits ($H_1$–$H_3$), and three one-time collectible coins ($C_1$–$C_3$). At each step the agent observes its current cell and the set of remaining coins and chooses one of four moves: `UP`, `RIGHT`, `DOWN`, or `LEFT`. A move into a wall or off the board leaves the agent in place and still incurs the step cost. Entering a coin cell for the first time collects it; re-entering the cell has no additional effect. Entering the goal ends the episode successfully, while entering a hazard ends it in failure. Every step costs $-0.2$, a first coin pays $+3.0$, the goal pays $+10.0$, and a hazard costs $-10.0$; these event rewards are additive with the step cost. An episode that neither reaches the goal nor hits a hazard within `max_steps = 60` is truncated without success.

Figure 1 shows the baseline map, and Table 1 inventories the tile types and their roles.

![](figures/fig1_gridworld_map.png)

**Figure 1:** The 6×6 baseline board places start $S=(0,0)$ opposite goal $G=(5,5)$ with three coins $C_1$–$C_3$ and three terminal hazards $H_1$–$H_3$ guarding the bottleneck.

**Table 1:** All 27 walkable cells and 9 obstacle/terminal tiles use zero-based `(row, col)` coordinates from `(0, 0)` at top-left. Source: `src/gridquest/env/gridworld.py`.

| Tile type | Symbol | Coordinates `(row, col)` | Count | Role in the MDP |
| :--- | :---: | :--- | :---: | :--- |
| Baseline start | `S` | `(0, 0)` | 1 | Fixed initial cell in `baseline`, `variant_slip_shift`, and `variant_reward_shift`; sampled uniformly from the 27 valid cells in `variant_start_shift`. |
| Solid walls | `#` | `(0, 3)`, `(1, 1)`, `(2, 4)`, `(4, 0)`, `(4, 2)` | 5 | Impassable; a collision leaves the agent in place and still incurs the step penalty. |
| Hazard pits | `H1`–`H3` | `H1=(2, 2)`, `H2=(3, 4)`, `H3=(5, 4)` | 3 | Terminal failure: `hazard_penalty = -10.0`, `terminated = True`, `success = False`. |
| Collectible coins | `C1`–`C3` | `C1=(0, 4)` (bit 0), `C2=(2, 1)` (bit 1), `C3=(4, 3)` (bit 2) | 3 | One-time bonus: `coin_reward = +3.0` in baseline, `+0.2` in `variant_reward_shift`; sets the corresponding coin-mask bit. |
| Goal exit | `G` | `(5, 5)` | 1 | Terminal success: `goal_reward = +10.0`, `terminated = True`, `success = True`. |
| Walkable floor | `.` | Remaining 23 cells | 23 | Free movement cells. |

### 1.3 Design Rationale

The 6×6 size is intentional. It yields 27 non-terminal walkable cells and eight coin-history masks, i.e. 216 active non-terminal states, which is small enough for exact tabular DP and for tabular TD and PG without function approximation, yet large enough to require nontrivial credit assignment. The goal is ten Manhattan steps from the start, while the three coins create optional detours; the hazards flank the natural-route bottleneck at `(4, 4)`, so that risk cannot be ignored. The three-bit coin mask is not cosmetic: without it, the reward available on a coin cell would depend on visit history, violating the Markov property. With the mask, each state is a complete sufficient statistic for future rewards and transitions.

The benchmark also isolates the robustness question. Each of the three held-out variants changes exactly one factor: `variant_start_shift` samples the initial cell uniformly from the 27 valid cells; `variant_slip_shift` introduces a 25% probability of a perpendicular action slip; and `variant_reward_shift` reduces the coin reward from $+3.0$ to $+0.2$. Because the baseline is deterministic and the training and evaluation seeds are separated, any degradation on a variant can be attributed to the frozen policy's response to that single shift rather than to retraining or simulator drift.

---

## 2. Markov Decision Process Formulation

GridQuest-RL is a finite, discrete-time, episodic MDP

$$
\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma, T_{\max}),
$$

where $T_{\max}=60$ and the discount factor is fixed at $\gamma=0.99$ for all three agents. The environment itself is undiscounted and supplies only rewards, transitions, and termination flags; $\gamma$ enters the learning objective in Sections 3–6.

### 2.1 State Space

A state must record both the agent's cell and which coins have already been collected. Let $C=\{(r,c)\mid 0\le r,c<6\}$ be the 36 cells, $W$ the five wall cells, $H$ the three hazard cells, and $M=\{0,\ldots,7\}$ the set of 3-bit coin masks. Bit 0 of $m$ corresponds to $C_1=(0,4)$, bit 1 to $C_2=(2,1)$, and bit 2 to $C_3=(4,3)$. A state is $s=(r,c,m)$, encoded as

$$
\texttt{state\_id} = ((r\cdot 6+c)\ll 3)\mid m \in \{0,\ldots,287\}.
$$

The full encoded set is $\mathcal{S}_{\text{enc}}=C\times M$, with 288 indices. The agent acts only on

$$
\mathcal{S}_{\text{active}} = \bigl(C\setminus(W\cup H\cup\{G\})\bigr)\times M,
$$

which contains $27\times 8=216$ active non-terminal states. The four terminal cells $(H\cup\{G\})$ contribute $4\times 8=32$ terminal successor indices, and the five walls contribute $5\times 8=40$ unreachable indices; together these account for all 288 encoded states. Terminal states end the episode immediately and have value zero; they appear only as successors and are never acted upon.

The coin mask restores the Markov property. With only $(r,c)$, the reward available on a coin cell would depend on whether the coin had been collected earlier; with $m$, the current state contains all information needed to predict future rewards and transitions.

### 2.2 Action Space

The action set contains four deterministic directional intents, indexed clockwise:

$$
\mathcal{A} = \{0:\text{UP }(-1,0),\;1:\text{RIGHT }(0,+1),\;2:\text{DOWN }(+1,0),\;3:\text{LEFT }(0,-1)\}.
$$

The clockwise indexing makes perpendicular slips modular: $(a-1)\bmod 4$ is a left turn and $(a+1)\bmod 4$ is a right turn.

### 2.3 Transition Dynamics

For a non-terminal state $s=(r,c,m)$ and an executed action $a_{\text{exec}}$, the deterministic move $f(s,a_{\text{exec}})=(s',\rho)$ is defined as follows. First, compute the candidate $(r',c')=(r+\Delta r,c+\Delta c)$. If the candidate is out of bounds or in $W$, set $(r',c')\leftarrow(r,c)$. Second, initialize the mask $m'\leftarrow m$ and the immediate reward $\rho\leftarrow r_{\text{step}}$; if $(r',c')$ is a coin cell whose bit in $m$ is zero, set that bit in $m'$ and add $r_{\text{coin}}$. Third, if $(r',c')=G$, add $r_{\text{goal}}$ and mark termination; if $(r',c')\in H$, add $r_{\text{hazard}}$ and mark termination. Finally, return $s'=(r',c',m')$ and the accumulated reward $\rho$.

The intended action is executed with probability $1-p_{\text{slip}}$; the two perpendicular actions are executed with probability $p_{\text{slip}}/2$ each:

$$
w(a_{\text{exec}}\mid a) =
\begin{cases}
1-p_{\text{slip}}, & a_{\text{exec}}=a,\\
p_{\text{slip}}/2, & a_{\text{exec}}=(a-1)\bmod 4,\\
p_{\text{slip}}/2, & a_{\text{exec}}=(a+1)\bmod 4.
\end{cases}
$$

The transition distribution is

$$
P(s',\rho\mid s,a) = \sum_{a_{\text{exec}}\in\mathcal{A}} w(a_{\text{exec}}\mid a)\,\mathbf{1}\bigl[f(s,a_{\text{exec}})=(s',\rho)\bigr].
$$

In the deterministic `baseline`, $p_{\text{slip}}=0$, so each action has one outcome. In `variant_slip_shift`, $p_{\text{slip}}=0.25$, so the intended action has probability 0.75 and each perpendicular action 0.125. If distinct slip branches produce the same $(s',\rho)$—for example, two wall bounces in a corner—`get_transition_model()` merges them by summing their probabilities, so $\sum_{s',\rho}P(s',\rho\mid s,a)=1$ exactly. The model contains all 216 active states and four actions; `step()` and `get_transition_model()` both delegate to the same deterministic helper `_resolve_deterministic_move()`, guaranteeing zero simulator–model drift.

Figure 2 shows the local transition structure around the coin $C_3$, the bottleneck `(4, 4)`, and the goal.

![](figures/fig2_state_transition.png)

**Figure 2:** Under `variant_slip_shift`, traversing bottleneck `(4,4)` toward `G=(5,5)` exposes every horizontal move to a 25% perpendicular slip into hazards $H_2$ or $H_3$. Solid arrows denote intended transitions ($p=1.0$ baseline, $0.75$ slip); dashed arrows denote perpendicular slips ($p=0.125$ each, reward $-10.2$).

### 2.4 Reward Function

The reward is additive and deterministic conditional on the transition:

$$
R(s,a,s') = r_{\text{step}} +
\mathbf{1}[(r',c')\in C_{\text{coins}}]\,\mathbf{1}[m_i=0]\,r_{\text{coin}} +
\mathbf{1}[(r',c')=G]\,r_{\text{goal}} +
\mathbf{1}[(r',c')\in H]\,r_{\text{hazard}}.
$$

Here $C_{\text{coins}}$ is the set of coin cells and $m_i$ is the bit of the previous mask $m$ associated with the coin at $(r',c')$. In the baseline, $r_{\text{step}}=-0.2$, $r_{\text{coin}}=+3.0$, $r_{\text{goal}}=+10.0$, and $r_{\text{hazard}}=-10.0$. The first-pickup indicator is one only when the entered cell is a coin cell and its bit in $m$ is zero; revisiting an already collected coin yields only $r_{\text{step}}$. The same additive convention is used for terminal events: entering the goal yields $r_{\text{step}}+r_{\text{goal}}=+9.8$, and entering a hazard yields $r_{\text{step}}+r_{\text{hazard}}=-10.2$. Table 2 summarizes the schedule.

**Table 2:** Additive event rewards ensure revisiting collected coins pays only `step_penalty` while entering `G` or `H_i` terminates immediately. Source: `src/gridquest/env/gridworld.py`.

| Transition event | Additive formula | Baseline (`coin_reward = 3.0`) | `variant_reward_shift` (`coin_reward = 0.2`) |
| :--- | :--- | :---: | :---: |
| Regular floor, wall bump, or revisited coin | `step_penalty` | $-0.2$ | $-0.2$ |
| First pickup of coin $C_i$ | `step_penalty + coin_reward` | $+2.8$ | $0.0$ |
| Entering goal $G$ | `step_penalty + goal_reward` | $+9.8$ | $+9.8$ |
| Entering hazard $H_i$ | `step_penalty + hazard_penalty` | $-10.2$ | $-10.2$ |

The per-step penalty makes time costly and rules out infinite wandering, while the terminal rewards make success and failure dominant; the one-time coin bonus creates optional detours that test long-horizon credit assignment.

### 2.5 Termination, Truncation, and Return

An episode terminates when the agent enters $G$ or any hazard:

$$
T(s') = \mathbf{1}\bigl[(r',c')\in H\cup\{G\}\bigr].
$$

If the episode has not terminated after a step, it is truncated when the step count reaches $T_{\max}=60$:

$$
\text{truncated}_t = \bigl(1-T(s_t)\bigr)\,\mathbf{1}[t\ge 60].
$$

The distinction matters for learning: a terminal transition has no future value, whereas a truncated episode is cut off by the time limit and still has a bootstrap target. Section 3.2 uses this convention in the TD update.

The learning objective is the expected discounted return

$$
G_t = \sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1}, \qquad \gamma=0.99,
$$

while evaluation reports the undiscounted episode return $R_{\text{total}}=\sum_{t=0}^{T-1}r_{t+1}$ for interpretability. In the baseline the start state is $s_0=(0,0,\text{mask }000)$; in `variant_start_shift` the initial cell is drawn uniformly from the 27 valid cells and the initial mask is always zero.

### 2.6 Assumptions

- **Full observability.** The agent observes the exact encoded state $(r,c,m)$ at every step; there is no partial observability or sensor noise.
- **Finite episodic horizon.** Every episode ends by termination or truncation in at most $T_{\max}=60$ steps.
- **Stationarity within each condition.** Transition probabilities and rewards remain fixed throughout training on `baseline` and throughout evaluation on each held-out variant.
- **Frozen-policy transfer.** Policies trained on `baseline` are frozen before evaluation on the three shift variants; no online adaptation, fine-tuning, or re-planning is permitted.
- **Zero simulator–model drift.** Both `step()` and `get_transition_model()` derive from the single helper `_resolve_deterministic_move()`, so the model-free agents and the DP agent face the same MDP.
- **Initial coin state.** Every `reset()` initializes `coin_mask = 0`; if `variant_start_shift` spawns on a coin cell, that coin is not collected at reset and can only be acquired through a subsequent `step()` transition.
- **Single source of stochasticity.** The baseline is deterministic; the only source of transition stochasticity is the slip model of `variant_slip_shift`.

### 2.7 Optimal Baseline Reference

Under the deterministic baseline with $\gamma=0.99$, the optimal policy collects all three coins and reaches the goal in the minimum possible 18 steps:

```text
(0,0) ->D (1,0) ->D (2,0) ->R (2,1)[C2] ->D (3,1) ->R (3,2) ->R (3,3) ->D (4,3)[C3]
      ->U (3,3) ->U (2,3) ->U (1,3) ->R (1,4) ->U (0,4)[C1] ->R (0,5) ->D (1,5)
      ->D (2,5) ->D (3,5) ->D (4,5) ->D (5,5)[G]
```

This path has length $L=18$, undiscounted return

$$
R_{\text{total}} = 10.0 + 3(3.0) - 0.2(18) = 15.40,
$$

and exact optimal discounted value $V^*_{0.99}(s_0)=13.570462$. The competing 10-step route through $C_2$ and $C_3$ (without $C_1$) yields $R_{\text{total}}=14.00$ and discounted return $G_0=12.987554$, so the extra eight-step detour to $C_1$ is worthwhile at $\gamma=0.99$: it costs $8\times 0.2=1.6$ in step penalties and adds $3.0$, for a net gain of $1.4$. At $\gamma=0.95$ the discounting reverses this comparison and the 10-step two-coin route is optimal, with $V^*_{0.95}(s_0)=9.610218$; this is why the project fixes $\gamma=0.99$ throughout. These values are the ground-truth benchmark for the DP, TD, and PG experiments in Sections 3–6.

### 2.8 Environment Reset and Step Logic

The environment follows the standard reset/step interface. `RESET` initializes the start cell, sets the coin mask to zero, and clears the step counter; `STEP` applies the slip model, resolves the deterministic move, increments the step counter, and sets the truncation flag. The pseudocode below mirrors `src/gridquest/env/gridworld.py`; `INFO` contains the row, column, coin mask, step count, success, hit-hazard, and collected-coin fields.

```text
FUNCTION RESET(config, seed):
    IF seed IS NOT NULL:
        rng <- DefaultRNG(seed)
    IF config.start_mode == "fixed":
        (row, col) <- (0, 0)
    ELSE:
        (row, col) <- UniformChoice(rng, VALID_START_CELLS)
    coin_mask <- 0
    steps <- 0
    done <- False
    RETURN (ENCODE_STATE(row, col, coin_mask), INFO)

FUNCTION RESOLVE_DETERMINISTIC_MOVE(row, col, coin_mask, exec_action, config):
    (dr, dc) <- ACTION_DELTAS[exec_action]
    (nr, nc) <- (row + dr, col + dc)
    IF (nr, nc) IS OUT OF BOUNDS OR (nr, nc) IN WALLS:
        (nr, nc) <- (row, col)
    reward <- config.step_penalty
    new_mask <- coin_mask
    collected_coin <- False
    IF (nr, nc) IN COINS:
        bit <- COINS[(nr, nc)]
        IF (new_mask & (1 << bit)) == 0:
            new_mask <- new_mask | (1 << bit)
            reward <- reward + config.coin_reward
            collected_coin <- True
    terminated <- False; success <- False; hit_hazard <- False
    IF (nr, nc) == GOAL_CELL:
        reward <- reward + config.goal_reward
        terminated <- True; success <- True
    ELSE IF (nr, nc) IN HAZARDS:
        reward <- reward + config.hazard_penalty
        terminated <- True; hit_hazard <- True
    RETURN (ENCODE_STATE(nr, nc, new_mask), reward, terminated,
            success, hit_hazard, collected_coin)

FUNCTION STEP(action):
    IF state IS NULL OR done:
        RAISE RuntimeError
    IF action NOT IN {0, 1, 2, 3}:
        RAISE ValueError
    (row, col, coin_mask) <- DECODE_STATE(state)
    IF config.slip_prob <= 0:
        exec_action <- action
    ELSE:
        u <- Uniform(rng, 0, 1)
        IF u < 1 - config.slip_prob:
            exec_action <- action
        ELSE IF u < 1 - config.slip_prob / 2:
            exec_action <- (action - 1) mod 4
        ELSE:
            exec_action <- (action + 1) mod 4
    (next_state, reward, terminated,
     success, hit_hazard, collected_coin) <-
        RESOLVE_DETERMINISTIC_MOVE(
            row, col, coin_mask, exec_action, config)
    steps <- steps + 1
    truncated <- (NOT terminated) AND (steps >= config.max_steps)
    done <- terminated OR truncated
    state <- next_state
    RETURN (next_state, reward, terminated, truncated, INFO)
```

Because both `step()` and `get_transition_model()` call `RESOLVE_DETERMINISTIC_MOVE`, the simulator and the DP model are identical by construction. This is the property that makes the DP-versus-model-free comparison in Sections 3–6 meaningful.

---

## 3. Reinforcement Learning Algorithms

All three RL agent families operate on the 6×6 `GridQuestEnv` discrete MDP with state space $|\mathcal{S}| = 288$ (36 grid cells $\times$ 8 3-bit coin masks; 216 reachable non-terminal states) and action space $|\mathcal{A}| = 4$ (`UP`, `RIGHT`, `DOWN`, `LEFT`).

### 3.1 Dynamic Programming — Value Iteration (DP)

**Algorithm Overview.** Value Iteration is a **model-based** dynamic programming method. Unlike the TD and PG agents, it never interacts with the environment through episodes: it plans directly with the exact transition dynamics $P(s', r \mid s, a)$ and computes the optimal state-value function $V^*(s)$ for every state at once. Because it has full knowledge of the MDP, it serves as the **optimal reference (upper bound)** against which the model-free agents are compared.

**Model-Based Assumption.** The agent reads the complete model from `env.get_transition_model()`, a mapping

$$
P[s][a] = \big[(p_i,\; s'_i,\; r_i,\; d_i)\big]_i,
$$

where each tuple gives the probability $p_i$ of landing in $s'_i$ with reward $r_i$ and termination flag $d_i \in \{0, 1\}$. The mapping is defined only over the 216 reachable non-terminal states. Goal and hazard states appear only as successors, and wall cells never appear at all. Their values are fixed at $V(s) = 0$. In the deterministic `baseline` preset every action has a single outcome with $p = 1$. Under `variant_slip_shift`, an action has up to three outcomes (intended direction with $0.75$, each perpendicular direction with $0.125$).

**Bellman Optimality Backup.** Starting from $V_0(s) = 0$, each sweep $k$ applies the Bellman optimality operator to every non-terminal state:

$$
V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{i} p_i \Big[ r_i + \gamma \,(1 - d_i)\, V_k(s'_i) \Big].
$$

The $(1 - d_i)$ factor removes the bootstrap term on true termination (goal or hazard), matching the terminal handling of the TD update in Section 3.2. Updates are **synchronous**: all states in sweep $k+1$ read the frozen copy $V_k$, so the result does not depend on state ordering.

**Convergence Criterion.** After each sweep we record the Bellman residual (sup-norm change)

$$
\Delta_k = \max_{s \in \mathcal{S}} \big| V_{k+1}(s) - V_k(s) \big|,
$$

and stop once $\Delta_k < \theta$ with $\theta = 10^{-8}$, or after a safety cap of $10{,}000$ sweeps (reported as `converged = False`). For $\gamma < 1$ the Bellman optimality operator is a $\gamma$-contraction in the sup-norm, so $V_k \to V^*$ geometrically from any initialization. The sequence $(\Delta_k)$ is returned as the `convergence_curve` metric and plotted on a log scale.

**Policy Extraction.** From the converged values we compute the action values and a deterministic greedy policy:

$$
Q(s, a) = \sum_{i} p_i \Big[ r_i + \gamma \,(1 - d_i)\, V(s'_i) \Big], \qquad \pi(a \mid s) = \mathbf{1}\Big[a = \arg\max_{a'} Q(s, a')\Big].
$$

Ties are broken deterministically toward the lowest action index (`np.argmax`). Non-terminal rows of the `(288, 4)` policy are one-hot. Terminal and wall rows, which are never acted in, are kept uniform ($0.25$ each) so that every row satisfies the row-stochastic `get_policy()` contract. Because planning involves no sampling, the `seed` argument to `train()` has no effect and all training seeds yield bit-identical $V$ and $\pi$.

**Verification Against the Analytical Optimum.** On `baseline` with $\gamma = 0.99$, Value Iteration reaches $\Delta_k = 0$ after **20 sweeps** (about $0.02\text{ s}$). It recovers $V^*(s_0) = 13.570462$ at the start state $s_0 = (0, 0, \text{coin\_mask}=0)$, matching the hand-derived optimum in Section 2.7 (and `docs/mdp_specification.md` §5.2). The greedy rollout follows the 18-step route `C2 → C3 → C1 → G`, collecting all three coins for an undiscounted return of $15.40$. As a cross-check, rerunning at $\gamma = 0.95$ reproduces $V^*_{0.95}(s_0) = 9.610218$ (10-step, two-coin route), confirming that the choice of $\gamma$ changes the optimal policy itself. Both values are enforced in `tests/test_value_iteration.py`.

---

### 3.2 Temporal-Difference Control — Tabular Q-Learning (TD)

**Algorithm Overview.** Q-Learning is a **model-free, off-policy** temporal-difference (TD) control algorithm that learns the optimal action-value function $Q^*(s, a)$ directly from environment interactions $(s_t, a_t, r_{t+1}, s_{t+1})$ without requiring access to the exact transition dynamics $P(s', r \mid s, a)$.

**Tabular Representation & Optimistic Initialization.** We maintain a dense table $Q \in \mathbb{R}^{288 \times 4}$ initialized optimistically to $Q_0(s, a) = 15.0$:

$$
Q_0(s, a) = 15.0 \quad \forall s \in \mathcal{S},\; a \in \mathcal{A}.
$$

Under $\gamma = 0.99$, the global optimum collects all three coins (`C2 -> C3 -> C1 -> G`, undiscounted return `15.40` in `18` steps, $V^*(s_0) = 13.570462$), whereas skipping `C1=(0, 4)` produces a 2-coin local optimum (undiscounted return `14.00` in `10` steps, discounted value $12.987554$). Optimistic initialization encourages systematic exploration of the 8-step detour to `C1` before greedy exploitation settles.

**TD Update Rule.** After executing action $a_t$ in state $s_t$, observing reward $r_{t+1}$ and next state $s_{t+1}$ (with terminal indicator $\mathbf{1}_{\text{term}}$), the TD target $y_t$, TD error $\delta_t$, and table update are:

$$
y_t = r_{t+1} + \gamma (1 - \mathbf{1}_{\text{term}}) \max_{a' \in \mathcal{A}} Q(s_{t+1}, a')
$$

$$
\delta_t = y_t - Q(s_t, a_t)
$$

$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \, \delta_t
$$

Note that bootstrapping is zeroed out strictly on true environment termination (`terminated=True`, i.e., reaching the goal or hitting a hazard), while horizon truncation (`truncated=True` at `max_steps = 60`) preserves the bootstrap term.

**Exploration Strategy ($\epsilon$-Greedy with Exponential Decay).** During training, the behavior policy selects a uniformly random action with probability $\epsilon_k$ and a uniformly tie-broken greedy action from $\arg\max_a Q(s_t, a)$ with probability $1 - \epsilon_k$. After each episode $k$, $\epsilon_k$ decays exponentially toward a floor $\epsilon_{\text{end}}$:

$$
\epsilon_{k+1} = \max\left(\epsilon_{\text{end}},\; \epsilon_k \cdot \lambda_\epsilon\right), \quad \epsilon_0 = 1.0.
$$

**Frozen Evaluation Policy.** Once training completes, exploration is disabled ($\epsilon = 0$) and the frozen deterministic policy $\pi(a \mid s) \in \{0, 1\}^{288 \times 4}$ assigns probability $1.0$ to $\arg\max_a Q(s, a)$ (deterministic tie-break) for every state $s \in \mathcal{S}$ and $0.0$ to all other actions.

---

### 3.3 Policy Gradient — Tabular Softmax REINFORCE with Baseline (PG)

**Algorithm Overview.** REINFORCE (Williams, 1992) is a **model-free, on-policy** Monte Carlo policy-gradient method. Instead of learning values and acting greedily on them, it directly parameterizes a stochastic policy $\pi_\theta(a \mid s)$ and adjusts $\theta$ by gradient ascent on the expected discounted return $J(\theta) = \mathbb{E}_{\pi_\theta}[G_0]$. Like Q-Learning, it never reads $P(s', r \mid s, a)$; unlike Q-Learning, it waits until an episode ends and learns from complete sampled returns rather than one-step bootstrapped targets.

**Tabular Softmax Policy.** We keep one logit per state–action pair, $\theta \in \mathbb{R}^{288 \times 4}$, initialized to $\theta_0 = \mathbf{0}$ (so the initial policy is uniform, $\pi_{\theta_0}(a \mid s) = 0.25$):

$$
\pi_\theta(a \mid s) = \frac{\exp(\theta_{s,a})}{\sum_{b \in \mathcal{A}} \exp(\theta_{s,b})}.
$$

For this parameterization the score function has the closed form $\nabla_{\theta_{s,\cdot}} \log \pi_\theta(a \mid s) = \mathbf{e}_{a} - \pi_\theta(\cdot \mid s)$, where $\mathbf{e}_a$ is the one-hot vector of action $a$; logits of all other states are unaffected.

**Monte Carlo Return.** Each training episode $s_0, a_0, r_1, \dots, s_{T-1}, a_{T-1}, r_T$ is sampled with $a_t \sim \pi_\theta(\cdot \mid s_t)$. Returns are computed backwards from the episode end, using the same convention as Section 2:

$$
G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k+1}, \qquad \gamma = 0.99.
$$

**State-Value Baseline (Variance Reduction).** A tabular baseline $b \in \mathbb{R}^{288}$, initialized to zero, estimates $V^{\pi}(s)$. Timesteps are processed in chronological order; for each $t$ the advantage uses the baseline value *before* its update, and the baseline is then moved toward the observed return:

$$
A_t = G_t - b(s_t), \qquad b(s_t) \leftarrow b(s_t) + \alpha_b \big(G_t - b(s_t)\big).
$$

Subtracting $b(s_t)$ leaves the gradient estimate unbiased (the baseline does not depend on $a_t$) but sharply reduces its variance.

**Policy Update with Entropy Bonus.** The episode's gradient is accumulated over all timesteps and applied once, after the episode ends:

$$
g = \sum_{t=0}^{T-1} \Big[ \gamma^t A_t \big(\mathbf{e}_{a_t} - \pi_\theta(\cdot \mid s_t)\big) + \beta_k \nabla_{\theta_{s_t,\cdot}} H\big(\pi_\theta(\cdot \mid s_t)\big) \Big], \qquad \theta \leftarrow \operatorname{clip}\big(\theta + \alpha_\theta\, g,\; -20,\; 20\big),
$$

where each bracketed term only touches the row $\theta_{s_t,\cdot}$. The $\gamma^t$ factor is the exact discounted-objective policy-gradient theorem weighting. The entropy $H(\pi) = -\sum_a \pi(a)\log\pi(a)$ has the softmax gradient $\nabla_\theta H = -\pi \odot (\log \pi + H)$; adding it discourages the policy from collapsing onto one action before good trajectories have been found. Its coefficient is annealed linearly from $\beta_0 = 0.03$ at the first episode to $\beta_{N-1} = 0.001$ at the last, so exploration is strong early and the policy can commit late. Logits are clipped to $[-20, 20]$ purely as a numerical safeguard.

**Frozen Evaluation Policy.** After training, the agent acts greedily: $a = \arg\max_a \theta_{s,a}$ (equivalently $\arg\max_a \pi_\theta(a \mid s)$, lowest index on ties). States never visited during training keep $\theta_{s,\cdot} = \mathbf{0}$, so their greedy action defaults to `UP`; this matters for the start-state robustness variant (Section 5).

**Baseline Ablation (`experiments/ablation_pg.py`).** To justify the baseline, we trained both variants on `baseline` with identical seeds, budget, and entropy schedule, changing only `use_baseline` (Table 3). Without the baseline, three of five seeds collapsed into looping policies that never reach the goal: a final-window mean of $-12.0$ is exactly $60\text{ steps} \times -0.2$ with no coin, and $-9.0$ is one coin ($+3.0$) followed by looping until the 60-step limit. Those seeds also took about 4–5× longer to train, because every episode ran to the step limit. This study measures *training* returns only (stochastic, on-policy); frozen greedy evaluation is reported in Section 5.

**Table 3:** Subtracting a learned state-value baseline $b(s)$ eliminates looping collapses across all five seeds (`13.40 ± 0.56` vs. `−0.43 ± 11.78` final-500 training return). Source: `experiments/ablation_pg/summary.json`.

| Condition | Final-500 Mean Training Return (± std across seeds) | Per-Seed Final-500 Means (`42, 101, 202, 303, 404`) | Train Time / Seed (s) |
| :--- | :---: | :---: | :---: |
| With baseline $b(s)$ | **13.40 ± 0.56** | `13.58, 12.32, 13.54, 13.99, 13.58` | `10.0–27.8` |
| Without baseline | `−0.43 ± 11.78` | `−12.00, 13.98, −9.00, 13.89, −9.00` | `9.4–47.6` |

**Converged Greedy Behaviour.** Unlike DP and TD, the frozen REINFORCE policy does **not** recover the $15.40$ three-coin optimum. A greedy rollout on `baseline` after training with the default configuration yields undiscounted returns of $13.6$, $12.4$, $13.6$, $14.0$, and $13.6$ for seeds `42`, `101`, `202`, `303`, and `404` (mean $13.44$, range $12.4$–$14.0$). Every seed reaches the goal, but all five settle on two-coin routes: four collect $C_2$ and $C_3$ (seed `303` on the shortest 10-step route, the others on 12-step routes), while seed `101` collects $C_1$ and $C_2$ and skips $C_3$. This is consistent with a known limitation of high-variance Monte Carlo policy gradients on multi-modal reward landscapes: once the annealed entropy bonus fades, the policy commits to whichever goal-reaching route dominated its sampled experience, and the eight-step $C_1$ detour is rarely sampled often enough to overtake it. These per-seed values come from one deterministic greedy rollout per trained policy; the full held-out protocol (100 episodes per seed) is reported in Section 5.

---

## 4. Software Architecture & Hyperparameter Setup

### 4.1 Unified Agent Architecture (`BaseAgent` Contract)

To guarantee fair comparison and interchangeable evaluation across DP, TD, and PG, every algorithm subclasses `BaseAgent` (`src/gridquest/agents/base.py`) and implements the unified contract summarized in Table 4.

**Table 4:** Every algorithm implements four shared `BaseAgent` methods so frozen evaluation runs identically across DP, TD, and PG. Source: `src/gridquest/agents/base.py`.

| Interface Method | Contract & Guarantees |
| :--- | :--- |
| `train(env, seed, **kwargs)` | Trains solely on the `baseline` preset using `make_rng(seed)` and returns a validated metrics dictionary containing `train_time_sec`, `convergence_curve`, and algorithm-specific diagnostics (e.g., per-episode `episode_returns`, `td_errors`, `epsilons`). |
| `select_action(state, greedy, rng)` | When `greedy=True`, deterministically selects `int(np.argmax(...))` for bit-for-bit reproducible frozen evaluation; when `greedy=False`, samples stochastically using `rng` ($\epsilon$-greedy with uniform tie-breaking for Q-Learning, $a \sim \pi_\theta(\cdot \mid s)$ for REINFORCE, $a \sim \pi(\cdot \mid s)$ for Value Iteration). |
| `get_policy()` | Returns a validated `(288, 4)` row-stochastic NumPy array representing $\pi(a \mid s)$ across all 288 states (including unreachable wall/terminal rows). |
| `save(path)` / `load(path)` | Persists and restores frozen parameters to `.npz` checkpoints with exact bit-for-bit greedy action parity. |

For **Value Iteration** (`src/gridquest/agents/value_iteration.py`), `ValueIterationAgent` is implemented in pure NumPy and plans over the exact transition model, storing the `(288,)` value table `V`, the `(288, 4)` action-value table `Q`, the one-hot policy, and $\gamma$ in `.npz` checkpoints.

For **Q-Learning** (`src/gridquest/agents/q_learning.py`), `QLearningAgent` is implemented in pure NumPy with zero external RL libraries, storing the `(288, 4)` `q_table` alongside hyperparameters (`alpha`, `gamma`, `epsilon_*`, `n_episodes`, `q_init`) in `.npz` checkpoints.

For **REINFORCE** (`src/gridquest/agents/reinforce.py`), `ReinforceAgent` is implemented in pure NumPy, storing the `(288, 4)` logit table `theta`, the `(288,)` baseline table, and the hyperparameters actually used for training (`lr_policy`, `lr_baseline`, `gamma`, `entropy_coef`, `entropy_coef_end`, `use_baseline`, `n_episodes`) in `.npz` checkpoints. Loading validates array shapes and rejects NaN or infinite values.

**Module Map.** Table 5 organizes the installable package under `src/gridquest/` and the supporting experiment scripts under `experiments/`.

**Table 5:** Package modules under `src/gridquest/` and `experiments/` cleanly separate environment dynamics, agents, evaluation, and plotting. Source: `pyproject.toml`.

| Module | Responsibility |
| :--- | :--- |
| `env/gridworld.py` | `GridQuestEnv` (`reset`, `step`, `get_transition_model`), the fixed 6×6 layout, state encoding, and the four `ENV_PRESETS` |
| `agents/base.py` | `BaseAgent` contract, `TRAIN_SEEDS`, `make_eval_seed`, `make_rng`, and policy/metrics validators |
| `agents/value_iteration.py`, `agents/q_learning.py`, `agents/reinforce.py` | The three algorithms (Sections 3.1–3.3) |
| `viz/plots.py`, `viz/renderer.py` | Value heatmaps, convergence and learning curves, confidence-interval bars, and the animated grid renderer (GIF export) |
| `eval/` | Frozen-policy held-out evaluation and robustness benchmark (Section 5) |
| `experiments/` | Reproducible studies: `sweep_td.py` (Section 4.3), `ablation_pg.py` (Section 3.3), and `analyze_failure_cases.py` (Section 5.3) |

Because every agent is driven only through the `BaseAgent` interface, the evaluation code is identical for all three methods: it loads a frozen checkpoint, calls `select_action(state, greedy=True)` on fresh environments, and never calls `train()` again.

### 4.2 Seeding & Anti-Leakage Protocol

- **Training Seeds:** All model-free agents and sweeps are trained across the 5 canonical seeds `TRAIN_SEEDS = (42, 101, 202, 303, 404)`.
- **Held-Out Evaluation Seeds:** Evaluation episodes derive non-overlapping deterministic seeds via `make_eval_seed(train_seed, episode_idx) = 10_000 + train_seed * 100 + episode_idx` (`EVAL_EPISODES_PER_SEED = 100`).
- **Strict Baseline-Only Tuning:** All hyperparameter tuning is conducted exclusively on `ENV_PRESETS["baseline"]`. The three robustness shift variants (`variant_start_shift`, `variant_slip_shift`, `variant_reward_shift`) remain strictly held-out during training and tuning.
- **Tuning-Seed Disclosure:** The Q-Learning sweep (Section 4.3) scored each configuration with 10 greedy episodes using `make_eval_seed(train_seed, 0..9)`, which overlap the first 10 of the 100 evaluation seeds used in Section 5. This does not leak information on `baseline`, because that preset has a fixed start and no slip: the seed has no effect on the episode, so every greedy rollout of a frozen policy is identical. The REINFORCE ablation (Section 3.3) used training returns only and no evaluation seeds.

### 4.3 TD (Q-Learning) Hyperparameter Sweep & Final Configuration

We performed a baseline-only grid search (`experiments/sweep_td.py`) over learning rate $\alpha \in \{0.10, 0.20, 0.30, 0.50\}$ and exponential decay factor $\lambda_\epsilon \in \{0.9985, 0.9990, 0.9995\}$ (12 configurations $\times$ 5 `TRAIN_SEEDS`, with $\gamma = 0.99$, $Q_0 = 15.0$, $\epsilon_{\text{start}} = 1.0$, $\epsilon_{\text{end}} = 0.05$, and $5{,}000$ episodes per seed), summarized in Table 6. Full sweep logs are archived in `experiments/sweep_td_results.csv` and `experiments/sweep_td_results.json`.

**Table 6:** All 12 Q-Learning sweep configurations reach the `15.40 ± 0.00` global optimum, with `alpha = 0.20, epsilon_decay = 0.9985` maximizing late-training return (`13.77`). Source: `experiments/sweep_td_results.csv`.

| Rank | $\alpha$ | $\lambda_\epsilon$ | Greedy Return (Mean $\pm$ Std) | Success Rate | Mean Steps | Last-100 Train Return | Final Mean $|\delta_t|$ | Train Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Selected)** | **0.20** | **0.9985** | **15.40 ± 0.00** | **1.00** | **18.0** | **13.77** | **0.0057** | **7.149** |
| 2 | 0.50 | 0.9985 | `15.40 ± 0.00` | `1.00` | `18.0` | `13.73` | `0.0006` | `6.092` |
| 3 | 0.10 | 0.9985 | `15.40 ± 0.00` | `1.00` | `18.0` | `13.64` | `0.0091` | `2.995` |
| 4 | 0.20 | 0.9990 | `15.40 ± 0.00` | `1.00` | `18.0` | `13.59` | `0.0059` | `6.859` |
| 5 | 0.10 | 0.9990 | `15.40 ± 0.00` | `1.00` | `18.0` | `13.45` | `0.0093` | `8.758` |
| 12 (Last) | 0.10 | 0.9995 | `15.40 ± 0.00` | `1.00` | `18.0` | `10.66` | `0.0387` | `7.221` |

**Selection Rationale:** All 12 configurations escaped the 2-coin `14.00` local optimum and converged to the true 3-coin global optimum (`15.40 ± 0.00` in `18.0` steps) across all 5 seeds. We selected **`alpha = 0.20`, `epsilon_decay = 0.9985`** because it achieved the highest late-training stability (`13.77` mean return over the final 100 training episodes) while keeping residual TD error low (`0.0057`).

### 4.4 Consolidated Hyperparameters & Method-Specific Differences

All three methods use the same game, the same reward schedule (Table 2), the same discount factor, the same five training seeds, and the same held-out evaluation protocol. They differ where the algorithms themselves require it, as Table 7 lists. Value Iteration is the only method given the transition model; it needs no exploration or episodes. Q-Learning updates after every step. REINFORCE updates once per episode and therefore needs a larger episode budget.

**Table 7:** Shared $\gamma = 0.99$ and 60-step episode cap isolate algorithmic differences in model access, updates, and exploration budgets across DP, TD, and PG. Source: `value_iteration.py`, `q_learning.py`, `reinforce.py`, `baseline_summary.csv`.

| Parameter | DP (Value Iteration) | TD (Q-Learning) | PG (Softmax REINFORCE) |
| :--- | :---: | :---: | :---: |
| Model access | Exact $P(s', r \mid s, a)$ via `get_transition_model()` | Model-free (samples only) | Model-free (samples only) |
| Update granularity | Full synchronous sweep over 216 states | Every step (one-step TD) | Once per episode (Monte Carlo) |
| Discount factor ($\gamma$) | `0.99` | `0.99` | `0.99` |
| Learning rate(s) | N/A | $\alpha = 0.20$ | $\alpha_\theta = 0.02$ (policy), $\alpha_b = 0.10$ (baseline) |
| Initialization | $V_0 = 0$ | Optimistic $Q_0 = 15.0$ | Zero logits $\theta_0 = 0$ (uniform $\pi$), $b_0 = 0$ |
| Exploration mechanism | N/A (model-based) | $\epsilon$-greedy: `1.0` → `0.05`, decay `0.9985` / episode | Stochastic softmax $\pi_\theta$ + entropy bonus $\beta$: `0.03` → `0.001` (linear) |
| Training budget | Sweeps until $\Delta_k < 10^{-8}$ (20 on `baseline`; cap `10,000`) | `5,000` episodes / seed | `10,000` episodes / seed |
| Other | Lowest-index tie-break | Uniform random tie-break during training | Logits clipped to $[-20, 20]$; online baseline update |
| Training seeds | Seed-independent (deterministic) | `(42, 101, 202, 303, 404)` | `(42, 101, 202, 303, 404)` |
| Wall-clock time (unified benchmark) | `0.018 s` (sweep ≈ `0.02–0.03 s`) | `3.25 s` / seed (sweep `3.00–8.76 s`) | `10.45 s` / seed (ablation `10.0–27.8 s`) |
| Episode limit (all methods) | `max_steps = 60` | `max_steps = 60` | `max_steps = 60` |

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

Table 8 reports held-out baseline performance across all five training seeds (`500` held-out episodes per agent, $\gamma = 0.99$), transcribed directly from `experiments/results/baseline_summary.csv`. Both across-seed variability (mean $\pm$ sample std `ddof=1` of the five per-seed means) and all-episode variability (mean $\pm$ sample std across all `500` episodes) are shown alongside wall-clock training time and method-specific training budgets.

**Table 8:** Value Iteration and Q-Learning both reach the exact `15.40` three-coin optimum across all 500 held-out baseline episodes, while REINFORCE settles on two-coin routes (`13.44 ± 0.61`). Source: `experiments/results/baseline_summary.csv`.

| Agent | Gamma | Budget | Eval Eps | Reward (Seed Mean ± Std) | Reward (All-Ep Mean ± Std) | Success Rate (Seed Mean ± Std) | Hazard Rate | Coins (Mean) | Steps (Mean) | Train Time (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dp` | 0.99 | 20 sweeps ($\theta = 10^{-8}$) | 500 | `15.40 ± 0.00` | `15.40 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `3.00` | `18.00` | `0.018 ± 0.000` |
| `td` | 0.99 | 5,000 episodes | 500 | `15.40 ± 0.00` | `15.40 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `3.00` | `18.00` | `3.253 ± 0.122` |
| `pg` | 0.99 | 10,000 episodes | 500 | `13.44 ± 0.61` | `13.44 ± 0.54` | `100.0% ± 0.0%` | `0.0%` | `2.00` | `12.80` | `10.446 ± 4.602` |

Figure 3 compares the five-seed training trajectories of the two model-free learners (`td` and `pg`) against the DP global optimum (`15.40`), Figure 4 shows Value Iteration's Bellman residual convergence on a logarithmic scale, and Figure 5 visualizes the converged $V^*(r, c, \text{mask}=0)$ value landscape and greedy policy arrows. Animated baseline replays for seed `42` (rolled out on held-out `eval_seed = 14200`) are archived as `report/figures/demo_dp_baseline.gif`, `report/figures/demo_td_baseline.gif`, and `report/figures/demo_pg_baseline.gif`.

![](figures/fig_learning_curves.png)

**Figure 3:** Q-Learning converges to the optimal return (`13.77` final-100 training mean) in half the episode budget of REINFORCE (`13.38` final-100 training mean, vs. `15.40` DP optimum).

![](figures/fig_dp_bellman_residuals.png)

**Figure 4:** Synchronous Value Iteration halves Bellman residuals geometrically and hits exact convergence ($\Delta_{20} = 0.0 < \theta = 10^{-8}$, plotted at floor $10^{-16}$) at sweep 20.

![](figures/fig_dp_value_heatmap_mask0.png)

**Figure 5:** The converged $V^*(r, c, \text{mask}=0)$ landscape guides greedy arrows from $S=(0,0)$ ($V^*(s_0) = 13.570462$) downward toward `C2=(2,1)` before sweeping `C3` and `C1`.

Four comparative findings emerge from Table 8 and Figures 3–5:

1. **Optimality and return:** Both `dp` and `td` converge to the exact 18-step, three-coin global optimum (`C2 -> C3 -> C1 -> G`, undiscounted return `15.40 ± 0.00`, discounted value $V^*_{0.99}(s_0) = 13.570462$). For `td`, optimistic initialization ($Q_0 = 15.0$) and slow $\epsilon$-decay ($\lambda_\epsilon = 0.9985$) are essential to explore past the two-coin local optimum (`14.00`). By contrast, `pg` converges to shorter two-coin local optima (`13.44 ± 0.61` seed mean, `2.00` coins, `12.80` mean steps): Monte Carlo policy-gradient updates under delayed coin-detour rewards lock onto high-probability two-coin corridors before consistently discovering the extra eight-step detour to `C1=(0,4)`.
2. **Success and safety:** On the deterministic baseline, all three families achieve `100.0% ± 0.0%` goal success and `0.0%` hazard collisions across all `500` held-out episodes.
3. **Sample efficiency and wall-clock compute:** Exploiting the exact transition table `get_transition_model()`, `dp` finishes in `20` sweeps (`0.018 ± 0.000 s`)—approximately **185× faster** than `td` (`5,000` episodes, `3.253 ± 0.122 s`) and **595× faster** than `pg` (`10,000` episodes, `10.446 ± 4.602 s`). Between the model-free learners, off-policy bootstrapping (`td`) reaches higher return in half the episode budget and **3.2× less wall-clock time** than on-policy Monte Carlo `pg`.
4. **Multi-seed stability:** Both `dp` (deterministic planning) and `td` (all five seeds converging to `15.40`) achieve `0.00` across-seed standard deviation. Meanwhile, `pg` exhibits seed-level variance of `± 0.61` (`± 0.54` across `500` episodes), reflecting convergence to distinct two-coin routes across seeds (`seed 303`: `14.00` in `10` steps; `seeds 42, 202, 404`: `13.60` in `12` steps; `seed 101`: `12.40` in `18` steps).

---

### 5.3 Bonus Robustness Under Unseen Environments

To test zero-shot transfer without retraining, fine-tuning, or re-planning, we evaluate all `15` frozen baseline checkpoints across four conditions: `baseline` plus three held-out single-factor perturbations validated programmatically by `validate_single_factor_variants()` (`experiments/results/variant_configs.json`). Table 9 confirms that every variant alters exactly one `EnvConfig` parameter relative to `baseline`.

**Table 9:** Each robustness condition perturbs exactly one `EnvConfig` parameter from `baseline` while keeping all other MDP parameters fixed. Source: `experiments/results/variant_configs.json`.

| Condition | Changed Field | Baseline Value | Variant Value | Stress-Test Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| `baseline` | *(none)* | — | — | Training & reference condition (`S=(0,0)`, deterministic, `coin_reward=3.0`) |
| `variant_start_shift` | `start_mode` | `"fixed"` | `"random_valid"` | Initial cell sampled uniformly over all 27 valid walkable cells (`coin_mask = 0`) |
| `variant_slip_shift` | `slip_prob` | `0.0` | `0.25` | 25% probability of perpendicular slip (`12.5%` left, `12.5%` right) on every step |
| `variant_reward_shift` | `coin_reward` | `3.0` | `0.2` | Coin bonus cut 15× (`+0.2`), making multi-step coin detours net negative |

Table 10 summarizes all `6,000` frozen-policy episodes (`3` agents $\times$ `5` seeds $\times$ `4` conditions $\times$ `100` episodes) from `experiments/results/robustness_summary.csv`, reporting per-seed mean $\pm$ 95% Student-$t$ confidence intervals ($df = 4$, $t_{0.975, 4} \approx 2.776$), deltas relative to `baseline` ($\Delta_v = \bar{x}_v - \bar{x}_{\text{baseline}}$), hazard rates, coins, steps, and within-condition competition ranks (`1` = best).

**Table 10:** Return rankings invert across all three held-out shifts (`6,000` frozen-policy episodes, `60/60` freeze guards passed, 95% Student-$t$ CIs over 5 seeds). Source: `experiments/results/robustness_summary.csv`.

| Condition | Agent | Mean Return ± 95% CI | $\Delta$ Return | Success Rate ± 95% CI | $\Delta$ Success (pp) | Hazard Rate | Coins | Steps | Rank (Ret / Suc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `dp` | `15.40 ± 0.00` | `+0.00` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `3.00` | `18.00` | `#1 / #1` |
| `baseline` | `td` | `15.40 ± 0.00` | `+0.00` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `3.00` | `18.00` | `#1 / #1` |
| `baseline` | `pg` | `13.44 ± 0.75` | `+0.00` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `2.00` | `12.80` | `#3 / #1` |
| `variant_start_shift` | `dp` | `15.58 ± 0.01` | `+0.18` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `3.00` | `17.10` | `#1 / #1` |
| `variant_start_shift` | `td` | `−4.83 ± 1.53` | `−20.23` | `21.2% ± 5.6%` | `−78.8` | `3.4%` | `1.04` | `48.63` | `#3 / #3` |
| `variant_start_shift` | `pg` | `−2.84 ± 4.07` | `−16.28` | `35.0% ± 16.8%` | `−65.0` | `3.8%` | `0.74` | `40.93` | `#2 / #2` |
| `variant_slip_shift` | `dp` | `0.03 ± 1.55` | `−15.37` | `35.8% ± 7.0%` | `−64.2` | `64.2%` | `2.08` | `16.84` | `#2 / #2` |
| `variant_slip_shift` | `td` | `−1.56 ± 1.81` | `−16.96` | `31.0% ± 6.4%` | `−69.0` | `60.2%` | `1.86` | `21.09` | `#3 / #3` |
| `variant_slip_shift` | `pg` | `2.49 ± 1.82` | `−10.95` | `54.2% ± 12.3%` | `−45.8` | `43.2%` | `1.70` | `18.51` | `#1 / #1` |
| `variant_reward_shift` | `dp` | `7.00 ± 0.00` | `−8.40` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `3.00` | `18.00` | `#2 / #1` |
| `variant_reward_shift` | `td` | `7.00 ± 0.00` | `−8.40` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `3.00` | `18.00` | `#2 / #1` |
| `variant_reward_shift` | `pg` | `7.84 ± 0.75` | `−5.60` | `100.0% ± 0.0%` | `+0.0` | `0.0%` | `2.00` | `12.80` | `#1 / #1` |

Figures 6–8 visualize these cross-condition shifts and their 95% confidence intervals.

![](figures/fig_robustness_return_ci.png)

**Figure 6:** Return rankings flip under every shift: `dp` leads `variant_start_shift` (`15.58`), while `pg` leads `variant_slip_shift` (`2.49`) and `variant_reward_shift` (`7.84`).

![](figures/fig_robustness_success_ci.png)

**Figure 7:** Model-free learners collapse on unseen start states (`21.2%–35.0%` vs. `100.0%` for `dp`), while `pg` preserves the highest survival under 25% slip (`54.2%`).

![](figures/fig_robustness_delta_heatmap.png)

**Figure 8:** Shift deltas relative to `baseline` show `td` suffering the steepest start-shift drop (`−20.23`, `−78.8 pp`) and `pg` incurring the smallest losses under slip and reward shifts.

#### Per-Variant Performance & Ranking Shifts

Crucially, **return rankings flipped relative to `baseline` (`dp = td > pg`) on all three shifted variants**:

- **Start-State Shift (`variant_start_shift`: `dp > pg > td`):** Value Iteration retains `100.0% ± 0.0%` success and *improves* mean return to `15.58 ± 0.01` ($\Delta = +0.18$, `17.10` mean steps) because synchronous Bellman sweeps compute optimal actions for all `216` active non-terminal states—and random valid starts lie slightly closer to coins/goal on average than `(0, 0)`. In sharp contrast, both model-free learners collapse (`td`: `−4.83 ± 1.53`, `21.2% ± 5.6%` success, $\Delta = -78.8\text{ pp}$, `48.63` mean steps; `pg`: `−2.84 ± 4.07`, `35.0% ± 16.8%` success, $\Delta = -65.0\text{ pp}$, `40.93` mean steps). Because baseline training always started at `(0, 0)`, off-trajectory `(cell, mask)` pairs remained unvisited, trapping greedy policies in wall-bump timeout loops (`td` drops from `#1` to `#3`).
- **Transition-Slip Shift (`variant_slip_shift`: `pg > dp > td`):** Introducing `slip_prob = 0.25` causes severe hazard collisions across all three algorithms (`43.2%–64.2%` hazard rate). Notably, `pg` reverses rank from `#3` on baseline to **`#1`** (`2.49 ± 1.82` return, `54.2% ± 12.3%` success, `43.2%` hazard rate), outperforming both `dp` (`0.03 ± 1.55`, `35.8% ± 7.0%` success, `64.2%` hazard) and `td` (`−1.56 ± 1.81`, `31.0% ± 6.4%` success, `60.2%` hazard). Because `pg`'s shorter two-coin trajectory (`12.8` baseline steps) exposes the agent to fewer slip opportunities near hazards `H1`–`H3` than `dp`/`td`'s longer 18-step three-coin route, its baseline suboptimality becomes a safety advantage under unmodeled transition noise.
- **Reward-Schedule Shift (`variant_reward_shift`: `pg > dp = td`):** Cutting `coin_reward` 15× from `3.0` to `0.2` preserves `100.0%` success for all agents, but `pg` again flips from `#3` to **`#1`** (`7.84 ± 0.75`, $\Delta = -5.60$) ahead of `dp` and `td` (`7.00 ± 0.00`, $\Delta = -8.40$). Frozen `dp` and `td` still execute the eight-step detour to `C1=(0,4)`—paying `−1.60` in step penalties (`8 × -0.2`) for only `+0.20` coin reward (a `−1.40` net loss relative to the `+8.40` ten-step two-coin optimum)—whereas `pg` already skipped `C1`.

#### Overall Robustness Assessment

No single family dominates every shift, revealing a clear **coverage vs. exposure trade-off**:

- **Best overall generalist (`dp`):** Value Iteration achieves the highest grand mean across all four conditions (`9.50` mean return, `83.95%` mean success vs. `5.23` / `72.30%` for `pg` and `4.00` / `63.05%` for `td`) and across the three unseen shifts alone (`7.54` mean return, `78.60%` success vs. `2.50` / `63.07%` for `pg` and `0.21` / `50.73%` for `td`), driven by complete state-space coverage on `variant_start_shift`.
- **Lowest degradation under dynamics and reward misspecification (`pg`):** Softmax REINFORCE ranks `#1` on both `variant_slip_shift` and `variant_reward_shift` with the smallest return drops ($\Delta = -10.95$ and $-5.60$), illustrating that optimal specialization to a deterministic baseline reward/transition model (`dp`, `td`) can increase fragility when dynamics or reward weights change unexpectedly.

#### Concrete Verified Failure Cases

Three representative failure families from `experiments/results/robustness_raw.csv` (plus Supplementary Case 2b) were independently re-executed and parity-verified via `experiments/analyze_failure_cases.py` (full step-by-step traces in `docs/failure_cases.md`):

1. **Case 1 — Unvisited-State Blind Spot (`variant_start_shift`, `seed=42`, `ep_idx=15`, `eval_seed=14215`):** Spawning directly on `C3=(4, 3)` with `coin_mask=000` (`state_id = 216`, never visited during fixed-start baseline training) leaves `td`'s Q-row untouched at `[15.0, 15.0, 15.0, 15.0]` and `pg`'s logits at `[0.0, 0.0, 0.0, 0.0]`. Greedy `argmax` tie-breaking moves `UP`: `td` subsequently lands on `(5, 3, 100)` (`state_id = 268`) and bumps `DOWN` into the bottom border for `57` consecutive steps (`steps = 60`, `total_reward = -9.00`), while `pg` reaches `(1, 4, 000)` (`state_id = 80`) and bumps `DOWN` into wall `(2, 4)` for `56` consecutive steps (`steps = 60`, `total_reward = -12.00`). On the exact same `eval_seed`, frozen `dp` collects all three coins and reaches `G` in `18` steps (`+15.40`). *(Animated comparison archived in `report/figures/failure_case1_start_shift.gif`.)*
2. **Case 2 — Risk-Blind Deterministic Pathing (`variant_slip_shift`, `td`, `seed=42`, `ep_idx=20` & `ep_idx=39`):**

    - *Corridor slip (`ep_idx=20`, `eval_seed=14220`):* Frozen `td` collects all three coins and reaches `(4, 5)` at step `20` (`+5.00`), one square above `G=(5, 5)`. On step `21`, intending `DOWN` into `G` (`Q = 9.800`) suffers a perpendicular `LEFT` slip into the hazard bottleneck `(4, 4)` (`+4.80`), sandwiched between `H2=(3, 4)` and `H3=(5, 4)`. On step `22`, selecting `RIGHT` (`Q = 9.502`) back toward `(4, 5)` slips `UP` into `H2=(3, 4)` (`−10.2` terminal reward, finishing at `−5.40` in `22` steps). *(Animated trajectory archived in `report/figures/failure_case2_slip_hazard.gif`.)*
    - *Supplementary Case 2b — Mid-route slip (`ep_idx=39`, `eval_seed=14239`):* Figure 9 illustrates an earlier failure mode directly beneath `H1=(2, 2)`. After collecting `C2=(2, 1)` at step `3`, frozen `td` reaches `(3, 2, 010)` at step `5` (`+2.00`), where `Q(3, 2, 010) = [-10.2, 12.2087, 11.8867, 11.5689]`. Commanding `RIGHT` toward `(3, 3)` incurs a `12.5%` perpendicular `UP` slip directly into `H1=(2, 2)` on step `6` (`−10.2` terminal reward, finishing at `−8.20` in `6` steps). *(Animated trajectory archived in `report/figures/failure_td_slip_shift.gif`.)*

3. **Case 3 — Frozen Reward Misspecification (`variant_reward_shift`, `ep_idx=0`, `eval_seed=14200` / `20100`):** Figure 10 contrasts the frozen 18-step three-coin `dp`/`td` route (`+7.00`, losing `−1.40` on the eight-step `C1` detour after `C3`) and `pg` seed `101`'s 18-step backtracking route (`+6.80`, `−1.60` below optimal) against `pg` seed `303`'s ten-step two-coin route (`+8.40`, collecting on-path `C2` and `C3` with zero detour).

![](figures/failure_td_slip_shift.png)

**Figure 9:** Deterministic Q-Learning policy commands `RIGHT` directly below `H1=(2,2)` on step 6 and slips perpendicularly `UP` into termination (`−8.20` total return).

![](figures/failure_case3_reward_detour.png)

**Figure 10:** Frozen `dp`/`td` and `pg` seed `101` persist in 18-step detours to `C1` (`+7.00` and `+6.80`) after `coin_reward` drops to `+0.2`, whereas `pg` seed `303` takes the optimal 10-step route (`+8.40`).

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

**1. Exponential tabular state explosion.** Restoring the Markov property via a $K$-bit coin mask yields encoded state-space size $|\mathcal{S}_{\text{encoded}}| = H \cdot W \cdot 2^K$. For our $6 \times 6$, $K = 3$ board, $|\mathcal{S}_{\text{encoded}}| = 36 \times 8 = 288$ (`216` active non-terminal states), making exact Bellman sweeps and tabular Q/logit tables trivial. Scaling to a $50 \times 50$ grid with $K = 20$ collectible items, however, explodes to:

$$|\mathcal{S}_{\text{encoded}}| = 50 \times 50 \times 2^{20} = 2{,}621{,}440{,}000 \approx 2.62 \times 10^9 \text{ states.}$$

Storing a single `float64` state-value table $V(s)$ alone would require `20.97 GB` (`19.53 GiB`) of RAM (`83.89 GB` / `78.12 GiB` for a four-action $Q(s, a)$ table), and each DP Bellman sweep scales as $O(|\mathcal{S}|^2 |\mathcal{A}|)$ in dense form—rendering tabular DP, Q-Learning, and tabular REINFORCE computationally intractable without function approximation (Sutton & Barto, 2018).

**2. Model dependence vs. exploration coverage.** Value Iteration relies on an exact, stationary transition model $P(s', r \mid s, a)$ (Bellman, 1957). When the deployment physics diverge from the assumed model (`slip_prob = 0.25` vs. `0.0`), DP suffers a `64.2%` hazard rate because it never priced transition risk into its backups. Conversely, tabular model-free methods (`td`, `pg`) need no transition model, but training from a single fixed start `S=(0, 0)` leaves off-trajectory states like `s = 216` completely unvisited, causing catastrophic generalization collapse (`21.2%–35.0%` success) on `variant_start_shift`.

**3. Policy-gradient variance and compute sensitivity.** As established in the baseline ablation (Section 3.3, Table 3), removing the learned value baseline severely degrades REINFORCE stability. Even *with* the online state-value baseline and linear entropy annealing, Monte Carlo policy gradients (Williams, 1992) still exhibit substantially higher seed-to-seed variance (`± 0.61` on baseline; `± 4.07` 95% CI on `variant_start_shift`), require `2×` more episodes (`10,000` vs. `5,000`) and `3.2×` more wall-clock compute (`10.45 s` vs. `3.25 s`) than Q-Learning, and still converge to two-coin local optima (`13.44`) rather than the global three-coin optimum (`15.40`).

**4. Reward-shaping and horizon sensitivity.** The baseline reward schedule (`step_penalty = -0.2`, `coin_reward = +3.0`) gives the eight-step detour to `C1=(0, 4)` a narrow net undiscounted margin of $+3.0 - 8 \times 0.2 = +1.40$ (and discounted margin $13.570462 - 12.987554 = +0.582908$ at $\gamma = 0.99$, which reverses at $\gamma = 0.95$). When `coin_reward` drops to `+0.2` in `variant_reward_shift`, that margin flips to `−1.40`, exposing how scalar value/policy tables hard-code training reward weights and cannot adapt without replanning or reward-conditioned representations.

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

---

## 7. Team Contribution Log

All contributions below are verified directly against merged GitHub pull requests (`#16`–`#34`) and repository files in `AIU-SoftWave/gridquest-rl`, as summarized in Table 11 (full chronological PR audit in `docs/CONTRIBUTION_LOG.md`).

**Table 11:** All five team members delivered code, tests, figures, and report sections across 19 merged PRs (`#16`–`#34`). Source: `docs/CONTRIBUTION_LOG.md`.

| Member | Role & Review Partner | Merged PRs (Issues) | Code & Test Modules | Figures, Experiments & Report Sections |
| :--- | :--- | :--- | :--- | :--- |
| `@AbooSalh` | Team Lead & Env Architect (reviews `@yomnaElmenawy`) | PR `#16` (`#1`), PR `#17` (`#2`), PR `#18` (`#3`), PR `#25`, PR `#27` (`#11`), PR `#32` (`#10`), Issue `#14` (this report) | `env/gridworld.py`, `agents/base.py`, `experiments/analyze_failure_cases.py`, `tests/test_env.py`, `tests/test_base_agent.py`, `report/build_report.py` | `docs/mdp_specification.md`, `docs/failure_cases.md`, `fig1_gridworld_map.png`, `fig2_state_transition.{dot,png}`, `failure_case1–3`, Report §§1–2, §5.3 (Cases 1–3), §7 & Final Report PDF |
| `@yomnaElmenawy` | Dynamic Programming & Plots (reviews `@Abdullrahmanalkady-cmd`) | PR `#24` (`#5`), PR `#26`, PR `#28` (`#12`), PR `#29` | `agents/value_iteration.py`, `viz/plots.py`, QA fixes (`q_learning.py`, `reinforce.py`), `tests/test_value_iteration.py`, `tests/test_plots.py` | Analytical plotting suite (`plots.py`), `docs/explanations/05-value-iteration.md`, Report §3.1 (DP), §3.3 (PG), §§4.1–4.2, §4.4 |
| `@Abdullrahmanalkady-cmd` | TD Control & Tuning (reviews `@Mostafa-abozead`) | PR `#20` (`#6`), PR `#21` (`#12`), PR `#23` (`#12`), PR `#33` (`#10`) | `agents/q_learning.py`, `experiments/sweep_td.py`, `analyze_failure_cases.py` (Case 2b), `tests/test_q_learning.py` | `experiments/sweep_td_results.{csv,json}`, `failure_td_slip_shift.{png,gif}`, `docs/explanations/06-q-learning.md`, Report §3.2 (TD), §4.3 (TD sweep), §5.3 (Case 2b) |
| `@Mostafa-abozead` | Policy Gradient & Stability (reviews `@Omaral-Mukhtar`) | PR `#22` (`#7`) | `agents/reinforce.py`, `experiments/ablation_pg.py`, `tests/test_reinforce.py`, `tests/test_ablation_pg.py` | `experiments/ablation_pg/{raw_returns.csv,aggregated_stats.csv,learning_curves.png,summary.json}`, `docs/explanations/07-reinforce.md`, PG ablation data for §3.3 |
| `@Omaral-Mukhtar` | Evaluation, 2D Renderer & Robustness Lead (reviews `@AbooSalh`) | PR `#19` (`#4`), PR `#30` (`#8`), PR `#31` (`#9`), PR `#34` (`#13`) | `viz/renderer.py`, `eval/{evaluate,robustness}.py`, `viz/plots.py` (delta heatmap), `tests/test_renderer.py`, `tests/test_eval.py` | `experiments/checkpoints/*.npz` (`15`), `experiments/results/*`, `demo_*_baseline.gif` (`3`), `fig_learning_curves.png`, `fig_dp_*.png` (`2`), `fig_robustness_*.png` (`3`), Report §§5–6 |
