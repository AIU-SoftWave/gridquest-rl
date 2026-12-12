# Sections 1–2: Project Objective, Game Description, and MDP Formulation

---

## 1. Project Objective and Game Description

### 1.1 Research Objective

Reinforcement learning (RL) offers three complementary routes to a policy. Model-based dynamic programming (DP) plans directly with an explicit transition model; temporal-difference (TD) control learns action values from sampled experience; and policy-gradient (PG) methods optimize a parameterized policy directly. Comparing these families is difficult in high-dimensional or pixel-based domains, where differences in representation, tuning budget, and environment stochasticity can dominate the algorithmic comparison. GridQuest-RL removes those confounds. It is a compact, fully specified episodic MDP for which the exact transition model and the optimal value function are known, so DP can supply a ground-truth reference while TD and PG operate on exactly the same state space, action set, reward function, and evaluation protocol.

The project addresses three questions. First, under a common tabular representation and a fixed model-free training budget, how closely do TD and PG policies approach the exact DP optimum? Second, after training on the deterministic baseline, how much do the frozen policies degrade when a single factor of the environment changes: the initial-state distribution, the transition dynamics, or the coin reward? Third, what trade-offs in convergence, stability, sample efficiency, and robustness emerge between the three families? The robustness protocol is deliberately zero-retraining: no policy is fine-tuned, re-planned, or re-tuned on any shift condition.

### 1.2 Game Description

GridQuest-RL is a 6×6 treasure-hunt gridworld. The agent starts at $S=(0,0)$ in the top-left corner and must reach $G=(5,5)$ in the bottom-right corner. The board contains five impassable walls, three terminal hazard pits ($H_1$–$H_3$), and three one-time collectible coins ($C_1$–$C_3$). At each step the agent observes its current cell and the set of remaining coins and chooses one of four moves: UP, RIGHT, DOWN, or LEFT. A move into a wall or off the board leaves the agent in place and still incurs the step cost. Entering a coin cell for the first time collects it; re-entering the cell has no additional effect. Entering the goal ends the episode successfully, while entering a hazard ends it in failure. Every step costs $-0.2$, a first coin pays $+3.0$, the goal pays $+10.0$, and a hazard costs $-10.0$; these event rewards are additive with the step cost. An episode that neither reaches the goal nor hits a hazard within `max_steps = 60` is truncated without success.

Figure 1 shows the baseline map, and Table 1 inventories the tile types and their roles.

![Figure 1: GridQuest-RL baseline map](../figures/fig1_gridworld_map.png)

**Figure 1:** The 6×6 GridQuest-RL baseline map. The agent starts at $S=(0,0)$, must reach $G=(5,5)$, and may collect coins $C_1$–$C_3$; walls are impassable, and hazards $H_1$–$H_3$ terminate the episode with a penalty. Row and column indices are zero-based, with $(0,0)$ at the top-left.

**Table 1:** GridQuest-RL tile inventory. Coordinates use zero-based `(row, col)` indices with `(0, 0)` at the top-left. The 27 non-terminal walkable cells comprise the start cell, 23 floor cells, and 3 coin cells.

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

where $T_{\max}=60$ and the discount factor is fixed at $\gamma=0.99$ for all three agents. The environment itself is undiscounted and supplies only rewards, transitions, and termination flags; $\gamma$ enters the learning objective in Sections 3–5.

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
P(s',\rho\mid s,a) = \sum_{a_{\text{exec}}\in\mathcal{A}} w(a_{\text{exec}}\mid a)\,\mathbb{1}\bigl[f(s,a_{\text{exec}})=(s',\rho)\bigr].
$$

In the deterministic `baseline`, $p_{\text{slip}}=0$, so each action has one outcome. In `variant_slip_shift`, $p_{\text{slip}}=0.25$, so the intended action has probability 0.75 and each perpendicular action 0.125. If distinct slip branches produce the same $(s',\rho)$—for example, two wall bounces in a corner—`get_transition_model()` merges them by summing their probabilities, so $\sum_{s',\rho}P(s',\rho\mid s,a)=1$ exactly. The model contains all 216 active states and four actions; `step()` and `get_transition_model()` both delegate to the same deterministic helper `_resolve_deterministic_move()`, guaranteeing zero simulator–model drift.

Figure 2 shows the local transition structure around the coin $C_3$, the bottleneck `(4, 4)`, and the goal.

![Figure 2: Local state-transition slice](../figures/fig2_state_transition.png)

**Figure 2:** Local state-transition slice around $C_3=(4,3)$, the hazard bottleneck `(4,4)`, and the goal $G=(5,5)$. The diagram shows the deterministic baseline transition and the 25% slip branches of `variant_slip_shift`. Entering $C_3$ from `(3,3)` flips bit 2 of the coin mask from 0 to 1 ($010\to110$); from `(4,4)`, a RIGHT intent succeeds with probability 1.0 in baseline or 0.75 under slip, while each perpendicular slip (UP or DOWN) has probability 0.125 and enters $H_2$ or $H_3$ with reward $-10.2$. The diagram is schematic: node placement indicates transition order, while labels give the actual grid coordinates.

### 2.4 Reward Function

The reward is additive and deterministic conditional on the transition:

$$
R(s,a,s') = r_{\text{step}} +
\mathbb{1}[(r',c')\in C_{\text{coins}}]\,\mathbb{1}[m_i=0]\,r_{\text{coin}} +
\mathbb{1}[(r',c')=G]\,r_{\text{goal}} +
\mathbb{1}[(r',c')\in H]\,r_{\text{hazard}}.
$$

Here $C_{\text{coins}}$ is the set of coin cells and $m_i$ is the bit of the previous mask $m$ associated with the coin at $(r',c')$. In the baseline, $r_{\text{step}}=-0.2$, $r_{\text{coin}}=+3.0$, $r_{\text{goal}}=+10.0$, and $r_{\text{hazard}}=-10.0$. The first-pickup indicator is one only when the entered cell is a coin cell and its bit in $m$ is zero; revisiting an already collected coin yields only $r_{\text{step}}$. The same additive convention is used for terminal events: entering the goal yields $r_{\text{step}}+r_{\text{goal}}=+9.8$, and entering a hazard yields $r_{\text{step}}+r_{\text{hazard}}=-10.2$. Table 2 summarizes the schedule.

**Table 2:** Additive reward schedule. Every transition incurs the step penalty; event rewards are added on entry. Only an uncollected coin pays `coin_reward`, so revisiting a coin cell yields only `step_penalty`.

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
T(s') = \mathbb{1}\bigl[(r',c')\in H\cup\{G\}\bigr].
$$

If the episode has not terminated after a step, it is truncated when the step count reaches $T_{\max}=60$:

$$
\text{truncated}_t = \bigl(1-T(s_t)\bigr)\,\mathbb{1}[t\ge 60].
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
- **Single source of stochasticity.** The baseline is deterministic; the only stochastic element in the benchmark is the slip model of `variant_slip_shift`.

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

and exact optimal discounted value $V^*_{0.99}(s_0)=13.570462$. The competing 10-step route through $C_2$ and $C_3$ (without $C_1$) yields $R_{\text{total}}=14.00$ and discounted return $G_0=12.987554$, so the extra eight-step detour to $C_1$ is worthwhile at $\gamma=0.99$: it costs $8\times 0.2=1.6$ in step penalties and adds $3.0$, for a net gain of $1.4$. At $\gamma=0.95$ the discounting reverses this comparison and the 10-step two-coin route is optimal, with $V^*_{0.95}(s_0)=9.610218$; this is why the project fixes $\gamma=0.99$ throughout. These values are the ground-truth benchmark for the DP, TD, and PG experiments in Sections 3–5.

### 2.8 Environment Reset and Step Logic

The environment follows the standard reset/step interface. `RESET` initializes the start cell, sets the coin mask to zero, and clears the step counter; `STEP` applies the slip model, resolves the deterministic move, increments the step counter, and sets the truncation flag. The pseudocode below mirrors `src/gridquest/env/gridworld.py`; `INFO` contains the row, column, coin mask, step count, success, hit-hazard, and collected-coin fields.

```text
FUNCTION RESET(config, seed):
    IF seed IS NOT NULL:
        rng <- DefaultRNG(seed)
    IF config.start_mode == "fixed":
        (row, col) <- (0, 0)
    ELSE:
        (row, col) <- UniformChoice(rng, VALID_START_CELLS)   # 27 cells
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
    (next_state, reward, terminated, success, hit_hazard, collected_coin) <-
        RESOLVE_DETERMINISTIC_MOVE(row, col, coin_mask, exec_action, config)
    steps <- steps + 1
    truncated <- (NOT terminated) AND (steps >= config.max_steps)
    done <- terminated OR truncated
    state <- next_state
    RETURN (next_state, reward, terminated, truncated, INFO)
```

Because both `step()` and `get_transition_model()` call `RESOLVE_DETERMINISTIC_MOVE`, the simulator and the DP model are identical by construction. This is the property that makes the DP-versus-model-free comparison in Sections 3–5 meaningful.
