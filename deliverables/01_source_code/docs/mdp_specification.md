# GridQuest-RL: Formal MDP Specification, Diagrams & Optimal Path Proof

This document provides the complete mathematical Markov Decision Process (MDP) specification, state-transition diagram, environment logic flowchart, structured pseudocode, and hand-verified optimal baseline paths for **GridQuest-RL** (Rubric Sections 1.2–1.4, Issue `#3`).

---

## 1. Game Overview & 6×6 Grid Map

**GridQuest** is an episodic 6×6 treasure-hunt gridworld where an agent starts at `S=(0, 0)`, navigates around 5 impassable walls (`#`), avoids 3 terminal hazard pits (`H1..H3`), optionally collects up to 3 one-time coins (`C1..C3`), and exits at the terminal goal `G=(5, 5)` within `max_steps = 60` moves.

### Board Layout

```text
  Col:  0   1   2   3   4   5
Row 0: [S] [.] [.] [#] [C1][.]
Row 1: [.] [#] [.] [.] [.] [.]
Row 2: [.] [C2][H1][.] [#] [.]
Row 3: [.] [.] [.] [.] [H2][.]
Row 4: [#] [.] [#] [C3][.] [.]
Row 5: [.] [.] [.] [.] [H3][G]
```

### Complete Tile Coordinate Table

| Tile Type | Symbol | Coordinates `(row, col)` | Count | Role in MDP |
| :--- | :---: | :--- | :---: | :--- |
| Baseline Start | `S` | `(0, 0)` | 1 | Fixed initial cell in `baseline`, `variant_slip_shift`, and `variant_reward_shift` |
| Solid Walls | `#` | `(0, 3)`, `(1, 1)`, `(2, 4)`, `(4, 0)`, `(4, 2)` | 5 | Impassable obstacles; bumping into a wall or border keeps agent at `(row, col)` |
| Hazard Pits | `H1..H3` | `H1=(2, 2)`, `H2=(3, 4)`, `H3=(5, 4)` | 3 | Terminal failure states (`hazard_penalty = -10.0`, `terminated = True`, `success = False`) |
| Collectible Coins | `C1..C3` | `C1=(0, 4)` (bit 0), `C2=(2, 1)` (bit 1), `C3=(4, 3)` (bit 2) | 3 | One-time collectible bonuses (`coin_reward = +3.0` baseline; `+0.2` in reward shift) |
| Goal Exit | `G` | `(5, 5)` | 1 | Terminal success state (`goal_reward = +10.0`, `terminated = True`, `success = True`) |
| Walkable Floor | `.` | Remaining 23 cells | 23 | Standard traversable floor cells |

- **Non-terminal walkable cells:** $36 - 5 - 3 - 1 = 27$ cells (all 27 cells and `G` are mutually reachable from `(0, 0)` without touching any hazard).

---

## 2. Formal RL Problem Specification

GridQuest is modeled as a finite, discrete-time episodic Markov Decision Process:

$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma, T_{\max})$$

### 2.1 State Space $\mathcal{S}$
Because each coin can be collected at most once, `(row, col)` alone is **non-Markovian** (future coin rewards would depend on visit history). Augmenting position with a 3-bit `coin_mask` $m \in \{0, 1, \dots, 7\}$ restores the **Markov property**:

$$s = (r, c, m) \longleftrightarrow \text{state\_id} = ((r \cdot 6 + c) \ll 3) \mid m \in \{0, 1, \dots, 287\}$$

- **Bit assignment:** bit `0` (`0b001`) = `C1=(0,4)`, bit `1` (`0b010`) = `C2=(2,1)`, bit `2` (`0b100`) = `C3=(4,3)`.
- **Total encoded IDs:** $|\mathcal{S}_{\text{enc}}| = 6 \times 6 \times 8 = 288$.
- **Active non-terminal states:** $|\mathcal{S}_{\text{non-term}}| = 27 \times 8 = 216$.
- **Terminal absorbing states:** Any state with $(r, c) \in \{\text{G}\} \cup \{\text{H1}, \text{H2}, \text{H3}\}$.

### 2.2 Action Space $\mathcal{A}$
Four deterministic directional intents indexed clockwise so perpendicular slips are modular arithmetic:

$$\mathcal{A} = \{0:\text{UP } (-1,0),\; 1:\text{RIGHT } (0,+1),\; 2:\text{DOWN } (+1,0),\; 3:\text{LEFT } (0,-1)\}$$

### 2.3 Transition Dynamics $P(s', r \mid s, a)$
Given non-terminal state $s = (r, c, m)$, intended action $a \in \mathcal{A}$, and slip probability $p_{\text{slip}} \in [0, 1]$:

$$a_{\text{exec}} = \begin{cases} a & \text{with probability } 1 - p_{\text{slip}} \\ (a - 1) \bmod 4 & \text{with probability } p_{\text{slip}} / 2 \\ (a + 1) \bmod 4 & \text{with probability } p_{\text{slip}} / 2 \end{cases}$$

For any executed action $a_{\text{exec}}$ with delta $(\Delta r, \Delta c)$:
1. Compute candidate cell $(r', c') = (r + \Delta r, c + \Delta c)$.
2. If $(r', c')$ is out of bounds or $(r', c') \in \text{WALLS}$, stay in place: $(r', c') \leftarrow (r, c)$.
3. If $(r', c') \in \text{COINS}$ with bit index $i$ and $(m \mathbin{\&} (1 \ll i)) = 0$, set $m' = m \mid (1 \ll i)$; otherwise $m' = m$.
4. Duplicate outcomes $(s', r_{\text{step}}, \text{terminated})$ arising from distinct slip branches (e.g., two wall bounces in a corner) are merged by summing their probabilities, ensuring $\sum_{s', r} P(s', r \mid s, a) = 1$ strictly.

### 2.4 Additive Reward Function $R(s, a, s')$
Every transition incurs `step_penalty = -0.2`, plus any additive event rewards upon entering $(r', c')$:

| Transition Event | Formula | Baseline Value | `variant_reward_shift` |
| :--- | :--- | :---: | :---: |
| Regular floor / wall bump / revisited coin | `step_penalty` | `-0.2` | `-0.2` |
| First pickup of coin $C_i$ | `step_penalty + coin_reward` | `+2.8` | `0.0` |
| Entering Goal `G=(5, 5)` | `step_penalty + goal_reward` | `+9.8` | `+9.8` |
| Entering Hazard `H1`, `H2`, or `H3` | `step_penalty + hazard_penalty` | `-10.2` | `-10.2` |

### 2.5 Return Objectives, Termination & Truncation
- **Discounted Return (optimized by agents):** $G_0 = \sum_{t=0}^{T-1} \gamma^t r_{t+1}$
- **Undiscounted Episode Return (reported in evaluation):** $R_{\text{total}} = \sum_{t=0}^{T-1} r_{t+1}$
- **Termination (`terminated = True`):** Agent enters `G=(5, 5)` (`success = True`) or any hazard in `HAZARDS` (`hit_hazard = True`, `success = False`).
- **Truncation (`truncated = True`):** Episode reaches $T_{\max} = 60$ steps without terminating (`terminated = False`, `success = False`).

### 2.6 Four Named Evaluation Presets (`ENV_PRESETS`)

| Preset | `start_mode` | `slip_prob` | `coin_reward` | Stress-Test Purpose |
| :--- | :--- | :---: | :---: | :--- |
| `baseline` | `"fixed"` `(0, 0)` | `0.0` | `3.0` | Training & baseline evaluation |
| `variant_start_shift` | `"random_valid"` (27 cells) | `0.0` | `3.0` | Generalization to unseen starting cells |
| `variant_slip_shift` | `"fixed"` `(0, 0)` | `0.25` | `3.0` | Robustness to stochastic transitions near `(4, 4)` |
| `variant_reward_shift` | `"fixed"` `(0, 0)` | `0.0` | `0.2` | Frozen-policy suboptimality under reward shift |

### 2.7 Explicit Assumptions
- **Full Observability:** The agent observes the exact encoded state `(row, col, coin_mask)` at every step (no partial observability or sensor noise).
- **Finite Episodic Horizon:** Every episode ends in at most `T_max = 60` steps via terminal absorption or time-limit truncation.
- **Stationarity Within Each Condition:** Transition probabilities $P$ and rewards $R$ remain fixed throughout training on `baseline` and throughout evaluation on each held-out variant.
- **Frozen-Policy Transfer:** Policies trained on `baseline` are frozen before evaluation on the 3 shift variants (no online adaptation, fine-tuning, or replanning).
- **Zero Simulator–Model Drift:** Both `step()` and `get_transition_model()` derive from the single helper `_resolve_deterministic_move()`.
- **Initial Coin State:** Every `reset()` initializes `coin_mask = 0` (including if `variant_start_shift` spawns on a coin cell; coins are awarded only upon entering via `step()`).

---

## 3. State-Transition Diagram (Local Slice Near `C3` & Goal `G`)

The diagram below illustrates coin bitmask flipping at `C3=(4, 3)` and the critical bottleneck at `(4, 4)` flanked by `H2=(3, 4)` and `H3=(5, 4)`, comparing **deterministic (`baseline`)** vs. **25% slip (`variant_slip_shift`)** transitions:

```mermaid
flowchart LR
    s0["(3, 3), mask=010 (C2 collected)"] -- "DOWN | p=1.0 | r=+2.8 (collects C3, bit 2: 0->1)" --> s1["(4, 3), mask=110 (C2, C3)"]
    s1 -- "RIGHT | p=1.0 (baseline) | r=-0.2" --> s2["(4, 4), mask=110 (Hazard Bottleneck)"]

    s2 -- "RIGHT (baseline: p=1.0 / slip: p=0.75) | r=-0.2" --> s3["(4, 5), mask=110"]
    s2 -- "RIGHT slips UP (slip: p=0.125) | r=-10.2" --> h2["H2=(3, 4) TERMINAL (hit_hazard=True)"]
    s2 -- "RIGHT slips DOWN (slip: p=0.125) | r=-10.2" --> h3["H3=(5, 4) TERMINAL (hit_hazard=True)"]

    s3 -- "DOWN (baseline: p=1.0 / slip: p=0.75) | r=+9.8" --> g["G=(5, 5) TERMINAL (success=True)"]
```

---

## 4. Environment Logic Flowchart & Pseudocode

### 4.1 `STEP(state, action)` Logic Flowchart

```mermaid
flowchart TD
    Start["STEP(action)"] --> Guard{"Episode active?\n(reset called and not done)"}
    Guard -- "No" --> Err["Raise RuntimeError"]
    Guard -- "Yes" --> Slip{"slip_prob > 0?"}
    Slip -- "No" --> Det["exec_action = action"]
    Slip -- "Yes" --> Sample["Sample u ~ Uniform(0,1):\n[0, 1-p) -> action\n[1-p, 1-p/2) -> (action-1)%4\n[1-p/2, 1) -> (action+1)%4"]
    Det --> Move["Compute candidate (nr, nc) = (r+dr, c+dc)"]
    Sample --> Move
    Move --> Wall{"Out of bounds or\n(nr, nc) in WALLS?"}
    Wall -- "Yes" --> Stay["(nr, nc) = (r, c)"]
    Wall -- "No" --> Keep["Keep (nr, nc)"]
    Stay --> Coin["reward = step_penalty (-0.2)"]
    Keep --> Coin
    Coin --> CoinCheck{"(nr, nc) in COINS and\nbit i of mask == 0?"}
    CoinCheck -- "Yes" --> Flip["Set bit i = 1\nreward += coin_reward\ncollected_coin = True"]
    CoinCheck -- "No" --> TermCheck{"(nr, nc) == GOAL\nor in HAZARDS?"}
    Flip --> TermCheck
    TermCheck -- "GOAL" --> Win["reward += +10.0\nterminated = True\nsuccess = True"]
    TermCheck -- "HAZARD" --> Lose["reward += -10.0\nterminated = True\nhit_hazard = True"]
    TermCheck -- "Neither" --> Cont["terminated = False"]
    Win --> Trunc["steps += 1\ntruncated = (not terminated) and (steps >= max_steps)"]
    Lose --> Trunc
    Cont --> Trunc
    Trunc --> Return["Return (next_state, reward, terminated, truncated, info)"]
```

### 4.2 Structured Pseudocode

```text
FUNCTION RESET(config, seed):
    IF seed IS NOT None:
        rng ← DefaultRNG(seed)
    IF config.start_mode == "fixed":
        (row, col) ← (0, 0)
    ELSE:
        (row, col) ← UniformChoice(rng, valid_start_cells)   # 27 non-terminal walkable cells
    coin_mask ← 0
    state ← ENCODE_STATE(row, col, coin_mask)
    steps ← 0
    done ← False
    RETURN (state, info)

FUNCTION RESOLVE_DETERMINISTIC_MOVE(row, col, coin_mask, exec_action, config):
    (dr, dc) ← ACTION_DELTAS[exec_action]
    (nr, nc) ← (row + dr, col + dc)
    IF NOT (0 ≤ nr < 6 AND 0 ≤ nc < 6) OR (nr, nc) ∈ WALLS:
        (nr, nc) ← (row, col)

    reward ← config.step_penalty
    new_mask ← coin_mask
    collected_coin ← False
    IF (nr, nc) ∈ COINS:
        bit ← COINS[(nr, nc)]
        IF (new_mask BITWISE_AND (1 << bit)) == 0:
            new_mask ← new_mask BITWISE_OR (1 << bit)
            reward ← reward + config.coin_reward
            collected_coin ← True

    terminated ← False; success ← False; hit_hazard ← False
    IF (nr, nc) == GOAL_CELL:
        reward ← reward + config.goal_reward
        terminated ← True; success ← True
    ELSE IF (nr, nc) ∈ HAZARDS:
        reward ← reward + config.hazard_penalty
        terminated ← True; hit_hazard ← True

    next_state ← ENCODE_STATE(nr, nc, new_mask)
    RETURN (next_state, reward, terminated, success, hit_hazard, collected_coin)

FUNCTION STEP(action):
    IF state IS None OR done:
        RAISE RuntimeError
    (row, col, mask) ← DECODE_STATE(state)
    IF config.slip_prob ≤ 0.0:
        exec_action ← action
    ELSE:
        u ← Uniform(rng, 0.0, 1.0)
        IF u < 1.0 - config.slip_prob:
            exec_action ← action
        ELSE IF u < 1.0 - config.slip_prob / 2.0:
            exec_action ← (action - 1) mod 4
        ELSE:
            exec_action ← (action + 1) mod 4

    (next_state, reward, terminated, success, hit_hazard, collected_coin) ←
        RESOLVE_DETERMINISTIC_MOVE(row, col, mask, exec_action, config)
    steps ← steps + 1
    truncated ← (NOT terminated) AND (steps ≥ config.max_steps)
    done ← terminated OR truncated
    state ← next_state
    RETURN (next_state, reward, terminated, truncated, info)
```

---

## 5. Hand-Verified Optimal Baseline Path Proof (Ground Truth for `#5`, `#6`, `#7`)

> **Crucial Distinction ($\gamma = 0.95$ vs. $\gamma = 0.99$):** Because `C2=(2, 1)` and `C3=(4, 3)` lie directly on a Manhattan-shortest `10`-step path from `(0, 0)` to `(5, 5)`, whereas `C1=(0, 4)` requires an `+8`-step detour (`L = 18` total steps), the discount factor $\gamma$ determines whether detours to `C1` pay off! Both exact ground-truth optima are proved below so all downstream agents (`#5`, `#6`, `#7`) can verify against whichever $\gamma$ they run.

### 5.1 Optimal Baseline Path at $\gamma = 0.95$ (2-Coin Manhattan-Shortest Path, $L = 10$)

| Step $t$ | Action | Cell $(r, c)$ | `coin_mask` | Step Reward $r_t$ | Discounted Term $0.95^{t-1} r_t$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | — | `(0, 0)` | `000` (`0`) | — | — |
| 1 | `DOWN` | `(1, 0)` | `000` (`0`) | `-0.2` | `-0.200000` |
| 2 | `DOWN` | `(2, 0)` | `000` (`0`) | `-0.2` | `-0.190000` |
| 3 | `RIGHT` | `(2, 1)` (`C2`) | `010` (`2`) | `+2.8` | `+2.527000` |
| 4 | `DOWN` | `(3, 1)` | `010` (`2`) | `-0.2` | `-0.171475` |
| 5 | `RIGHT` | `(3, 2)` | `010` (`2`) | `-0.2` | `-0.162901` |
| 6 | `RIGHT` | `(3, 3)` | `010` (`2`) | `-0.2` | `-0.154756` |
| 7 | `DOWN` | `(4, 3)` (`C3`) | `110` (`6`) | `+2.8` | `+2.058257` |
| 8 | `RIGHT` | `(4, 4)` | `110` (`6`) | `-0.2` | `-0.139667` |
| 9 | `RIGHT` | `(4, 5)` | `110` (`6`) | `-0.2` | `-0.132684` |
| 10 | `DOWN` | `(5, 5)` (`G`) | `110` (`6`) | `+9.8` | `+6.176444` |

- **Path Length:** $L = 10$ (Manhattan lower bound $|5-0| + |5-0| = 10$)
- **Undiscounted Return:** $R_{\text{total}} = 10.0 + 2 \times 3.0 - 0.2 \times 10 = \mathbf{14.00}$
- **Exact Optimal Discounted Value ($\gamma = 0.95$):** $V^*_{0.95}(s_0) = \mathbf{9.610218}$
- *(Why skip `C1` at $\gamma = 0.95$? Taking the `+8`-step detour to `C1` delays the `+10.0` goal reward from $t=10$ to $t=18$, losing more in exponential discounting than `+3.0` recovers!)*

### 5.2 Maximum-Undiscounted & $\gamma = 0.99$-Optimal Path (All 3 Coins: `C2 → C3 → C1 → G`, $L = 18$)

Collecting all 3 coins in minimum steps ($L = 18$) follows:

```text
(0,0) →D (1,0) →D (2,0) →R (2,1)[C2] →D (3,1) →R (3,2) →R (3,3) →D (4,3)[C3]
      →U (3,3) →U (2,3) →U (1,3) →R (1,4) →U (0,4)[C1] →R (0,5) →D (1,5)
      →D (2,5) →D (3,5) →D (4,5) →D (5,5)[G]
```

- **Path Length:** $L = 18$ (strictly shortest valid path collecting all 3 coins without touching walls or hazards)
- **Undiscounted Return (Board Maximum):** $R_{\text{total}} = 10.0 + 3 \times 3.0 - 0.2 \times 18 = \mathbf{15.40}$
- **Exact Optimal Discounted Value ($\gamma = 0.99$):** $V^*_{0.99}(s_0) = \mathbf{13.570462}$ (strictly beats the 10-step 2-coin path, which scores $12.987554 \approx 12.99$ at $\gamma = 0.99$)
- **Note on Coin Order:** Visiting `C2 → C3 → C1 → G` (`13.570462`) strictly beats `C2 → C1 → C3 → G` (`13.406796`, also $L=18$) under $\gamma = 0.99$ because `C3` is collected earlier (step 7 vs. step 15) and suffers less discounting!

### 5.3 Comparison with `variant_reward_shift` (`coin_reward = +0.2`)
- When `coin_reward` drops from `+3.0` to `+0.2`, picking up a coin yields `-0.2 + 0.2 = 0.0`.
- Any extra detour step to reach `C1=(0, 4)` costs `-0.2` per step (`-1.6` across 8 extra steps) for only `+0.2` coin bonus → **net loss of `-1.40` undiscounted return**.
- Thus, the optimal policy under `variant_reward_shift` takes the 10-step path through `C2` and `C3` (`R_total = 8.40`, $V^*_{0.99}(s_0) = 7.607130$; $V^*_{0.95}(s_0) = 5.024960$), whereas a frozen $\gamma = 0.99$ baseline policy still detours to `C1` and drops to `R_total = 7.00`!

---

## 6. Viva / Presentation Q&A Reference

1. **What makes a problem an MDP, and what happens if we violate the Markov assumption?**
   - An MDP requires $P(S_{t+1}, R_{t+1} \mid S_t, A_t, S_{t-1}, \dots, S_0) = P(S_{t+1}, R_{t+1} \mid S_t, A_t)$. If we omitted `coin_mask` and used only `(row, col)`, rewards on coin cells would depend on past visits — breaking the Bellman optimality equations so Value Iteration and Q-Learning could no longer converge to a single consistent value per state.
2. **Why is collecting all 3 coins optimal in `baseline` (`coin_reward = +3.0`, $\gamma = 0.99$) but suboptimal when `coin_reward` drops to `+0.2` in Variant 3?**
   - In `baseline`, the `+3.0` reward for `C1` outweighs the 8 extra step penalties (`-1.6`, net `+1.4` undiscounted gain). In Variant 3, `C1` only pays `+0.2` while the 8-step detour still costs `-1.6` — a net `-1.4` loss. A frozen policy trained on `baseline` cannot adapt to this reward shift and wastes steps chasing `C1`.
