# Concrete Robustness Failure Cases & Per-Algorithm Diagnostics

> **Goal:** Connect aggregate zero-retraining robustness drops (see [`experiments/results/robustness_summary.md`](../experiments/results/robustness_summary.md)) to **concrete, 100%-reproducible failure trajectories** from [`experiments/results/robustness_raw.csv`](../experiments/results/robustness_raw.csv) (Rubric Section 6.e).
>
> All traces below were re-executed from the strictly frozen baseline `.npz` checkpoints (zero `train()` calls) using the exact `SeedSequence(eval_seed).spawn(2)` environment seed derivation via [`experiments/analyze_failure_cases.py`](../experiments/analyze_failure_cases.py).

---

## Summary of Documented Failure Cases

| Case | Condition | Agent(s) | `train_seed` | `ep_idx` | `eval_seed` | Start Cell | Steps | Coins | Total Return | Outcome |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `variant_start_shift` | `td` / `pg` (vs. `dp`) | `42` | `15` | `14215` | `(4, 3)` (`mask=000`) | `60` / `60` (vs. `18`) | `1` / `0` (vs. `3`) | `-9.00` / `-12.00` (vs. `+15.40`) | Timeout (`steps=60`) vs. DP `GOAL` |
| **2** | `variant_slip_shift` | `td` | `42` | `20` | `14220` | `(0, 0)` (`mask=000`) | `22` | `3` | `-5.40` | Slipped `(4, 4) -> H2=(3, 4)` (`hit_hazard=True`) |
| **2b** | `variant_slip_shift` | `td` | `42` | `39` | `14239` | `(0, 0)` (`mask=000`) | `6` | `1` | `-8.20` | Mid-route slip `(3, 2) -> H1=(2, 2)` (`hit_hazard=True`) |
| **3** | `variant_reward_shift` | `dp`, `td`, `pg` | `42` / `101` | `0` | `14200` / `20100` | `(0, 0)` (`mask=000`) | `18` / `18` | `3` / `2` | `+7.00` / `+6.80` (vs. `+8.40` optimal) | Suboptimal coin detour (`-1.40` / `-1.60` vs. optimal) |

---

## Failure Case 1 — Unvisited-State Blind Spot (`variant_start_shift`)

- **CSV Records (`experiments/results/robustness_raw.csv`):**
  - `td`: `agent=td, train_seed=42, condition=variant_start_shift, ep_idx=15, eval_seed=14215, total_reward=-9.0, steps=60, success=False, hit_hazard=False, coins_collected=1`
  - `pg`: `agent=pg, train_seed=42, condition=variant_start_shift, ep_idx=15, eval_seed=14215, total_reward=-12.0, steps=60, success=False, hit_hazard=False, coins_collected=0`
  - `dp` (paired control on exact same `eval_seed=14215`): `agent=dp, train_seed=42, condition=variant_start_shift, ep_idx=15, eval_seed=14215, total_reward=15.4, steps=18, success=True, hit_hazard=False, coins_collected=3`
- **Derived Child Env Seed:** `3575610007` (spawns at cell `(4, 3)`, `coin_mask=000`, `state_id=216`).

### What Happened Step-by-Step

Because `GridQuestEnv` awards coins *on entry* to an uncollected coin cell, spawning directly on `C3=(4, 3)` places the agent in `s0 = encode_state(4, 3, 0) = 216`. During baseline training from `(0, 0)`, reaching `(4, 3)` practically only occurs *after* picking up `C2=(2, 1)` (so `coin_mask=010` or `011`). Consequently, state `s0 = 216` was **never visited once** during training by either model-free learner:
- Frozen `td` checkpoint (`td_seed42.npz`): `Q(216, [UP, RIGHT, DOWN, LEFT]) = [15.0, 15.0, 15.0, 15.0]` — completely untouched at its optimistic initialization `q_init = 15.0`.
- Frozen `pg` checkpoint (`pg_seed42.npz`): `theta[216, [UP, RIGHT, DOWN, LEFT]] = [0.0, 0.0, 0.0, 0.0]` — completely untouched zero preferences.

Under `greedy=True`, `np.argmax` breaks ties toward index `0` (`UP`), leading to immediate failure in both model-free agents while `dp` solves the state globally:

1. **Frozen `td` (`steps=60`, `coins=1`, `total_reward=-9.00`):**
   - `step 0 -> 1`: `(4, 3, 000)` $\xrightarrow{\text{UP (tie-break)}}$ `(3, 3, 000)` (`-0.20`).
   - `step 1 -> 2`: `(3, 3, 000)` $\xrightarrow{\text{DOWN}}$ `(4, 3, 100)` — `Q((3,3,000)) = [14.7014, -3.594, 14.7733, 14.6679]`, so it immediately steps back onto `(4, 3)` and collects `C3` (`+2.80`, cumulative `+2.60`).
   - `step 2 -> 3`: `(4, 3, 100)` $\xrightarrow{\text{DOWN}}$ `(5, 3, 100)` (`-0.20`, cumulative `+2.40`; `Q((4,3,100)) = [12.0108, 11.9623, 12.0187, 11.9553]`).
   - `steps 4..60`: At `(5, 3, 100)` (`state_id=268`), `Q(268) = [12.0755, 0.1219, 12.1852, 12.1452]`. `RIGHT` (toward hazard `H3=(5, 4)`) was penalized during training, leaving `DOWN` as the highest remaining partially optimistic entry (`12.1852`). The agent executes `DOWN` against the bottom grid boundary for **57 consecutive steps** until `max_steps=60` truncation (`+3.0 - 60 × 0.2 = -9.00`).
2. **Frozen `pg` (`steps=60`, `coins=0`, `total_reward=-12.00`):**
   - `steps 0..4`: `(4, 3, 000)` $\xrightarrow{\text{UP}}$ `(3, 3)` $\xrightarrow{\text{UP}}$ `(2, 3)` $\xrightarrow{\text{UP}}$ `(1, 3)` $\xrightarrow{\text{RIGHT}}$ `(1, 4, 000)` (`-0.80`).
   - `steps 5..60`: At `(1, 4, 000)` (`state_id=80`), `theta[80] = [-0.0493, 0.0131, 0.1243, -0.0881]` (`DOWN` is greedy), so `pg` slams `DOWN` into wall `(2, 4)` for **56 consecutive steps** until truncation (`-60 × 0.2 = -12.00`).
3. **Frozen `dp` (`steps=18`, `coins=3`, `total_reward=+15.40`):**
   - Computes $V^*(s)$ across all 216 non-terminal states via exact Bellman backups. At `(4, 3, 000)`, `dp` intentionally bumps wall `(4, 2)` via `LEFT` on step 1 to trigger `C3` pickup (`mask -> 100`, `+2.80`), then sweeps `C2=(2, 1)` $\to$ `C1=(0, 4)` $\to$ `G=(5, 5)` in 18 steps (`+15.40`).

![Failure Case 1: DP vs. Q-Learning on variant_start_shift (seed 42, ep 15)](../report/figures/failure_case1_start_shift.gif)

### Root-Cause Diagnosis & Mitigation
- **Root Cause:** Tabular model-free algorithms (`Q-Learning`, `REINFORCE`) only update states visited along rollouts starting at `S=(0, 0)`. Unseen `(cell, coin_mask)` states retain uninformative initializations (`q_init=15.0` or `theta=0.0`) and trap greedy policies in boundary/wall collisions.
- **How to Mitigate (if retraining were allowed):** Use **Exploring Starts** or **start-state domain randomization** during training (sampling initial cells uniformly or via a curriculum across reachable `(cell, mask)` states), optionally paired with linear/neural feature representations (`row, col, coin_mask`) so value/policy estimates generalize smoothly to nearby unvisited states.

---

## Failure Case 2 — Risk-Blind Deterministic Pathing (`variant_slip_shift`)

- **CSV Record (`experiments/results/robustness_raw.csv`):**
  - `agent=td, train_seed=42, condition=variant_slip_shift, ep_idx=20, eval_seed=14220, total_reward=-5.4, steps=22, success=False, hit_hazard=True, coins_collected=3`
- **Derived Child Env Seed:** `470013735` (starts at `S=(0, 0)`, `slip_prob=0.25`).

### Aggregate Q-Learning Degradation (`baseline` vs. `variant_slip_shift`)

Across the 500-episode benchmark (`5 seeds × 100 episodes` in [`experiments/results/robustness_summary.csv`](../experiments/results/robustness_summary.csv)), introducing a `25%` perpendicular slip probability severely degrades the deterministic-trained TD policy (`td_seed42.npz`, trained with `gamma=0.99`, `alpha=0.20`, `epsilon_decay=0.9985`, `q_init=15.0`, `n_episodes=5000`):

| Condition | Mean Return ± 95% CI | Success Rate ± 95% CI | Hazard Rate | Mean Coins | Mean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`slip_prob = 0.00`) | `15.40 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `3.00` | `18.00` |
| `variant_slip_shift` (`slip_prob = 0.25`) | `-1.56 ± 1.81` | `31.0% ± 6.4%` | `60.2%` | `1.86` | `21.09` |
| **Shift Delta ($\Delta$)** | **`-16.96`** | **`-69.0 pp`** | **`+60.2 pp`** | **`-1.14`** | **`+3.09`** |

### Full Step-by-Step Trajectory Trace (`ep_idx=20`, `eval_seed=14220`)

| Step | From `(r, c)` | Coin Mask | Intended Action | Intended Cell | Actual Cell | Slipped? | Step Reward | Cumulative Return |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `(0, 0)` | `000` | `DOWN` | `(1, 0)` | `(1, 0)` | No | `-0.2` | `-0.20` |
| `2` | `(1, 0)` | `000` | `DOWN` | `(2, 0)` | `(2, 0)` | No | `-0.2` | `-0.40` |
| `3` | `(2, 0)` | `000` | `RIGHT` | `(2, 1)` | `(2, 1)` (`C2`) | No | `+2.8` | `+2.40` |
| `4` | `(2, 1)` | `010` | `DOWN` | `(3, 1)` | `(3, 1)` | No | `-0.2` | `+2.20` |
| `5` | `(3, 1)` | `010` | `RIGHT` | `(3, 2)` | `(2, 1)` | **Yes** (`UP`) | `-0.2` | `+2.00` |
| `6` | `(2, 1)` | `010` | `DOWN` | `(3, 1)` | `(3, 1)` | No | `-0.2` | `+1.80` |
| `7` | `(3, 1)` | `010` | `RIGHT` | `(3, 2)` | `(3, 2)` | No | `-0.2` | `+1.60` |
| `8` | `(3, 2)` | `010` | `RIGHT` | `(3, 3)` | `(3, 3)` | No | `-0.2` | `+1.40` |
| `9` | `(3, 3)` | `010` | `DOWN` | `(4, 3)` | `(4, 3)` (`C3`) | No | `+2.8` | `+4.20` |
| `10` | `(4, 3)` | `110` | `UP` | `(3, 3)` | `(3, 3)` | No | `-0.2` | `+4.00` |
| `11` | `(3, 3)` | `110` | `UP` | `(2, 3)` | `(2, 3)` | No | `-0.2` | `+3.80` |
| `12` | `(2, 3)` | `110` | `UP` | `(1, 3)` | `(1, 3)` | No | `-0.2` | `+3.60` |
| `13` | `(1, 3)` | `110` | `RIGHT` | `(1, 4)` | `(1, 4)` | No | `-0.2` | `+3.40` |
| `14` | `(1, 4)` | `110` | `UP` | `(0, 4)` | `(0, 4)` (`C1`) | No | `+2.8` | `+6.20` |
| `15` | `(0, 4)` | `111` | `RIGHT` | `(0, 5)` | `(0, 4)` | **Yes** (`UP` wall) | `-0.2` | `+6.00` |
| `16` | `(0, 4)` | `111` | `RIGHT` | `(0, 5)` | `(0, 5)` | No | `-0.2` | `+5.80` |
| `17` | `(0, 5)` | `111` | `DOWN` | `(1, 5)` | `(1, 5)` | No | `-0.2` | `+5.60` |
| `18` | `(1, 5)` | `111` | `DOWN` | `(2, 5)` | `(2, 5)` | No | `-0.2` | `+5.40` |
| `19` | `(2, 5)` | `111` | `DOWN` | `(3, 5)` | `(3, 5)` | No | `-0.2` | `+5.20` |
| `20` | `(3, 5)` | `111` | `DOWN` | `(4, 5)` | `(4, 5)` | No | `-0.2` | `+5.00` |
| **`21`** | **`(4, 5)`** | **`111`** | **`DOWN`** | **`(5, 5)` (`G`)** | **`(4, 4)`** | **Yes (`LEFT`)** | **`-0.2`** | **`+4.80`** |
| **`22`** | **`(4, 4)`** | **`111`** | **`RIGHT`** | **`(4, 5)`** | **`(3, 4)` (`H2`)** | **Yes (`UP`)** | **`-10.2`** | **`-5.40`** |

At step 20, `td` holds all 3 coins (`+5.00`) one cell above `G=(5, 5)`. On step 21 (`Q((4, 5, 111)) = [9.207, 9.502, 9.800, 9.2074]`), intending `DOWN` into `G` suffers a perpendicular `LEFT` slip into `(4, 4)`. Cell `(4, 4)` is sandwiched directly between hazards `H2=(3, 4)` and `H3=(5, 4)`, so **any** horizontal exit (`RIGHT` or `LEFT`) incurs a `25%` perpendicular slip probability (`12.5%` into `H2`, `12.5%` into `H3`). On step 22 (`Q((4, 4, 111)) = [-10.0141, 9.502, -7.4942, 9.1898]`), `td` selects `RIGHT` and slips `UP` into `H2=(3, 4)` (`-10.2` terminal reward, `-5.40` total).

![Failure Case 2: Q-Learning slipping into H2=(3,4) on variant_slip_shift (seed 42, ep 20)](../report/figures/failure_case2_slip_hazard.gif)

### Supplementary Case 2b — Mid-Route Hazard Slip into `H1=(2, 2)` (`ep_idx=39`, `eval_seed=14239`)

- **CSV Record (`experiments/results/robustness_raw.csv`):**
  - `agent=td, train_seed=42, condition=variant_slip_shift, ep_idx=39, eval_seed=14239, total_reward=-8.2, steps=6, success=False, hit_hazard=True, coins_collected=1`
- **Derived Child Env Seed:** `1386206982` (starts at `S=(0, 0)`, `slip_prob=0.25`).
- **Animated Rollout:** [`report/figures/failure_td_slip_shift.gif`](../report/figures/failure_td_slip_shift.gif)

| Step | From `(r, c)` | Coin Mask | Intended Action | Intended Cell | Actual Cell | Slipped? | Step Reward | Cumulative Return |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `(0, 0)` | `000` | `DOWN` | `(1, 0)` | `(1, 0)` | No | `-0.2` | `-0.20` |
| `2` | `(1, 0)` | `000` | `DOWN` | `(2, 0)` | `(2, 0)` | No | `-0.2` | `-0.40` |
| `3` | `(2, 0)` | `000` | `RIGHT` | `(2, 1)` | `(2, 1)` (`C2`) | No | `+2.8` | `+2.40` |
| `4` | `(2, 1)` | `010` | `DOWN` | `(3, 1)` | `(3, 1)` | No | `-0.2` | `+2.20` |
| `5` | `(3, 1)` | `010` | `RIGHT` | `(3, 2)` | `(3, 2)` | No | `-0.2` | `+2.00` |
| **`6`** | **`(3, 2)`** | **`010`** | **`RIGHT`** | **`(3, 3)`** | **`(2, 2)` (`H1`)** | **Yes (`UP`)** | **`-10.2`** | **`-8.20`** |

Whereas `ep_idx=20` fails in the final `(4, 4)` corridor after collecting all 3 coins, `ep_idx=39` demonstrates how deterministic pathing fails **mid-route** right beneath `H1=(2, 2)`: at `(3, 2, mask=010)`, the frozen `Q`-table holds `Q(3, 2, 010) = [-10.2, 12.2087, 11.8867, 11.5689]`, so `td` commands `RIGHT` (`12.2087`) toward `(3, 3)` and immediately suffers the `12.5%` perpendicular `UP` slip into `H1=(2, 2)` (`-10.2` terminal reward, `-8.20` total).

![Supplementary Case 2b: Q-Learning mid-route slip into H1=(2,2) on variant_slip_shift (seed 42, ep 39)](../report/figures/failure_td_slip_shift.png)

### Root-Cause Diagnosis & Mitigation
- **Root Cause:** Trained under `slip_prob = 0.0`, the frozen policy assumes exact deterministic transitions and therefore treats tight corridors directly adjacent to hazards — both `(3, 2)` directly below `H1=(2, 2)` and `(4, 4)` flanked by `H2=(3, 4)` and `H3=(5, 4)` — as zero-risk. Moreover, even from `(4, 5)`, `DOWN` has a 12.5% chance of slipping left into `(4, 4)`, whereas an agent trained with transition noise would value safer recovery actions or avoid hazard-adjacent paths whenever possible.
- **How to Mitigate (if retraining were allowed):** Train with **stochastic dynamics / action-noise domain randomization** (e.g., sampling $p_{\text{slip}} \in [0.0, 0.25]$ during training) or optimize a **risk-sensitive objective** (e.g., CVaR or worst-case/pessimistic Bellman backup) so policies maintain safety buffers away from hazards.

---

## Failure Case 3 — Frozen Reward Misspecification (`variant_reward_shift`)

- **CSV Records (`experiments/results/robustness_raw.csv`, `ep_idx=0`):**
  - `dp` (`seed=42, eval_seed=14200`): `steps=18, coins_collected=3, total_reward=7.00, success=True`
  - `td` (`seed=42, eval_seed=14200`): `steps=18, coins_collected=3, total_reward=7.00, success=True`
  - `pg` (`seed=101, eval_seed=20100`): `steps=18, coins_collected=2, total_reward=6.80, success=True`
  - `pg` (`seed=42, eval_seed=14200`): `steps=12, coins_collected=2, total_reward=8.00, success=True`
  - `pg` (`seed=303, eval_seed=40300`): `steps=10, coins_collected=2, total_reward=8.40, success=True`

### Quantitative Detour Loss Analysis

Under `variant_reward_shift`, `coin_reward` drops **15×** from `+3.0` to `+0.2` while `step_penalty = -0.2` stays unchanged. Collecting one coin now only breaks even if it adds **at most 1 extra step** (`+0.2 - 0.2 = 0.0`); any detour of 2+ steps strictly loses return:

- **Frozen `dp` & `td` (`seed=42`, 18 steps, 3 coins, `+7.00`):**
  - Route: `(0,0) -> (1,0) -> (2,0) -> (2,1)[C2] -> (3,1) -> (3,2) -> (3,3) -> (4,3)[C3] -> (3,3) -> (2,3) -> (1,3) -> (1,4) -> (0,4)[C1] -> (0,5) -> (1,5) -> (2,5) -> (3,5) -> (4,5) -> (5,5)[G]`.
  - After grabbing `C3=(4, 3)` at step 7, the direct exit to `G=(5, 5)` via `(4, 4) -> (4, 5) -> (5, 5)` is only **3 steps**. Instead, the frozen baseline policy executes an **11-step upward detour** to fetch `C1=(0, 4)` (`+8` extra steps = `-1.60` step penalty for `+0.20` coin reward = **`-1.40` net loss**).
- **Frozen `pg` (`seed=101`, 18 steps, 2 coins, `+6.80`):**
  - Route: `(0,0) -> (1,0) -> (2,0) -> (2,1)[C2] -> (2,0) -> (1,0) -> (0,0) -> (0,1) -> (0,2) -> (1,2) -> (1,3) -> (1,4) -> (0,4)[C1] -> (0,5) -> (1,5) -> (2,5) -> (3,5) -> (4,5) -> (5,5)[G]`.
  - Backtracks to `(0, 0)` and loops around the top-right solely for `C1`, spending 18 steps (`-3.60`) for 2 coins (`+0.40`) + goal (`+10.0`) = **`+6.80`** (`-1.60` below optimal).
- **Direct Reference Paths under `coin_reward = 0.2`:**
  - **Shortest 0-coin path (10 steps):** `(0,0) -> (0,1) -> (0,2) -> (1,2) -> (1,3) -> (1,4) -> (1,5) -> (2,5) -> (3,5) -> (4,5) -> (5,5)` yields `10.0 - 10 × 0.2 = +8.00`.
  - **Optimal 10-step on-path 2-coin route (`pg` `seed=303`):** `(0,0) -> (1,0) -> (2,0) -> (2,1)[C2] -> (3,1) -> (3,2) -> (3,3) -> (4,3)[C3] -> (4,4) -> (4,5) -> (5,5)[G]` collects `C2` and `C3` with **zero extra steps**, achieving `10.0 + 2 × 0.2 - 10 × 0.2 = +8.40`.

![Failure Case 3: Frozen coin detours vs. direct 10-step optimal path on variant_reward_shift](../report/figures/failure_case3_reward_detour.png)

### Root-Cause Diagnosis & Mitigation
- **Root Cause:** Standard model-free policies and scalar value functions (`Q(s, a)`, `V*(s)`, `theta(s, a)`) bake the training reward weights (`coin_reward = 3.0`) directly into fixed action preferences, leaving them unable to trade off coin bonuses against step costs when the reward function shifts at test time.
- **How to Mitigate (if retraining were allowed):** Learn **Successor Features** ($\psi^\pi(s, a)$ paired with Generalized Policy Improvement) or **reward-conditioned policies** $\pi(a \mid s, w_{\text{coin}})$, or perform fast **model-based replanning** when new reward weights are observed so the agent immediately drops the unprofitable `C1` detour.

---

## Reproducibility & Verification

Re-run all CSV parity checks, state/Q/$\theta$ inspections, and figure exports headless via:

```bash
MPLBACKEND=Agg python experiments/analyze_failure_cases.py
```

The script loads the frozen `.npz` checkpoints from `experiments/checkpoints/`, derives exact child seeds via `np.random.SeedSequence(eval_seed).spawn(2)`, and asserts exact equality on `steps`, `success`, `hit_hazard`, `coins_collected`, and `total_reward` against [`experiments/results/robustness_raw.csv`](../experiments/results/robustness_raw.csv) for all cited episodes.

---

## Viva / Presentation Q&A Prep

1. **Walk me step-by-step through your assigned failure case—what state was the agent in, what action did it pick, and why?**
   - *Case 1 (`variant_start_shift`, `eval_seed=14215`):* `td` and `pg` spawn at `s0 = 216 = (4, 3, mask=000)`, which was never visited during baseline training from `(0, 0)`, leaving `Q(216) = [15.0, 15.0, 15.0, 15.0]` and `theta[216] = [0.0, 0.0, 0.0, 0.0]`. Greedy tie-breaking picks `UP` -> `(3, 3, 000)`; `td` then loops back to `(4, 3, 100)` (`C3`) and hits `(5, 3, 100)` (`Q=[12.0755, 0.1219, 12.1852, 12.1452]`), repeatedly bumping `DOWN` into the bottom edge for 57 steps until timeout (`-9.00`), while `pg` reaches `(1, 4, 000)` and bumps `DOWN` into wall `(2, 4)` (`-12.00`). Meanwhile `dp` solves `s0=216` in 18 steps (`+15.40`).
   - *Case 2 (`variant_slip_shift`, `eval_seed=14220` & `eval_seed=14239`):* In `ep_idx=20`, `td` collects all 3 coins and reaches `(4, 5)` at step 20 (`+5.00`). On step 21 it intends `DOWN` into `G=(5, 5)` (`Q=9.80`) but slips left into `(4, 4)` (`+4.80`). On step 22 at `(4, 4, 111)` (`Q=[-10.0141, 9.502, -7.4942, 9.1898]`), it picks `RIGHT` back toward `(4, 5)` and slips perpendicularly `UP` into hazard `H2=(3, 4)` (`-10.2`, ending at `-5.40`). In `ep_idx=39`, `td` reaches `(3, 2, 010)` at step 5, selects `RIGHT` (`Q=12.2087`), and slips perpendicularly `UP` into `H1=(2, 2)` on step 6 (`-8.20`).
   - *Case 3 (`variant_reward_shift`, `eval_seed=14200` / `20100`):* Frozen `dp` and `td` still follow their 18-step baseline route, taking an 11-step detour after `C3=(4, 3)` up to `C1=(0, 4)` (`+8` steps = `-1.60` for `+0.20` reward = `-1.40` net loss, scoring `+7.00` vs. `+8.40` optimal 10-step 2-coin route), and `pg` seed 101 scores `+6.80` over 18 steps.
2. **If we were allowed to modify training (while keeping the test variant unseen), what technique would improve robustness against your failure mode?**
   - *Start shift:* Exploring starts / start-state domain randomization (and state generalization features).
   - *Slip shift:* Training under stochastic transition noise / action perturbations or risk-sensitive (e.g., CVaR) objectives.
   - *Reward shift:* Successor Features with Generalized Policy Improvement (SF+GPI) or reward-conditioned policies $\pi(a \mid s, w)$.
