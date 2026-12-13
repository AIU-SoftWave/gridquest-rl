# Failure Case Analysis Across Distribution Shifts (Issue #10)

This document diagnoses concrete failure trajectories produced when **baseline-trained, frozen policies** (`greedy=True`, zero retraining or fine-tuning) are deployed into out-of-distribution `GridQuestEnv` shift variants (`experiments/results/robustness_summary.csv`).

---

## 1. Failure Case #1 ? Q-Learning (TD) under Variant 2 (`variant_slip_shift`)

- **Author:** `@Abdullrahmanalkady-cmd` (`role:td`)
- **Algorithm & Checkpoint:** Tabular Q-Learning (`experiments/checkpoints/td_seed42.npz`, trained on `baseline` with $\gamma = 0.99$, $\alpha = 0.20$, $\epsilon_{\text{decay}} = 0.9985$, $Q_0 = 15.0$, `5,000` episodes)
- **Evaluation Condition:** `variant_slip_shift` (`slip_prob = 0.25`, `start_mode = "fixed"`, `coin_reward = 3.0`)
- **Reproducible Rollout Seed:** `seed = 14208` (`train_seed = 42`, `greedy = True`)
- **Terminal Outcome:** **Hazard Termination** at `(2, 2)` on **Step 11** (`total_reward = -6.20`, `coins_collected = 2/3`, `success = False`, `hit_hazard = True`)

### 1.1 Aggregate Robustness Degradation (`baseline` vs. `variant_slip_shift`)

Across the 500-episode benchmark (`5 seeds x 100 episodes` in `experiments/results/robustness_summary.csv`), introducing a `25%` perpendicular slip probability causes severe degradation for the deterministic-trained TD policy:

| Condition | Mean Return ? 95% CI | Success Rate ? 95% CI | Hazard Rate | Mean Coins | Mean Steps |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (`slip_prob = 0.00`) | `15.40 ? 0.00` | `100.0% ? 0.0%` | `0.0%` | `3.00` | `18.00` |
| `variant_slip_shift` (`slip_prob = 0.25`) | `-1.56 ? 1.81` | `31.0% ? 6.4%` | `60.2%` | `1.86` | `21.09` |
| **Shift Delta ($\Delta$)** | **`-16.96`** | **`-69.0 pp`** | **`+60.2 pp`** | **`-1.14`** | **`+3.09`** |

### 1.2 Trajectory Visualizations

- **Terminal Hazard Trajectory (Static PNG):** `report/figures/failure_td_slip_shift.png`
- **Step-by-Step Rollout Animation (GIF):** `report/figures/failure_td_slip_shift.gif`

![TD Failure Case under Variant 2 Slip Shift](../report/figures/failure_td_slip_shift.png)

### 1.3 Step-by-Step Failure Trace (`seed = 14208`)

| Step | From | Action | Intended | Actual | Slipped? | Step Reward | Cumulative Return | Coins Held |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `(0, 0)` | `DOWN` | `(1, 0)` | `(1, 0)` | No | `-0.20` | `-0.20` | 0 |
| 2 | `(1, 0)` | `DOWN` | `(2, 0)` | `(2, 0)` | No | `-0.20` | `-0.40` | 0 |
| 3 | `(2, 0)` | `RIGHT` | `(2, 1)` | `(2, 1)` | No | `+2.80` | `+2.40` | 1 (`C2`) |
| 4 | `(2, 1)` | `DOWN` | `(3, 1)` | `(3, 1)` | No | `-0.20` | `+2.20` | 1 |
| 5 | `(3, 1)` | `RIGHT` | `(3, 2)` | `(3, 2)` | No | `-0.20` | `+2.00` | 1 |
| 6 | `(3, 2)` | `RIGHT` | `(3, 3)` | `(3, 2)` | **Yes** (wall bounce) | `-0.20` | `+1.80` | 1 |
| 7 | `(3, 2)` | `RIGHT` | `(3, 3)` | `(3, 3)` | No | `-0.20` | `+1.60` | 1 |
| 8 | `(3, 3)` | `DOWN` | `(4, 3)` | `(4, 3)` | No | `+2.80` | `+4.40` | 2 (`C2, C3`) |
| 9 | `(4, 3)` | `UP` | `(3, 3)` | `(3, 3)` | No | `-0.20` | `+4.20` | 2 |
| 10 | `(3, 3)` | `UP` | `(2, 3)` | `(3, 2)` | **Yes** (lateral slip) | `-0.20` | `+4.00` | 2 |
| 11 | `(3, 2)` | `RIGHT` | `(3, 3)` | `(2, 2)` | **Yes** (**Hazard**) | **`-10.20`** | **`-6.20`** | 2 |

### 1.4 Root-Cause Diagnosis

1. **Zero Safety Buffer Around Hazards Under Deterministic Training:** During `baseline` training (`slip_prob = 0.0`), the Bellman target $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ only backs up the deterministic next cell. Consequently, Q-Learning assigns high value to hugging tight corridors immediately adjacent to hazard tiles (such as `(3, 2)` directly below hazard `(2, 2)`) because stepping `RIGHT` from `(3, 2)` never transitions into `(2, 2)` during training.
2. **Compounding Perpendicular Slip Into Fatal States:** Under `variant_slip_shift`, every action has a `25%` chance of slipping perpendicularly (`12.5%` each perpendicular direction). On Step 10, intending `UP` from `(3, 3)` toward `C1=(0, 4)` slips left onto `(3, 2)`. Because `(3, 2)` lies on the deterministic optimal corridor, the frozen `Q`-table immediately commands `RIGHT` on Step 11?exposing the agent to a `12.5%` upward slip straight into hazard `(2, 2)` (`-10.0` penalty + `-0.2` step cost).
3. **Lack of Closed-Loop Uncertainty Awareness in Frozen Greedy Policies:** Because `select_action(..., greedy=True)` is fixed after training, the agent cannot widen its path around hazards or abandon the risky detour to `C1` when transition stochasticity increases.

### 1.5 Mitigation Strategies

- **Domain Randomization During Training:** Train Q-Learning across a mixture of `slip_prob` values (e.g., $p_{\text{slip}} \in [0.0, 0.25]$) so Bellman backups naturally penalize states adjacent to hazards by their expected slip-induced failure probability.
- **Risk-Sensitive / Safety-Margin Shaping:** Add a small proximity penalty or optimize a Conditional Value-at-Risk (CVaR) / pessimistic Bellman target so the learned policy routes one tile away from hazards whenever an alternative safe corridor exists.

---

## 2. Failure Case #2 ? Value Iteration (DP) under Variant 1 (`variant_start_shift`)

> **Owner:** `@yomnaElmenawy` (`role:dp`) ? *To be added in DP diagnostic PR.*

---

## 3. Failure Case #3 ? Softmax REINFORCE (PG) under Variant 3 (`variant_reward_shift`)

> **Owner:** `@Mostafa-abozead` (`role:pg`) ? *To be added in PG diagnostic PR.*
