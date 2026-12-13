# Frozen-Policy Robustness Benchmark Summary (`gamma = 0.99`)

Each baseline-trained agent was evaluated across **5 seeds × 100 held-out episodes** (**500 episodes/agent/condition**, **6,000 total episodes**, `greedy=True`). Confidence intervals are 95% Student-t CIs over per-seed means (`ddof=1`). All **60** programmatic freeze-guard assertions passed (zero retraining, zero fine-tuning, zero re-planning).

| Condition | Agent | Seeds | Eps/Seed | Eval Eps | Mean Return ± 95% CI | Δ Return | Success Rate ± 95% CI | Δ Success (pp) | Hazard Rate | Coins | Steps | Rank (Ret / Suc) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | `dp` | 5 | 100 | 500 | 15.40 ± 0.00 | +0.00 | 100.0% ± 0.0% | +0.0 | 0.0% | 3.00 | 18.00 | #1 / #1 |
| `baseline` | `td` | 5 | 100 | 500 | 15.40 ± 0.00 | +0.00 | 100.0% ± 0.0% | +0.0 | 0.0% | 3.00 | 18.00 | #1 / #1 |
| `baseline` | `pg` | 5 | 100 | 500 | 13.44 ± 0.75 | +0.00 | 100.0% ± 0.0% | +0.0 | 0.0% | 2.00 | 12.80 | #3 / #1 |
| `variant_start_shift` | `dp` | 5 | 100 | 500 | 15.58 ± 0.01 | +0.18 | 100.0% ± 0.0% | +0.0 | 0.0% | 3.00 | 17.10 | #1 / #1 |
| `variant_start_shift` | `td` | 5 | 100 | 500 | -4.83 ± 1.53 | -20.23 | 21.2% ± 5.6% | -78.8 | 3.4% | 1.04 | 48.63 | #3 / #3 |
| `variant_start_shift` | `pg` | 5 | 100 | 500 | -2.84 ± 4.07 | -16.28 | 35.0% ± 16.8% | -65.0 | 3.8% | 0.74 | 40.93 | #2 / #2 |
| `variant_slip_shift` | `dp` | 5 | 100 | 500 | 0.03 ± 1.55 | -15.37 | 35.8% ± 7.0% | -64.2 | 64.2% | 2.08 | 16.84 | #2 / #2 |
| `variant_slip_shift` | `td` | 5 | 100 | 500 | -1.56 ± 1.81 | -16.96 | 31.0% ± 6.4% | -69.0 | 60.2% | 1.86 | 21.09 | #3 / #3 |
| `variant_slip_shift` | `pg` | 5 | 100 | 500 | 2.49 ± 1.82 | -10.95 | 54.2% ± 12.3% | -45.8 | 43.2% | 1.70 | 18.51 | #1 / #1 |
| `variant_reward_shift` | `dp` | 5 | 100 | 500 | 7.00 ± 0.00 | -8.40 | 100.0% ± 0.0% | +0.0 | 0.0% | 3.00 | 18.00 | #2 / #1 |
| `variant_reward_shift` | `td` | 5 | 100 | 500 | 7.00 ± 0.00 | -8.40 | 100.0% ± 0.0% | +0.0 | 0.0% | 3.00 | 18.00 | #2 / #1 |
| `variant_reward_shift` | `pg` | 5 | 100 | 500 | 7.84 ± 0.75 | -5.60 | 100.0% ± 0.0% | +0.0 | 0.0% | 2.00 | 12.80 | #1 / #1 |

## Method Rankings by Condition

- **`baseline`** — Return: #1 `dp` (15.40), #1 `td` (15.40), #3 `pg` (13.44) | Success: #1 `dp` (100.0%), #1 `pg` (100.0%), #1 `td` (100.0%)
- **`variant_start_shift`** — Return: #1 `dp` (15.58), #2 `pg` (-2.84), #3 `td` (-4.83) | Success: #1 `dp` (100.0%), #2 `pg` (35.0%), #3 `td` (21.2%)
- **`variant_slip_shift`** — Return: #1 `pg` (2.49), #2 `dp` (0.03), #3 `td` (-1.56) | Success: #1 `pg` (54.2%), #2 `dp` (35.8%), #3 `td` (31.0%)
- **`variant_reward_shift`** — Return: #1 `pg` (7.84), #2 `dp` (7.00), #2 `td` (7.00) | Success: #1 `dp` (100.0%), #1 `pg` (100.0%), #1 `td` (100.0%)

**Rank Shift Detected:** Return rankings changed relative to `baseline` on `variant_start_shift`, `variant_slip_shift`, `variant_reward_shift`.
