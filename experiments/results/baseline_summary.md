# Baseline Held-Out Evaluation Summary (`gamma = 0.99`)

All policies were trained exclusively on `ENV_PRESETS["baseline"]` across **5 seeds**, frozen, and evaluated on **100 held-out episodes per seed** (**500 episodes per agent**, `greedy=True`). Standard deviations use sample std (`ddof=1`).

| Agent | Gamma | Budget | Eval Eps | Reward (Seed Mean ± Std) | Reward (All-Ep Mean ± Std) | Success Rate (Seed Mean ± Std) | Hazard Rate | Coins (Mean) | Steps (Mean) | Train Time (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `value_iteration` | 0.99 | 20 sweeps (theta=1e-08) | 500 | 15.40 ± 0.00 | 15.40 ± 0.00 | 100.0% ± 0.0% | 0.0% | 3.00 | 18.00 | 0.016 ± 0.000 |
| `q_learning` | 0.99 | 5,000 episodes | 500 | 15.40 ± 0.00 | 15.40 ± 0.00 | 100.0% ± 0.0% | 0.0% | 3.00 | 18.00 | 3.171 ± 0.045 |
| `reinforce` | 0.99 | 10,000 episodes | 500 | 13.44 ± 0.61 | 13.44 ± 0.54 | 100.0% ± 0.0% | 0.0% | 2.00 | 12.80 | 9.896 ± 4.426 |
