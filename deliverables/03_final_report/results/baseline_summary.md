# Baseline Held-Out Evaluation Summary (`gamma = 0.99`)

All policies were trained exclusively on `ENV_PRESETS["baseline"]` across **5 seeds**, frozen, and evaluated on **100 held-out episodes per seed** (**500 episodes per agent**, `greedy=True`). Standard deviations use sample std (`ddof=1`).

| Agent | Gamma | Budget | Seeds | Eps/Seed | Eval Eps | Reward (Seed Mean ± Std) | Reward (All-Ep Mean ± Std) | Success Rate (Seed Mean ± Std) | Hazard Rate | Coins (Mean) | Steps (Mean) | Train Time (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dp` | 0.99 | 20 sweeps (theta=1e-08) | 5 | 100 | 500 | 15.40 ± 0.00 | 15.40 ± 0.00 | 100.0% ± 0.0% | 0.0% | 3.00 | 18.00 | 0.018 ± 0.000 |
| `td` | 0.99 | 5,000 episodes | 5 | 100 | 500 | 15.40 ± 0.00 | 15.40 ± 0.00 | 100.0% ± 0.0% | 0.0% | 3.00 | 18.00 | 3.253 ± 0.122 |
| `pg` | 0.99 | 10,000 episodes | 5 | 100 | 500 | 13.44 ± 0.61 | 13.44 ± 0.54 | 100.0% ± 0.0% | 0.0% | 2.00 | 12.80 | 10.446 ± 4.602 |
