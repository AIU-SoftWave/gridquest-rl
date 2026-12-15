# GridQuest-RL

[![CI Hygiene](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-hygiene.yml/badge.svg)](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-hygiene.yml)
[![Python CI](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-python.yml/badge.svg)](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-python.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**GridQuest-RL** is a custom 2D Reinforcement Learning benchmark built from scratch in pure NumPy and Matplotlib for **AIE322 — Reinforcement Learning** at Alamein International University (AIU). It models a 6×6 Treasure-Hunt Gridworld (`216` active non-terminal states, $\gamma = 0.99$) with fixed obstacles, terminal hazards, collectible coins, and a goal tile, then compares three foundational RL families—**Dynamic Programming (Value Iteration)**, **Temporal-Difference (Q-Learning)**, and **Policy Gradient (Tabular Softmax REINFORCE with Baseline)**—across both the deterministic baseline and **three held-out zero-retraining robustness shifts** (`6,000` frozen-policy episodes, `60/60` freeze-guard checks passed).

> **Deliverables:** [Source Code](src/gridquest/) · [Final Report PDF](report/GridQuest_RL_Final_Report.pdf) ([Markdown](report/GridQuest_RL_Final_Report.md)) · [Animated GIF Demos](report/figures/) · [Verified Contribution Log](docs/CONTRIBUTION_LOG.md)

---

## Headline Results (`gamma = 0.99`, 5 Seeds × 100 Held-Out Episodes)

All policies are trained **solely** on `baseline` (`TRAIN_SEEDS = [42, 101, 202, 303, 404]`), frozen into `.npz` checkpoints, and evaluated greedily without retraining (`experiments/results/baseline_summary.csv`, `experiments/results/robustness_summary.csv`).

| Condition | Agent | Mean Return ± 95% CI | Success Rate ± 95% CI | Hazard Rate | Mean Steps | Rank (Return) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`S=(0,0)`, `slip=0.0`, `coin=3.0`) | `dp` | `15.40 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `18.00` | `#1` |
| | `td` | `15.40 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `18.00` | `#1` |
| | `pg` | `13.44 ± 0.75` | `100.0% ± 0.0%` | `0.0%` | `12.80` | `#3` |
| **Start Shift** (`random_valid` over 27 cells) | `dp` | **`15.58 ± 0.01`** | **`100.0% ± 0.0%`** | `0.0%` | `17.10` | **`#1`** |
| | `td` | `−4.83 ± 1.53` | `21.2% ± 5.6%` | `3.4%` | `48.63` | `#3` |
| | `pg` | `−2.84 ± 4.07` | `35.0% ± 16.8%` | `3.8%` | `40.93` | `#2` |
| **Slip Shift** (`slip_prob = 0.25`) | `dp` | `0.03 ± 1.55` | `35.8% ± 7.0%` | `64.2%` | `16.84` | `#2` |
| | `td` | `−1.56 ± 1.81` | `31.0% ± 6.4%` | `60.2%` | `21.09` | `#3` |
| | `pg` | **`2.49 ± 1.82`** | **`54.2% ± 12.3%`** | `43.2%` | `18.51` | **`#1`** |
| **Reward Shift** (`coin_reward = 0.2`) | `dp` | `7.00 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `18.00` | `#2` |
| | `td` | `7.00 ± 0.00` | `100.0% ± 0.0%` | `0.0%` | `18.00` | `#2` |
| | `pg` | **`7.84 ± 0.75`** | **`100.0% ± 0.0%`** | `0.0%` | `12.80` | **`#1`** |

### Baseline Held-Out Policy Demos (Seed 42, `eval_seed = 14200`)

| Value Iteration (`dp`) — 18 steps, `+15.40` | Q-Learning (`td`) — 18 steps, `+15.40` | Softmax REINFORCE (`pg`) — 12 steps, `+13.60` |
| :---: | :---: | :---: |
| ![DP Baseline Demo](report/figures/demo_dp_baseline.gif) | ![TD Baseline Demo](report/figures/demo_td_baseline.gif) | ![PG Baseline Demo](report/figures/demo_pg_baseline.gif) |

---

## Project Architecture & MDP Overview

```text
  Col:  0   1   2   3   4   5
Row 0: [S] [.] [.] [#] [C1][.]
Row 1: [.] [#] [.] [.] [.] [.]
Row 2: [.] [C2][H1][.] [#] [.]
Row 3: [.] [.] [.] [.] [H2][.]
Row 4: [#] [.] [#] [C3][.] [.]
Row 5: [.] [.] [.] [.] [H3][G]
```

* **Exact Finite State Space:** `(row, col, coin_mask)` with 27 walkable non-terminal cells and 3 collectible coins ($2^3 = 8$ bitmasks) $\implies$ **216 active non-terminal states** (`288` encoded indices; exact Value Iteration converges in `20` sweeps / `0.018 s`).
* **Agents (From Scratch, Pure NumPy):**
  1. **Value Iteration** (`src/gridquest/agents/value_iteration.py`)
  2. **Q-Learning** (`src/gridquest/agents/q_learning.py`)
  3. **Tabular Softmax REINFORCE with Baseline** (`src/gridquest/agents/reinforce.py`)

See [docs/architecture.md](docs/architecture.md) and [docs/mdp_specification.md](docs/mdp_specification.md) for the complete MDP contract, `BaseAgent` interface, and optimal path proof.

---

## Repository Structure

```text
gridquest-rl/
├── .github/                  # CI workflows, PR/Issue templates, CODEOWNERS
├── docs/
│   ├── architecture.md       # Locked MDP, BaseAgent, and robustness contract
│   ├── mdp_specification.md  # Formal MDP specification & analytical optimal proofs
│   ├── failure_cases.md      # Verified failure-case trajectory traces (#10)
│   └── CONTRIBUTION_LOG.md   # Verifiable team contribution log (PRs #16–#34)
├── src/gridquest/
│   ├── env/                  # 6x6 GridQuestEnv & exact transition model
│   ├── agents/               # BaseAgent, Value Iteration, Q-Learning, REINFORCE
│   ├── viz/                  # Matplotlib 2D renderer/GIFs & analytical plots
│   └── eval/                 # Baseline & 3-variant frozen-policy robustness runner
├── tests/                    # pytest unit & integration tests
├── experiments/              # Reproducible configs, sweeps, ablations, checkpoints & CSV/JSON logs
└── report/                   # Final report (MD + PDF), build script, vendored fonts & figures
```

---

## Quickstart & Reproduction Commands

```bash
# 1. Create virtual environment and install package + dev dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"

# 2. Run linter and full test suite
ruff check .
MPLBACKEND=Agg pytest -v

# 3. Reproduce baseline evaluation (exports checkpoints, CSVs, plots & GIFs)
MPLBACKEND=Agg python -m gridquest.eval.evaluate

# 4. Reproduce 6,000-episode frozen-policy robustness benchmark
MPLBACKEND=Agg python -m gridquest.eval.robustness

# 5. Reproduce failure-case CSV parity checks & visualizations
MPLBACKEND=Agg python experiments/analyze_failure_cases.py

# 6. Rebuild the Final Team Report PDF (requires Node.js/npm + uv; auto-installs mathjax-full into /tmp/gridquest-mathjax on first run)
uvx --with weasyprint --with markdown python3 report/build_report.py
```

---

## Team Roster & Responsibilities

| Role | Owner | Label | Primary Ownership |
| :--- | :--- | :--- | :--- |
| **1. Team Lead & Environment Architect** | `@AbooSalh` | `role:env` | 6×6 Gridworld, exact $P(s',r\mid s,a)$, `BaseAgent`, MDP spec, Report §§1–2, §7 & PDF compilation |
| **2. Dynamic Programming & Analytical Plots** | `@yomnaElmenawy` | `role:dp` | Value Iteration, value/policy heatmaps & convergence plots, Report §§3–4 (DP, PG, Setup) |
| **3. Temporal-Difference & Tuning** | `@Abdullrahmanalkady-cmd` | `role:td` | Q-Learning, hyperparameter sweep, Variant 2 Case 2b slip analysis, Report §§3–4 (TD) |
| **4. Policy Gradient & Stability** | `@Mostafa-abozead` | `role:pg` | Softmax REINFORCE w/ Baseline, variance ablation, PG tests & walkthrough |
| **5. Evaluation, 2D Renderer & Robustness Lead** | `@Omaral-Mukhtar` | `role:eval-viz` | Matplotlib 2D renderer/GIFs, unified 5-seed × 100-ep baseline & bonus benchmark, Report §§5–6 & slides |

---

## Workflow & Contributing

All changes follow issue-first Pull Requests, Conventional Commits, circular peer review, and automated hygiene checks. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a branch.
