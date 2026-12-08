# GridQuest-RL

[![CI Hygiene](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-hygiene.yml/badge.svg)](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-hygiene.yml)
[![Python CI](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-python.yml/badge.svg)](https://github.com/aiu-softwave/gridquest-rl/actions/workflows/ci-python.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**GridQuest-RL** is a custom 2D Reinforcement Learning benchmark built from scratch in pure NumPy and Matplotlib. It models a 6×6 Treasure-Hunt Gridworld with fixed obstacles, terminal hazards, collectible coins, and a goal tile, then compares three foundational RL families—**Dynamic Programming (Value Iteration)**, **Temporal-Difference (Q-Learning)**, and **Policy Gradient (Tabular Softmax REINFORCE with Baseline)**—under both baseline conditions and **three held-out zero-retraining robustness shifts**.

> **Status:** Day-0 repository rails initialized. Core environment, algorithms, visualization, robustness evaluation, and report deliverables arrive progressively via tracked Milestone PRs.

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

* **Exact Finite State Space:** `(row, col, coin_mask)` with 28 walkable non-terminal cells and 3 collectible coins ($2^3 = 8$ bitmasks) $\implies$ **224 non-terminal states** (exact Value Iteration converges in `< 0.05 s`).
* **Agents (From Scratch, Pure NumPy):**
  1. **Value Iteration** (Dynamic Programming)
  2. **Q-Learning** (Temporal-Difference Control)
  3. **Tabular Softmax REINFORCE with Baseline** (Policy Gradient)
* **Held-Out Robustness Protocol:** Policies trained across **5 independent seeds** on the deterministic baseline are **frozen** (zero retraining/re-planning) and evaluated for **100 episodes per seed per condition** across:
  1. `baseline` — fixed start `(0, 0)`, `0%` slip, coin reward `+3.0`
  2. `variant_start_shift` — uniform random valid non-terminal starting states
  3. `variant_slip_shift` — `25%` perpendicular action slip dynamics
  4. `variant_reward_shift` — reduced coin reward (`+3.0 → +0.2`)

See [docs/architecture.md](docs/architecture.md) for the complete MDP contract, `BaseAgent` interface, and evaluation schema.

---

## Repository Structure

```text
gridquest-rl/
├── .github/                  # CI workflows, PR/Issue templates, CODEOWNERS
├── docs/
│   ├── architecture.md       # Locked MDP, BaseAgent, and robustness contract
│   └── CONTRIBUTION_LOG.md   # Verifiable team contribution log (PR evidence)
├── src/gridquest/
│   ├── env/                  # 6x6 GridQuestEnv & exact transition model
│   ├── agents/               # BaseAgent, Value Iteration, Q-Learning, REINFORCE
│   ├── viz/                  # Matplotlib 2D renderer/GIFs & analytical plots
│   └── eval/                 # Baseline & 3-variant frozen-policy robustness runner
├── tests/                    # pytest unit & integration tests
├── experiments/              # Reproducible configs, sweeps, seeds & raw CSV/JSON logs
└── report/                   # Final report sections, figures & presentation assets
```

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"

# Run linter and tests
ruff check .
pytest
```

---

## Team Roster & Responsibilities

| Role | Owner | Label | Primary Ownership |
| :--- | :--- | :--- | :--- |
| **1. Team Lead & Environment Architect** | `@AbooSalh` | `role:env` | 6×6 Gridworld, exact $P(s',r\mid s,a)$, `BaseAgent`, MDP spec, Report §§1–2 & §7 compilation |
| **2. Dynamic Programming & Analytical Plots** | `@yomnaElmenawy` | `role:dp` | Value Iteration, value/policy heatmaps & convergence plots, Variant 1 diagnostics, Report §§3–4 (DP) |
| **3. Temporal-Difference & Tuning** | `@Abdullrahmanalkady-cmd` | `role:td` | Q-Learning, hyperparameter sweep, Variant 2 (Slip) Failure Case #1, Report §§3–4 (TD) |
| **4. Policy Gradient & Stability** | `@Mostafa-abozead` | `role:pg` | Softmax REINFORCE w/ Baseline, variance ablation, Variant 3 (Reward) Failure Case #2, Report §§3–4 (PG) |
| **5. Evaluation, 2D Renderer & Robustness Lead** | `@Omaral-Mukhtar` | `role:eval-viz` | Matplotlib 2D renderer/GIFs, unified 5-seed × 100-ep baseline & bonus benchmark, Report §§5–6 & slides |

---

## Workflow & Contributing

All changes follow issue-first Pull Requests, Conventional Commits, circular peer review, and automated hygiene checks. Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening your first branch.
