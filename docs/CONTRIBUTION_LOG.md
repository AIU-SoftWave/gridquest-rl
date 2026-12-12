# Team Contribution Log

This log records each team member's concrete deliverables and verifiable GitHub evidence (merged PRs, code modules, test suites, experiment artifacts, figures, and report sections) for **AIE322 Project Section 5 (Team Contribution)**.

> **Rule:** Every teammate updates their row(s) after each merged PR. Use GitHub `@handles` only (no personal emails).

---

## Role Overview & Circular PR Review Ring

| Role | Member | Label | Primary Scope | Reviews PRs From |
| :--- | :--- | :--- | :--- | :--- |
| **1. Team Lead & Environment Architect** | `@AbooSalh` | `role:env` | Day-0 setup, 6×6 `GridQuestEnv`, exact $P(s',r\mid s,a)$, `BaseAgent`, MDP spec, Report §§1–2 & §7 | `@yomnaElmenawy` |
| **2. Dynamic Programming & Analytical Plots** | `@yomnaElmenawy` | `role:dp` | Value Iteration, `viz/plots.py`, Variant 1 diagnostics, Report §§3–4 (DP) | `@Abdullrahmanalkady-cmd` |
| **3. Temporal-Difference & Tuning** | `@Abdullrahmanalkady-cmd` | `role:td` | Q-Learning, hyperparameter sweep, Variant 2 Failure Case #1, Report §§3–4 (TD) | `@Mostafa-abozead` |
| **4. Policy Gradient & Stability** | `@Mostafa-abozead` | `role:pg` | Softmax REINFORCE w/ Baseline, variance ablation, Variant 3 Failure Case #2, Report §§3–4 (PG) | `@Omaral-Mukhtar` |
| **5. Evaluation, 2D Renderer & Robustness Lead** | `@Omaral-Mukhtar` | `role:eval-viz` | Matplotlib 2D renderer/GIFs, unified 5-seed × 100-ep baseline & bonus runner, Report §§5–6 & slides | `@AbooSalh` |

---

## Verified Contribution Evidence Log

| Date | Member | Issue / PR | Milestone | Task Summary | Concrete Evidence (Files / Artifacts) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| 2026-12-08 | `@AbooSalh` | Day-0 Bootstrap | Day 0 | Initialized governance, CI hygiene + Python CI, `CODEOWNERS`, MDP contract, milestones, 15 issues & Project V2 | `.github/`, `docs/architecture.md`, `CONTRIBUTING.md`, `pyproject.toml` |
| 2026-12-10 | `@AbooSalh` | `#1` (PR #16), `#2` (PR #17), `#3` (PR #18) | M1 | Implemented 6×6 `GridQuestEnv` & exact transition model (`#1`), shared `BaseAgent` ABC, seed utilities & `ExperimentConfig` (`#2`), formal MDP spec with Mermaid diagrams & optimal path proofs (`#3`), package READMEs, and beginner walkthrough docs | `src/gridquest/env/gridworld.py`, `src/gridquest/agents/base.py`, `docs/mdp_specification.md`, `docs/explanations/01-gridworld-mdp.md`, `docs/explanations/02-base-agent-and-seeding.md`, `tests/test_env.py`, `tests/test_base_agent.py` |
| 2026-12-10 | `@Omaral-Mukhtar` | `#4` | M1 | Implemented headless-safe 2D Matplotlib GridQuest renderer, trajectory rollout recorder, animated `.gif` exporter (`PillowWriter`), unit tests, and walkthrough doc | `src/gridquest/viz/renderer.py`, `src/gridquest/viz/__init__.py`, `tests/test_renderer.py`, `docs/explanations/04-matplotlib-renderer.md` |
| 2026-12-11 | `@yomnaElmenawy` | `#5` | M2 | Implemented synchronous Value Iteration agent on the exact transition model (Bellman residual convergence, one-hot policy extraction, `.npz` save/load), analytical plots (V heatmap with policy arrows, log-scale convergence, mean ± std learning curves, 95% t-CI robustness bars), unit tests (incl. spec ground-truth `V*(s0)` checks), walkthrough doc, and report Section 3.1 + DP hyperparameters | `src/gridquest/agents/value_iteration.py`, `src/gridquest/viz/plots.py`, `tests/test_value_iteration.py`, `tests/test_plots.py`, `docs/explanations/05-value-iteration.md`, `report/sections/03_04_algorithms_setup.md` |
| 2026-12-11 | `@Abdullrahmanalkady-cmd` | `#6` | M2 | Implemented pure-NumPy `QLearningAgent` (`BaseAgent`), baseline 5-seed hyperparameter sweep (`alpha` x `epsilon_decay`), unit tests, and walkthrough doc | `src/gridquest/agents/q_learning.py`, `src/gridquest/agents/__init__.py`, `experiments/sweep_td.py`, `experiments/sweep_td_results.csv`, `experiments/sweep_td_results.json`, `tests/test_q_learning.py`, `docs/explanations/06-q-learning.md` |
| 2026-12-11 | `@Mostafa-abozead` | `#7` | M2 | Implemented tabular Softmax REINFORCE with an optional baseline; added agent and ablation tests; ran the five-seed baseline ablation and saved its returns, aggregates, plot, and summary; wrote a beginner implementation guide | src/gridquest/agents/reinforce.py, tests/test_reinforce.py, experiments/ablation_pg.py, tests/test_ablation_pg.py, experiments/ablation_pg/raw_returns.csv, experiments/ablation_pg/aggregated_stats.csv, experiments/ablation_pg/learning_curves.png, experiments/ablation_pg/summary.json, docs/explanations/07-reinforce.md |
| 2026-12-12 | `@Omaral-Mukhtar` | `#8` | M3 | Implemented unified 5-seed × 100-episode held-out baseline training & frozen-policy evaluation runner (`gamma = 0.99`), exported 15 `.npz` checkpoints, raw/summary CSV/Markdown tables, training curves JSON, baseline PNG plots & seed-42 animated GIF demos, deterministic unit tests, and walkthrough doc | `src/gridquest/eval/evaluate.py`, `src/gridquest/eval/__init__.py`, `tests/test_eval.py`, `experiments/checkpoints/`, `experiments/results/`, `report/figures/`, `docs/explanations/08-baseline-evaluation.md` |
| _TBD_ | `@Omaral-Mukhtar` | `#9` | M3 | _Pending PR merge_ | _Links to merged PRs and robustness experiment outputs_ |
| _TBD_ | `@yomnaElmenawy`, `@Abdullrahmanalkady-cmd`, `@Mostafa-abozead` | `#10` | M3 | _Pending PR merge_ | _Failure case traces & diagnostic write-ups_ |
| 2026-12-12 | `@AbooSalh` | `#11` | M4 | Drafted Report §§1–2: research objective, game description, formal MDP state/action/transition/reward/termination design, assumptions, labeled figures/tables, hand-verified optimal baseline reference, and environment pseudocode; generated publication-ready board and state-transition figures | `report/sections/01_02_objective_mdp.md`, `report/figures/fig1_gridworld_map.png`, `report/figures/fig2_state_transition.png`, `report/figures/fig2_state_transition.dot` |
| 2026-12-12 | `@yomnaElmenawy` (with prior §3.2/§4.3 by `@Abdullrahmanalkady-cmd`) | `#12` | M4 | Completed Report §§3–4: wrote §3.3 REINFORCE (softmax policy, Monte Carlo return, online baseline, entropy-annealed update, baseline ablation Table 3, verified per-seed greedy results), module map and REINFORCE checkpoint description in §4.1, tuning-seed disclosure in §4.2, unified hyperparameter & method-difference Table 5 in §4.4; aligned reward notation with §2 and fixed PDF-breaking `\mathbb{1}`. §3.1 (DP) by `@yomnaElmenawy` in `#5`; §3.2 and §4.3 (TD) by `@Abdullrahmanalkady-cmd` in `#6` | `report/sections/03_04_algorithms_setup.md` |
| _TBD_ | All 5 Members | `#13`–`#15` | M4 | _Pending PR merge_ | _Report PDF, figures, slides & Q&A notes_ |
