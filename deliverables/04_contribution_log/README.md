# Deliverable 4 — Verified Team Contribution Log

This folder contains the complete, GitHub-verified team contribution audit ([`CONTRIBUTION_LOG.md`](CONTRIBUTION_LOG.md)) covering all **21 merged Pull Requests (`#16`–`#36`)** across Milestones **M1–M4** for **AIE322 — Reinforcement Learning**. All teammates are identified strictly by GitHub `@handle` (zero personal emails, student IDs, or PII).

## Team Roster & Circular PR Review Ring

| Role | GitHub Handle | Primary Scope | Reviews PRs From |
| :--- | :--- | :--- | :--- |
| **1. Team Lead & Env Architect** | `@AbooSalh` | 6×6 `GridQuestEnv`, exact $P(s',r\mid s,a)$, `BaseAgent`, MDP spec, Failure Cases 1–3, Report §§1–2, §7 & PDF build | `@yomnaElmenawy` |
| **2. DP & Analytical Plots** | `@yomnaElmenawy` | Synchronous Value Iteration, `viz/plots.py`, QA fixes, Report §§3–4 (DP, PG, Setup) | `@Abdullrahmanalkady-cmd` |
| **3. TD Control & Tuning** | `@Abdullrahmanalkady-cmd` | Optimistic Q-Learning, 12-config TD sweep, Case 2b slip analysis, Report §§3.2 & 4.3 | `@Mostafa-abozead` |
| **4. Policy Gradient & Stability** | `@Mostafa-abozead` | Tabular Softmax REINFORCE w/ online baseline, 5-seed baseline ablation & PG tests | `@Omaral-Mukhtar` |
| **5. Eval, Renderer & Bonus Lead** | `@Omaral-Mukhtar` | Matplotlib 2D renderer/GIFs, 5-seed baseline & 6,000-ep bonus robustness runner, Report §§5–6, Slides & Viva prep | `@AbooSalh` |

## Milestone & Merged PR Summary (`#16`–`#36`)

| Milestone | Scope | Merged PRs |
| :---: | :--- | :--- |
| **Day 0 & M1** | Governance, 6×6 `GridQuestEnv`, `BaseAgent` contract, MDP spec, 2D Matplotlib renderer/GIF exporter | `#16`, `#17`, `#18`, `#19`, `#25` |
| **M2** | Value Iteration (`dp`), Q-Learning (`td`) + sweep, Softmax REINFORCE (`pg`) + ablation, analytical plots & QA | `#20`, `#22`, `#24`, `#26` |
| **M3** | Unified 5-seed × 100-ep baseline suite, 6,000-ep zero-retraining bonus benchmark & verified failure cases (1, 2, 2b, 3) | `#30`, `#31`, `#32`, `#33` |
| **M4** | Report Sections 1–7, compiled 34-page PDF report, 10-slide presentation deck, offline GIF guide & viva Q&A prep | `#21`, `#23`, `#27`, `#28`, `#29`, `#34`, `#35`, `#36` |

## Per-Member PR Count Breakdown

- `@AbooSalh`: **7** merged PRs (`#16`, `#17`, `#18`, `#25`, `#27`, `#32`, `#35`)
- `@Omaral-Mukhtar`: **5** merged PRs (`#19`, `#30`, `#31`, `#34`, `#36`)
- `@yomnaElmenawy`: **4** merged PRs (`#24`, `#26`, `#28`, `#29`)
- `@Abdullrahmanalkady-cmd`: **4** merged PRs (`#20`, `#21`, `#23`, `#33`)
- `@Mostafa-abozead`: **1** merged PR (`#22`) + peer reviewer for `@Omaral-Mukhtar` across M1–M4

See [`CONTRIBUTION_LOG.md`](CONTRIBUTION_LOG.md) for the full chronological PR-to-file evidence table.
