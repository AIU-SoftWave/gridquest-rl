# Deliverable 2 — Game Visualization, Animated Demos & Team Presentation

This self-contained folder packages all **6 offline animated `.gif` rollouts**, the **10-slide widescreen presentation deck**, the **speaker script & 15-minute viva Q&A cheat sheet**, and the core Matplotlib visualization modules (`renderer.py`, `plots.py`).

## Contents

| File | Description |
| :--- | :--- |
| [`GridQuest_RL_Presentation.pdf`](GridQuest_RL_Presentation.pdf) | 10-slide 16:9 widescreen presentation deck (embedded analytical PNGs + multi-frame GIF storyboards) |
| [`slides_outline.md`](slides_outline.md) | 9-minute team presentation script (`<= 25` on-slide bullet words/slide), speaker rotation & offline GIF playback guide |
| [`viva_qa_cheatsheet.md`](viva_qa_cheatsheet.md) | 20-question 15-minute oral defense rehearsal sheet (5 whole-project + 15 role-specific 3-bullet answers) |
| [`build_presentation.py`](build_presentation.py) | Reproducible headless script that compiles `GridQuest_RL_Presentation.pdf` from repo figures & fonts |
| [`demo_dp_baseline.gif`](demo_dp_baseline.gif) | Value Iteration (`dp`, seed `42`, `eval_seed=14200`) — 18 steps, 3 coins, `+15.40` |
| [`demo_td_baseline.gif`](demo_td_baseline.gif) | Q-Learning (`td`, seed `42`, `eval_seed=14200`) — 18 steps, 3 coins, `+15.40` |
| [`demo_pg_baseline.gif`](demo_pg_baseline.gif) | Softmax REINFORCE (`pg`, seed `42`, `eval_seed=14200`) — 12 steps, 2 coins, `+13.60` |
| [`failure_case1_start_shift.gif`](failure_case1_start_shift.gif) | Case 1 (`variant_start_shift`, `eval_seed=14215`, `s=216`): DP `+15.40` vs. TD `-9.00` timeout |
| [`failure_case2_slip_hazard.gif`](failure_case2_slip_hazard.gif) | Case 2 (`variant_slip_shift`, `eval_seed=14220`): TD slips `(4,5) → (4,4) → H2=(3,4)` (`-5.40`) |
| [`failure_td_slip_shift.gif`](failure_td_slip_shift.gif) | Case 2b (`variant_slip_shift`, `eval_seed=14239`): TD mid-route slip `(3,2) → H1=(2,2)` (`-8.20`) |
| [`renderer.py`](renderer.py) | Pure-Matplotlib headless 2D GridQuest renderer (`render_frame`, `rollout_trajectory`, `record_episode_gif`) |
| [`plots.py`](plots.py) | Analytical plotting suite (value heatmaps, log Bellman residuals, learning curves, 95% t-CI bars & delta heatmap) |

## Offline Playback Instructions (Zero Wi-Fi Required)

1. **Launch the Presentation Deck:** Open [`GridQuest_RL_Presentation.pdf`](GridQuest_RL_Presentation.pdf) in any PDF viewer in full-screen presentation mode (`16:9` widescreen).
2. **View the Animated GIF Demos:** Open any `.gif` directly in a local web browser tab (Chrome/Firefox/Edge) or lightweight media player:
   ```bash
   # Linux (opens GIFs in default local viewer / browser)
   xdg-open demo_dp_baseline.gif demo_td_baseline.gif demo_pg_baseline.gif
   xdg-open failure_case1_start_shift.gif failure_case2_slip_hazard.gif failure_td_slip_shift.gif
   ```
3. **Regenerate Any Demo Animation from a Frozen Checkpoint:** With `gridquest-rl` installed (see [`../01_source_code/README.md`](../01_source_code/README.md)), run from the repository root:
   ```bash
   MPLBACKEND=Agg python -c '
   from pathlib import Path
   from gridquest.agents import ValueIterationAgent
   from gridquest.env import ENV_PRESETS, GridQuestEnv
   from gridquest.viz import record_episode_gif

   agent = ValueIterationAgent()
   agent.load("experiments/checkpoints/dp_seed42.npz")
   env = GridQuestEnv(ENV_PRESETS["baseline"])
   record_episode_gif(env, agent, Path("demo_custom.gif"), seed=14200, greedy=True, fps=4, title="DP Baseline")
   '
   ```
