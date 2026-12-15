# GridQuest-RL — 10-Slide Team Presentation Outline & Speaker Script

**Target Duration:** 9 minutes (fits the 8–10 minute window; ~1.5–2.25 minutes per teammate)  
**Exported Widescreen Deck (16:9 PDF):** [`GridQuest_RL_Presentation.pdf`](GridQuest_RL_Presentation.pdf)  
**Reproducible Deck Builder:** [`build_presentation.py`](build_presentation.py)  
**Defense Rehearsal Sheet:** [`viva_qa_cheatsheet.md`](viva_qa_cheatsheet.md)  
**Team Roster (GitHub `@handles`):** `@AbooSalh`, `@yomnaElmenawy`, `@Abdullrahmanalkady-cmd`, `@Mostafa-abozead`, `@Omaral-Mukhtar`

> **Slide Discipline:** Every slide keeps **on-slide bullet text strictly $\le 25$ words** so the audience reads the plots and live GIFs instead of walls of text. Full mathematical formulas, exact metrics, and narration live in each slide's **Speaker Notes**.

---

## Speaker Rotation & Pacing Summary

| Slides | Speaker | Role | Target Time | Core Message |
| :---: | :--- | :--- | :---: | :--- |
| 1–2 | `@AbooSalh` | Env Architect & Team Lead | 1.75 min | Project goal, 6×6 board, Markov bitmask MDP ($\gamma = 0.99$) |
| 3 | `@yomnaElmenawy` | DP & Analytical Plots | 1.00 min | Exact Value Iteration oracle ($V^* = 13.570462$, `20` sweeps, `0.018 s`) |
| 4 | `@Abdullrahmanalkady-cmd` | TD Control & Tuning | 1.00 min | Optimistic Q-Learning reaching `15.40 ± 0.00` in `5,000` episodes |
| 5 | `@Mostafa-abozead` | Policy Gradient & Stability | 1.00 min | Softmax REINFORCE w/ state-value baseline (`13.44 ± 0.61`, `2`-coin) |
| 6–7 | `@Omaral-Mukhtar` | Evaluation, Renderer & Bonus | 2.25 min | Held-out baseline + live GIFs; `6,000`-episode bonus rank flips |
| 8 | `@yomnaElmenawy` & `@Abdullrahmanalkady-cmd` | Failure Diagnostics | 1.00 min | Case 1 unvisited starts (`s=216`) + Case 2/2b slip hazards |
| 9 | `@Mostafa-abozead` | Failure Diagnostics | 0.50 min | Case 3 reward-shift `C1` detour (`+7.00` vs. `+8.40`) & mitigations |
| 10 | `@AbooSalh` | Wrap-Up & Q&A | 0.50 min | Tabular explosion ($2.62 \times 10^9$), takeaways, 5-member recap |
| **Total** | **All 5 Members** | — | **9.00 min** | Leaves full 15 minutes for live Q&A & individual viva |

---

## Slide 1 — Title, Team Roster & Project Objective
- **Speaker:** `@AbooSalh` (~0.75 min)
- **Slide Title:** `GridQuest-RL: Comparing DP, TD, and Policy Gradient on a Multi-Coin Gridworld`

#### On-Slide Bullets
- Compare DP, TD, and PG on one $\gamma=0.99$ MDP.
- Zero-retraining frozen benchmark: `3` shifts, `6,000` episodes.
- `@AbooSalh`, `@yomnaElmenawy`, `@Abdullrahmanalkady-cmd`, `@Mostafa-abozead`, `@Omaral-Mukhtar`.

#### Speaker Notes
- Welcome the panel to **GridQuest-RL**, our AIE322 Reinforcement Learning project built completely from scratch in pure NumPy and Matplotlib.
- Introduce all five team members by role: environment & MDP architecture (`@AbooSalh`), Dynamic Programming & plots (`@yomnaElmenawy`), Temporal-Difference control & tuning (`@Abdullrahmanalkady-cmd`), Policy Gradient & stability (`@Mostafa-abozead`), and evaluation, 2D renderer, and robustness (`@Omaral-Mukhtar`).
- Frame the core research question: when we remove neural-network and representation confounds by placing DP, TD, and PG on the exact same tabular $\gamma = 0.99$ MDP, how closely do model-free agents match the exact DP optimum—and what happens when we freeze them and change one environment rule at test time?

---

## Slide 2 — 6×6 GridQuest-RL Map, MDP Tuple & Bitmask State Encoding
- **Speaker:** `@AbooSalh` (~1.00 min)
- **Visuals:** `../03_final_report/figures/fig1_gridworld_map.png`, `../03_final_report/figures/fig2_state_transition.png`

#### On-Slide Bullets
- MDP $(\mathcal{S},\mathcal{A},P,R,\gamma=0.99)$, `4` actions, max `60` steps.
- State `((r*6+c)<<3)|mask`: `288` encoded, `216` active.
- `3`-bit coin mask ($2^3=8$) preserves Markov rewards.

#### Speaker Notes
- Walk across **Figure 1** (`fig1_gridworld_map.png`): start $S=(0,0)$ top-left, goal $G=(5,5)$ bottom-right, `5` walls `#`, `3` terminal hazards `H1=(2,2)`, `H2=(3,4)`, `H3=(5,4)`, and `3` one-time coins `C1=(0,4)`, `C2=(2,1)`, `C3=(4,3)`. That leaves `27` walkable non-terminal cells.
- Explain why the `3`-bit coin mask is mandatory: without tracking collected coins in the state, entering a coin cell would depend on visit history and violate the Markov property. Encoding `((r * 6 + c) << 3) | mask` gives `36 × 8 = 288` total indices (`216` active non-terminal, `32` terminal, `40` wall).
- Explain rewards: `-0.2` per step, `+3.0` first coin pickup, `+10.0` goal, `-10.0` hazard (additive, so entering `G` yields `+9.8` and hitting `H` yields `-10.2`).
- Point to **Figure 2** (`fig2_state_transition.png`): both `step()` and `get_transition_model()` delegate to `_resolve_deterministic_move()`, guaranteeing zero simulator–model drift. Under `variant_slip_shift` (`slip_prob = 0.25`), moving right across `(4,4)` risks a `12.5%` slip UP into `H2` and `12.5%` DOWN into `H3`.

---

## Slide 3 — Dynamic Programming (Value Iteration)
- **Speaker:** `@yomnaElmenawy` (~1.00 min)
- **Visuals:** `../03_final_report/figures/fig_dp_bellman_residuals.png`, `../03_final_report/figures/fig_dp_value_heatmap_mask0.png`

#### On-Slide Bullets
- Synchronous Bellman optimality backups over `216` states.
- Converges in `20` sweeps ($\theta=10^{-8}$, `0.018s`).
- Exact $V^*_{0.99}(s_0)=13.570462$ (`18`-step `3`-coin path, `+15.40`).

#### Speaker Notes
- Value Iteration reads the exact transition table `env.get_transition_model()`—no sampled episodes or exploration needed—and serves as our ground-truth upper bound.
- Explain the synchronous Bellman backup: $V_{k+1}(s) = \max_a \sum_i p_i [r_i + \gamma(1-d_i) V_k(s'_i)]$, where $(1-d_i)$ zeros bootstrapping on true terminal states (`G` or `H`).
- Point to **Figure 4** (`fig_dp_bellman_residuals.png`): residuals drop geometrically and reach exact `0.0 < 1e-8` at sweep `20` in `0.018 s` (seed-independent).
- Point to **Figure 5** (`fig_dp_value_heatmap_mask0.png`): at $\gamma = 0.99$, greedy arrows from `(0,0)` sweep `C2 -> C3 -> C1 -> G` in `18` steps (`R_total = 15.40`, $V^*_{0.99}(s_0) = 13.570462$). Crucially, at $\gamma = 0.95$, discounting flips the optimum to the `10`-step `2`-coin path ($V^*_{0.95} = 9.610218$)—which is why all three agents share $\gamma = 0.99$.

---

## Slide 4 — Temporal-Difference (Tabular Q-Learning)
- **Speaker:** `@Abdullrahmanalkady-cmd` (~1.00 min)
- **Visuals:** Compact hyperparameter & TD-update callout card (rendered in deck)

#### On-Slide Bullets
- Off-policy TD(0) with optimistic $Q_0=15.0$ initialization.
- $\epsilon$-greedy `1.0→0.05` (decay `0.9985`), $\alpha=0.20$, `5,000` eps.
- All `5` seeds hit `15.40±0.00` (`18` steps, `3.253s`).

#### Speaker Notes
- Q-Learning learns $Q^*(s, a)$ directly from sampled transitions without reading $P(s', r \mid s, a)$: $Q(s, a) \leftarrow Q(s, a) + \alpha [r + \gamma(1-\mathbf{1}_{\text{term}})\max_{a'} Q(s', a') - Q(s, a)]$.
- Highlight two critical design choices:
  1. True termination (`G` or `H`) zeros bootstrapping, whereas `max_steps = 60` truncation still bootstraps.
  2. Optimistic initialization ($Q_0 = 15.0$) encourages systematic exploration so the agent discovers the extra `8`-step detour to `C1=(0,4)` instead of settling on the `10`-step `2`-coin local optimum (`14.00`).
- Mention the baseline-only `12`-configuration grid sweep (`experiments/sweep_td.py` over $\alpha \in \{0.10, 0.20, 0.30, 0.50\}$ and $\lambda_\epsilon \in \{0.9985, 0.9990, 0.9995\}$): every config reached `15.40 ± 0.00`, and `alpha = 0.20, epsilon_decay = 0.9985` ranked `#1` with the highest late-training return (`13.77`) and low TD error (`0.0057`) in `3.253 ± 0.122 s` per seed.

---

## Slide 5 — Policy Gradient (Tabular Softmax REINFORCE w/ Baseline)
- **Speaker:** `@Mostafa-abozead` (~1.00 min)
- **Visuals:** Baseline-ablation summary card (`With baseline` vs. `Without baseline`, Table 3)

#### On-Slide Bullets
- Tabular softmax $\pi_\theta(a|s)$ with online baseline $b(s)$.
- Entropy `0.03→0.001`, `10,000` eps (`10.446s/seed`).
- `100%` success via `2`-coin routes (`13.44±0.61`, `12.8` steps).

#### Speaker Notes
- Softmax REINFORCE directly parameterizes a `(288, 4)` logit table $\theta$ (clipped to `[-20, 20]`) and updates once per episode using full Monte Carlo returns $G_t = \sum_k \gamma^k r_{t+k+1}$ with exact $\gamma^t$ weighting.
- Variance reduction is essential: subtracting a per-state exponential moving-average baseline $b(s)$ (`alpha_b = 0.10`, updated online toward $G_t$) leaves the gradient unbiased while preventing policy collapse. In our `5`-seed ablation (`experiments/ablation_pg.py`), removing $b(s)$ caused `3/5` seeds to collapse into `60`-step timeout loops (`-0.43 ± 11.78` vs. `13.40 ± 0.56` with baseline).
- Entropy regularization (`0.03 -> 0.001` linearly) sustains early exploration, yet once entropy fades, high-variance Monte Carlo updates lock onto `2`-coin routes (`seed 303`: `14.00` in `10` steps; `seeds 42, 202, 404`: `13.60` in `12` steps; `seed 101`: `12.40` in `18` steps; mean `13.44 ± 0.61` in `10.446 ± 4.602 s`).

---

## Slide 6 — Baseline Evaluation Results & Live Animated GIF Demos
- **Speaker:** `@Omaral-Mukhtar` (~1.00 min)
- **Visuals:** `../03_final_report/figures/fig_learning_curves.png` + Baseline comparison table + Live GIF demos (`./demo_dp_baseline.gif`, `./demo_td_baseline.gif`, `./demo_pg_baseline.gif`)

#### On-Slide Bullets
- Frozen greedy eval: `5` seeds × `100` episodes ($\gamma=0.99$).
- `dp` (`0.018s`) & `td` (`3.253s`): `15.40`; `pg` (`10.446s`): `13.44`.
- **Live GIFs:** Seed `42` (`eval_seed=14200`).

#### Compact Baseline Table (`experiments/results/baseline_summary.csv`, $\gamma = 0.99$)

| Agent | Budget | Reward (Seed Mean ± Std) | Success | Coins / Steps | Train Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `dp` | `20` sweeps | `15.40 ± 0.00` | `100.0%` | `3.00 / 18.00` | `0.018 ± 0.000` |
| `td` | `5,000` eps | `15.40 ± 0.00` | `100.0%` | `3.00 / 18.00` | `3.253 ± 0.122` |
| `pg` | `10,000` eps | `13.44 ± 0.61` | `100.0%` | `2.00 / 12.80` | `10.446 ± 4.602` |

#### Speaker Notes
- Explain our strict evaluation hygiene (`src/gridquest/eval/evaluate.py`): we train only on `baseline` across `TRAIN_SEEDS = [42, 101, 202, 303, 404]`, serialize `15` frozen `.npz` checkpoints, and roll out `100` disjoint held-out greedy episodes per seed via `make_eval_seed(train_seed, ep_idx)` with independent `SeedSequence.spawn(2)` streams for env and agent RNGs.
- Walk through **Figure 3** (`fig_learning_curves.png`) and the table: DP is `~185×` faster than TD (`0.018 s` vs. `3.253 s`) and `~595×` faster than PG (`10.446 s`); TD beats PG in half the episodes (`5,000` vs. `10,000`) and `3.2×` less time while matching DP's exact `15.40` optimum.
- **Play Live Offline GIFs (15 sec):** Switch to the local viewer showing `demo_dp_baseline.gif` (`18` steps, `+15.40`), `demo_td_baseline.gif` (`18` steps, `+15.40`), and `demo_pg_baseline.gif` (`12` steps, `+13.60`, skipping `C1`). Note how coins vanish on pickup via the bitmask renderer (`src/gridquest/viz/renderer.py`).

---

## Slide 7 — 5-Pt Bonus: Zero-Retraining Robustness & Ranking Shifts
- **Speaker:** `@Omaral-Mukhtar` (~1.25 min)
- **Visuals:** `../03_final_report/figures/fig_robustness_return_ci.png`, `../03_final_report/figures/fig_robustness_success_ci.png`, `../03_final_report/figures/fig_robustness_delta_heatmap.png`

#### On-Slide Bullets
- `6,000` frozen episodes, `60/60` freeze guards passed.
- Rankings invert on every single-factor shift.
- `dp` wins start (`15.58`); `pg` wins slip (`2.49`), reward (`7.84`).

#### Speaker Notes
- Introduce the zero-retraining robustness benchmark (`src/gridquest/eval/robustness.py`): zero calls to `train()`, validated single-factor shifts (`validate_single_factor_variants()`), and `60/60` `np.array_equal` policy-immutability checks across `3 agents × 5 seeds × 4 conditions × 100 episodes = 6,000` episodes.
- Walk through the three rank inversions in **Figures 6–8**:
  1. **`variant_start_shift` (`dp > pg > td`):** DP retains `100.0%` success and rises to `15.58 ± 0.01` (`Δ = +0.18`) because Bellman backups cover all `216` active states, while fixed-start `td` (`21.2%`, `-4.83 ± 1.53`) and `pg` (`35.0%`, `-2.84 ± 4.07`) collapse into timeout loops.
  2. **`variant_slip_shift` (`pg > dp > td`):** Under `25%` perpendicular slip, `pg` flips `#3 → #1` (`2.49 ± 1.82`, `54.2% ± 12.3%` success vs. DP `0.03 ± 1.55` / `35.8%` and TD `-1.56 ± 1.81` / `31.0%`) because its shorter `2`-coin route spends fewer steps near hazards.
  3. **`variant_reward_shift` (`pg > dp = td`):** Cutting `coin_reward` to `+0.2` flips `pg` to `#1` again (`7.84 ± 0.75` vs. `7.00 ± 0.00` for DP/TD) since DP and TD still execute the now-unprofitable `C1` detour.
- Key takeaway: `dp` has the highest grand mean (`9.50` across all 4 conditions; `7.54` across 3 shifts vs. `5.23`/`2.50` for `pg` and `4.00`/`0.21` for `td`), while `pg` suffers the smallest drops under unmodeled dynamics and reward shifts.

---

## Slide 8 — Failure Cases 1 & 2: Unvisited Starts & Stochastic Slips
- **Speaker:** `@yomnaElmenawy` (Case 1, ~0.50 min) & `@Abdullrahmanalkady-cmd` (Case 2 & 2b, ~0.50 min)
- **Visuals:** `./failure_case1_start_shift.gif` (live GIF), `./failure_case2_slip_hazard.gif` (live GIF), `../03_final_report/figures/failure_td_slip_shift.png` & `./failure_td_slip_shift.gif`

#### On-Slide Bullets
- **Case 1 (`14215`):** `s=216` traps `td` (`-9.0`), `pg` (`-12.0`); `dp` `+15.4`.
- **Case 2 (`14220`):** `td` slips `(4,5)→(4,4)→H2` (`-5.40`).
- **Case 2b (`14239`):** `td` slips `(3,2)→H1` (`-8.20`).

#### Speaker Notes
- **`@yomnaElmenawy` (Case 1 — `variant_start_shift`, `seed=42`, `ep_idx=15`, `eval_seed=14215`):**
  - Spawning on `C3=(4,3)` with `coin_mask=000` (`state_id = 216`) hits a state never visited during baseline training from `(0,0)`. Both `Q(216) = [15, 15, 15, 15]` and `theta[216] = [0, 0, 0, 0]` are untouched.
  - Greedy tie-breaking moves `UP`: `td` loops to `(5,3,100)` and bumps `DOWN` into the bottom edge `57` times (`-9.00`), `pg` bumps `DOWN` into wall `(2,4)` `56` times (`-12.00`), while `dp` collects all 3 coins and exits in `18` steps (`+15.40`). Play `failure_case1_start_shift.gif`.
- **`@Abdullrahmanalkady-cmd` (Case 2 & Supplementary Case 2b — `variant_slip_shift`, `td`, `seed=42`):**
  - In **Case 2 (`ep_idx=20`, `eval_seed=14220`)**, `td` collects all 3 coins and reaches `(4,5)` at step `20` (`+5.00`). Intending `DOWN` into `G` slips `LEFT` into bottleneck `(4,4)`, where `RIGHT` slips `UP` into `H2=(3,4)` on step `22` (`-5.40`). Play `failure_case2_slip_hazard.gif`.
  - In **Supplementary Case 2b (`ep_idx=39`, `eval_seed=14239`, `failure_td_slip_shift.png/.gif`)**, deterministic pathing fails even earlier: at `(3,2,010)` right beneath `H1=(2,2)` (`Q = [-10.2, 12.2087, 11.8867, 11.5689]`), commanding `RIGHT` slips `UP` into `H1` on step `6` (`-8.20`).

---

## Slide 9 — Failure Case 3: Reward-Shift Coin Detour & Mitigations
- **Speaker:** `@Mostafa-abozead` (~0.50 min)
- **Visuals:** `../03_final_report/figures/failure_case3_reward_detour.png`

#### On-Slide Bullets
- `coin_reward=+0.2` turns `C1` detour into `-1.40` loss.
- `dp`/`td` (`+7.00`), `pg-101` (`+6.80`) lose to `pg-303` (`+8.40`).
- **Mitigations:** exploring starts, slip noise, SF+GPI.

#### Speaker Notes
- Point to **Figure 10** (`failure_case3_reward_detour.png`): once `coin_reward` drops `15×` from `+3.0` to `+0.2`, a coin breaks even only if it adds $\le 1$ extra step (`+0.2 - 0.2 = 0.0`).
- After grabbing `C3=(4,3)` at step `7`, frozen `dp` and `td` (`seed 42`, `eval_seed=14200`) still execute an `11`-step detour (`+8` extra steps = `-1.60`) to grab `C1=(0,4)` for `+0.20`, scoring `+7.00` (`-1.40` below optimal). `pg` seed `101` (`eval_seed=20100`) backtracks for `18` steps (`+6.80`), whereas `pg` seed `303` (`eval_seed=40300`) takes the optimal `10`-step on-path `2`-coin route (`+8.40`).
- Summarize retraining mitigations across all three failure modes:
  - *Start shift:* Exploring starts / start-state domain randomization + feature generalization.
  - *Slip shift:* Action-slip domain randomization during training or CVaR / pessimistic Bellman backups.
  - *Reward shift:* Successor Features with Generalized Policy Improvement (SF+GPI) or reward-conditioned policies $\pi(a \mid s, w_{\text{coin}})$.

---

## Slide 10 — Limitations, Key Takeaways, Team Contributions & Q&A
- **Speaker:** `@AbooSalh` (~0.50 min)
- **Visuals:** Compact 5-member contribution recap table + Q&A prompt

#### On-Slide Bullets
- Tabular scaling $H{\cdot}W{\cdot}2^K \to 2.62{\times}10^9$ (`50×50`, `20` coins).
- DP leads coverage (`9.50`); PG leads slip & reward.
- `19+` PRs across `5` teammates — **Questions?**

#### Speaker Notes
- Highlight our key theoretical limitation: storing a bitmask table scales as $H \cdot W \cdot 2^K$. Moving from `6×6` with `3` coins (`288` states) to `50×50` with `20` coins explodes to `2,621,440,000` states (`20.97 GB` just for `float64` $V$, `83.89 GB` for $Q$), motivating neural function approximation (DQN / PPO) and Actor-Critic (A2C / GAE) next.
- Reiterate the core scientific takeaway: **coverage vs. exposure**—model-based DP leads overall (`9.50` grand mean, `100%` start-shift generalization), optimistic TD matches DP model-free on baseline (`15.40`), and PG's shorter routes unexpectedly win slip and reward shifts.
- Briefly thank all five contributors (`@AbooSalh`, `@yomnaElmenawy`, `@Abdullrahmanalkady-cmd`, `@Mostafa-abozead`, `@Omaral-Mukhtar` — `19` merged PRs `#16–#34` plus `#14` and `#15`, `163` passing unit tests) and invite the examiners' questions.

---

## Appendix — Offline GIF Demo Playback Guide (Zero Wi-Fi Required)

All six animated `.gif` demos are pre-rendered and committed under `report/figures/`. No Python execution or internet access is required during the presentation.

### Complete GIF Inventory (`report/figures/`)

| File (relative to `02_visualization_demo/`) | Slide | Resolution | Frames | Frame Delay (FPS) | Loop Length | Size | Story Shown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `./demo_dp_baseline.gif` | 6 | `544×578` | `19` | `250 ms` (`4 fps`) | `4.75 s` | `141 KB` | DP seed `42` optimal `18`-step, `3`-coin rollout (`+15.40`) |
| `./demo_td_baseline.gif` | 6 | `544×578` | `19` | `250 ms` (`4 fps`) | `4.75 s` | `140 KB` | TD seed `42` optimal `18`-step, `3`-coin rollout (`+15.40`) |
| `./demo_pg_baseline.gif` | 6 | `544×578` | `13` | `250 ms` (`4 fps`) | `3.25 s` | `102 KB` | PG seed `42` `12`-step, `2`-coin rollout (`+13.60`, skips `C1`) |
| `./failure_case1_start_shift.gif` | 8 | `1098×576` | `61` | `200 ms` (`5 fps`) | `12.20 s` | `414 KB` | Case 1 (`eval_seed=14215`): DP `+15.40` vs. TD `-9.00` timeout |
| `./failure_case2_slip_hazard.gif` | 8 | `640×680` | `23` | `250 ms` (`4 fps`) | `5.75 s` | `199 KB` | Case 2 (`eval_seed=14220`): TD slip `(4,5)→(4,4)→H2` (`-5.40`) |
| `./failure_td_slip_shift.gif` | 8 | `640×680` | `7` | `250 ms` (`4 fps`) | `1.75 s` | `79 KB` | Case 2b (`eval_seed=14239`): TD mid-route slip `(3,2)→H1` (`-8.20`) |

### Offline Playback Commands (Run from Repository Root)

- **Option 1 — Zero-dependency offline browser gallery (recommended, works on Linux / macOS / Windows):**
  Open `report/figures/demo_dp_baseline.gif`, `demo_td_baseline.gif`, `demo_pg_baseline.gif`, `failure_case1_start_shift.gif`, and `failure_case2_slip_hazard.gif` in separate tabs of Chrome/Firefox/Edge before entering the room (`file://` URLs require zero Wi-Fi).
  ```bash
  # Linux (opens all baseline + failure GIFs in local browser tabs)
  xdg-open report/figures/demo_dp_baseline.gif \
           report/figures/demo_td_baseline.gif \
           report/figures/demo_pg_baseline.gif \
           report/figures/failure_case1_start_shift.gif \
           report/figures/failure_case2_slip_hazard.gif
  ```
- **Option 2 — Local lightweight media player (Linux/macOS):**
  ```bash
  mpv --loop=inf report/figures/demo_dp_baseline.gif
  mpv --loop=inf report/figures/failure_case1_start_shift.gif
  mpv --loop=inf report/figures/failure_case2_slip_hazard.gif
  ```
- **Option 3 — Emergency fallback inside `GridQuest_RL_Presentation.pdf`:**
  Slides 6 and 8 of [`GridQuest_RL_Presentation.pdf`](GridQuest_RL_Presentation.pdf) embed crisp **3-frame storyboard strips (Start → Midpoint → Outcome)** extracted directly from these GIFs, so even if a projector blocks tab switching, the trajectories remain fully legible in the static PDF.

### Pre-Presentation Rehearsal Checklist (10 Minutes Before Defense)

1. Open `report/presentation/GridQuest_RL_Presentation.pdf` in full-screen presentation mode (`16:9` widescreen).
2. Pre-open the 3 baseline GIFs and 2 failure GIFs in offline browser tabs (Alt+Tab ready for Slides 6 and 8).
3. Run one timed 9-minute dry run enforcing speaker handoffs at `1:45` (Slide 3), `2:45` (Slide 4), `3:45` (Slide 5), `4:45` (Slide 6), `7:00` (Slide 8), and `8:30` (Slide 10).
4. Keep `report/presentation/viva_qa_cheatsheet.md` and `report/GridQuest_RL_Final_Report.pdf` open on one backup laptop for exact number lookups during Q&A.
