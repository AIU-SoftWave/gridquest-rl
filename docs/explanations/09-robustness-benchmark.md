# 09 — Zero-Retraining Frozen-Policy Robustness Benchmark (Complete Code & RL Guide)

> **Who is this for?** Anyone — even if you have **never studied Reinforcement Learning, statistics, or distribution shift before**. This guide walks through [`src/gridquest/eval/robustness.py`](../../src/gridquest/eval/robustness.py) in plain English so you can understand why we freeze trained policies, why we change only one rule at a time, how the freeze guard works, what 95% Student-$t$ confidence intervals mean, and why the method rankings flipped under unseen shifts.

---

## 1. Big Picture: What Is "Zero-Retraining Distribution Shift"?

Imagine teaching three drivers to navigate a dry, familiar neighborhood starting from their own driveway (`baseline`). Now, **without giving them any extra driving lessons**, you drop them into three surprise tests:
1. **`variant_start_shift` (Unseen Starting Locations):** Drop them on a random street corner (`start_mode = "random_valid"`, uniform over all 27 walkable cells) instead of their usual driveway `(0, 0)`.
2. **`variant_slip_shift` (Icy Roads):** Make the floor slippery (`slip_prob = 0.25`) so 25% of the time a move slides 90° left or right instead of going straight.
3. **`variant_reward_shift` (Shrinking Coin Values):** Cut every coin's bonus 15× from `+3.0` down to `+0.2` (`coin_reward = 0.2`), making long detours unprofitable.

### Why Change Only One Factor at a Time?
If we changed the starting cell, added ice, *and* lowered coin values all at once, we would never know **which** change caused a policy to fail. `validate_single_factor_variants()` programmatically compares every `EnvConfig` field against `baseline` and raises a `ValueError` unless each variant changes **exactly one** field—and writes that exact field diff to `experiments/results/variant_configs.json`.

```mermaid
flowchart LR
    Ckpts["15 Frozen Baseline Checkpoints<br/>(dp, td, pg x 5 seeds)"] --> Guard["Programmatic Freeze Guard<br/>before_policy == after_policy<br/>(60 checks, zero train() calls)"]
    Guard --> Suite["4 Single-Factor Conditions<br/>100 paired eps/seed = 6,000 eps"]
    Suite --> Bundle["Reproducibility Bundle<br/>JSON + CSV + MD + 3 PNG Figures"]
```

---

## 2. How the Programmatic Freeze Guard Proves Zero Retraining

A common mistake in RL robustness experiments is accidentally calling `agent.train(variant_env)`—especially for Dynamic Programming, where re-running Value Iteration on a shifted transition model would quietly "re-plan" instead of testing transfer!

`src/gridquest/eval/robustness.py` prevents that in two independent ways:
1. **No `train()` calls exist anywhere in `robustness.py`:** Every agent is instantiated empty (`spec.agent_cls()`) and populated strictly from the pre-saved baseline `.npz` checkpoint via `agent.load(ckpt_path)`.
2. **Explicit Runtime Freeze Guard (`evaluate_with_freeze_guard`):**
   ```python
   before_policy = agent.get_policy().copy()
   validate_policy(before_policy)
   records = evaluate_frozen_agent(...)
   after_policy = agent.get_policy()
   if not np.array_equal(before_policy, after_policy):
       raise RuntimeError("Freeze guard violated: policy matrix changed during evaluation.")
   ```
   Using an explicit `if not ...: raise RuntimeError(...)` (rather than `assert`) guarantees the check still executes even if Python is launched with optimizations (`python -O`). Across 3 agents × 5 seeds × 4 conditions, all **60** freeze-guard checks run and pass.

---

## 3. What a 95% Student-$t$ Confidence Interval Across 5 Seeds Tells Us (`compute_ci95`)

For each `(agent, condition)`, we first average the 100 held-out episodes inside each training seed to obtain 5 independent seed-level means $\{x_1, x_2, x_3, x_4, x_5\}$, then compute:

$$\text{CI}_{95\%} = \bar{x} \pm t_{0.975,\, n-1} \cdot \frac{s}{\sqrt{n}}, \qquad s = \text{std}(x, \text{ddof}=1)$$

### Plain-English Explanation
- **Why Student's $t$ instead of a normal $1.96$?** With only $n = 5$ training seeds ($df = 4$), sample standard deviation $s$ has extra estimation uncertainty, so Student's $t$ uses a wider, more honest critical value ($t_{0.975, 4} \approx 2.776$ instead of $1.96$).
- **Why handle zero variance explicitly?** On deterministic `baseline` (and `variant_reward_shift`), DP and TD produce the exact same return on all 5 seeds (`[15.40, 15.40, 15.40, 15.40, 15.40]`), so $s = 0.0$. Calling `scipy.stats.t.interval` directly with `scale=0` can produce `NaN`. `compute_ci95()` checks `if arr.size < 2 or std == 0.0:` and returns `ci95_halfwidth = 0.0` cleanly.
- **Performance Delta ($\Delta$) and Rank Columns:** For each variant $v$, we compute $\Delta_v = \bar{x}_v - \bar{x}_{\text{baseline}}$ for both return and success rate, and assign competition ranks (`rank_by_return`, `rank_by_success`, with `1 = best`) within each condition so rank reversals stand out immediately.

---

## 4. What Happened Across the 6,000 Frozen-Policy Episodes?

| Condition | `dp` (Value Iteration) | `td` (Q-Learning) | `pg` (REINFORCE) | Winner (Return) |
| :--- | :---: | :---: | :---: | :---: |
| **`baseline`** | `15.40 ± 0.00` (100.0%) | `15.40 ± 0.00` (100.0%) | `13.44 ± 0.75` (100.0%) | `#1 dp`, `#1 td` |
| **`variant_start_shift`** | **`15.58 ± 0.01` (100.0%)** | `-4.83 ± 1.53` (21.2%) | `-2.84 ± 4.07` (35.0%) | **`#1 dp`** |
| **`variant_slip_shift`** | `0.03 ± 1.55` (35.8%) | `-1.56 ± 1.81` (31.0%) | **`2.49 ± 1.82` (54.2%)** | **`#1 pg`** |
| **`variant_reward_shift`** | `7.00 ± 0.00` (100.0%) | `7.00 ± 0.00` (100.0%) | **`7.84 ± 0.75` (100.0%)** | **`#1 pg`** |

**Every single shifted variant triggered a real rank shift relative to `baseline`!**
- **Start Shift (`variant_start_shift`):** `dp` plans over all `216` non-terminal states globally, so spawning anywhere on the board actually slightly *raises* its mean return (`+0.18`, `100.0%` success). Meanwhile, `td` (`21.2%` success, `-20.23` return) and `pg` (`35.0%` success, `-16.28` return) only experienced trajectories starting from `(0, 0)` during training—so when dropped on rarely visited tiles they frequently loop until the 60-step timeout.
- **Slip Shift (`variant_slip_shift`):** All three agents suffer heavy hazard collisions (`43%–64%`), especially around the `(4, 4)` corridor flanked by `H2=(3, 4)` and `H3=(5, 4)`. Surprisingly, **`pg` jumps from `#3` to `#1`** (`+2.49`, `54.2%` success vs. `dp` `+0.03` / `35.8%` and `td` `-1.56` / `31.0%`) because its shorter 2-coin route (`~12.8` baseline steps vs. `18.0` for DP/TD) exposes it to fewer slip steps near hazards!
- **Reward Shift (`variant_reward_shift`):** All three keep `100.0%` success, but **`pg` again flips from `#3` to `#1`** (`7.84 ± 0.75` vs. `7.00 ± 0.00` for DP/TD). Frozen DP and TD still take the 8-step detour to `C1=(0, 4)` (`-1.60` step penalties for only `+0.20` coin reward = `-1.40` net loss), whereas `pg` already skipped `C1`.

---

## 5. Viva / Presentation Q&A Prep

### Q1. How did you verify that no agent retrained, fine-tuned, or re-planned on any held-out variant?
- **Plain English:** The robustness runner never calls `train()` at all—it loads the saved baseline checkpoints from disk and wraps every single evaluation run in a tamper check that compares the policy matrix before and after the 100 episodes. If even one number changed, the program immediately stops with an error.
- **Technical:** `src/gridquest/eval/robustness.py` loads all 15 checkpoints from `experiments/checkpoints/{dp,td,pg}_seed{s}.npz`, executes `evaluate_with_freeze_guard()` across all 60 `(agent, seed, condition)` pairs using explicit `if not np.array_equal(before_policy, after_policy): raise RuntimeError(...)` (safe even under `python -O`), and is unit-tested in `tests/test_eval.py` with both a `_NoTrainFrozenAgent` (which raises `AssertionError` if `train()` is called) and a `_MutatingAgent` (confirming `RuntimeError` fires on policy mutation).

### Q2. Which method proved most robust overall, did the method ranking change between baseline and the unseen variants, and why?
- **Yes—rankings shifted on all three held-out variants!**
  - On **`baseline`**, `dp` and `td` tied for `#1` (`15.40`) ahead of `pg` (`13.44`).
  - On **`variant_start_shift`**, **`dp` dominated (`#1`, `15.58`, `100%` success)** while `td` collapsed to `#3` (`-4.83`, `21.2%` success) because global model-based planning covers all 216 states whereas fixed-start model-free agents under-explore off-path cells.
  - On **`variant_slip_shift`** and **`variant_reward_shift`**, **`pg` jumped from `#3` to `#1`** (`+2.49` / `54.2%` on slip; `7.84` on reward shift) because its shorter 2-coin policy incurred fewer slip steps near hazards and avoided the now-unprofitable 8-step `C1` detour that locked-in optimal baseline policies (`dp`, `td`) still pursued.
  - **Overall takeaway:** `dp` is the strongest generalist across state-space coverage (highest overall average across all 4 conditions: `9.50` return, `83.95%` success), while `pg`'s simpler, shorter policy proved surprisingly resilient under both slip and reward shifts—demonstrating that optimal specialization to a deterministic baseline can hurt zero-shot transfer.

### Q3. Why report a 95% confidence interval across 5 seeds instead of just a single average?
- **Plain English:** A single average hides how lucky or shaky a method is. For example, on `variant_start_shift`, `pg` averages `35.0%` success with a huge `± 16.8%` confidence interval (meaning different random training seeds varied wildly), whereas `dp` is `100.0% ± 0.0%` (rock-solid across every seed).
- **Technical:** Computing Student-$t$ 95% CIs over the $n = 5$ independent seed-level means (rather than treating 500 correlated episodes as independent samples) properly accounts for training-seed variance, avoids pseudo-replication, and lets us judge whether observed performance gaps between algorithms (and across variants) are statistically meaningful rather than random noise.
