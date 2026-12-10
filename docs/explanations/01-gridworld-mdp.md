# 01 — GridQuest World & Markov Decision Processes (Zero-Prerequisites Guide)

> **Who is this for?** Anyone — even if you have **never studied Machine Learning or Reinforcement Learning before**. After reading this guide, you will understand both the RL theory and every piece of code in [`src/gridquest/env/gridworld.py`](../../src/gridquest/env/gridworld.py), and be able to explain it confidently in a presentation or viva.

---

## 1. What Is Reinforcement Learning (RL) in Plain English?

Imagine teaching a dog a new trick, or learning to play a brand-new video game without reading the manual:

1. You look at the screen (**State** — where you are right now).
2. You press a button (**Action** — move Up, Right, Down, or Left).
3. The game updates the screen (**Next State**) and changes your score (**Reward** — `+3` for a coin, `+10` for winning, `-10` for falling into a trap).
4. Over many tries, you learn a strategy (**Policy**) that maximizes your total score.

That loop — **Observe → Act → Get Score → Repeat** — is all Reinforcement Learning is!

```mermaid
flowchart LR
    Agent["Agent (The Player)"] -- "Action (UP / RIGHT / DOWN / LEFT)" --> Env["Environment (GridQuestEnv)"]
    Env -- "Next State + Reward + Done?" --> Agent
```

In our project, **Issue #1 builds the right-hand box: the game itself (`GridQuestEnv`)**. No AI is learning inside `gridworld.py` yet — this file simply defines the rules of the board game fairly and accurately so three different AI players (Value Iteration, Q-Learning, and REINFORCE) can play it later.

---

## 2. What Is a Markov Decision Process (MDP)?

In RL textbooks, a board game with clear rules is written mathematically as a 5-tuple called a **Markov Decision Process (MDP)**: $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$. Here is what each fancy symbol actually means in our 6×6 game:

| Symbol | Name | Plain-English Meaning in GridQuest |
| :---: | :--- | :--- |
| $\mathcal{S}$ | **State Space** | Every possible "snapshot" of the game board (`288` total snapshots). |
| $\mathcal{A}$ | **Action Space** | The 4 buttons the player can press: `0=UP`, `1=RIGHT`, `2=DOWN`, `3=LEFT`. |
| $P$ | **Transition Model** | The rules of movement: "If I am in state $s$ and press button $a$, where do I land and with what probability?" |
| $R$ | **Reward Function** | The score change for each move (`-0.2` per step, `+3.0` per coin, `+10.0` for Goal, `-10.0` for Hazard). |
| $\gamma$ | **Discount Factor** | How much the AI values future points vs. immediate points (used by the agents, e.g., `0.99`). |

### The 6×6 Treasure-Hunt Map

```text
  Col:  0   1   2   3   4   5
Row 0: [S] [.] [.] [#] [C1][.]
Row 1: [.] [#] [.] [.] [.] [.]
Row 2: [.] [C2][H1][.] [#] [.]
Row 3: [.] [.] [.] [.] [H2][.]
Row 4: [#] [.] [#] [C3][.] [.]
Row 5: [.] [.] [.] [.] [H3][G]
```

- **`S` (Start):** `(0, 0)` — top-left corner.
- **`G` (Goal):** `(5, 5)` — bottom-right exit. Reaching it ends the game with **`+10.0`** (plus the `-0.2` step cost = **`+9.8`**).
- **`#` (5 Walls):** Solid blocks. If you walk into a wall or off the edge of the board, you simply stay where you are (and still lose `-0.2` for wasting a turn).
- **`H1, H2, H3` (3 Hazards):** Deadly traps at `(2, 2)`, `(3, 4)`, `(5, 4)`. Stepping into one immediately ends the game with **`-10.0`** (plus `-0.2` step cost = **`-10.2`**).
- **`C1, C2, C3` (3 Coins):** One-time treasure at `(0, 4)`, `(2, 1)`, `(4, 3)`. First time you step on a coin, you get **`+3.0`** (plus `-0.2` step cost = **`+2.8`**). If you step on that same spot again, the coin is already gone so you only get `-0.2`.
- **Walkable non-terminal cells:** `36 total - 5 walls - 3 hazards - 1 goal = 27` safe cells.

---

## 3. Why Do We Need a 3-Bit `coin_mask`? (The Markov Property)

This is the single most important concept in Issue #1 — and a guaranteed viva question!

**The Markov Property** says:
> *"The current state must contain everything needed to predict the future, without remembering past history."*

Suppose we tried to describe the player's state using **only** their position `(row, col)`:
- The player stands at `(0, 4)` (where coin `C1` is).
- **Question:** Did they get `+3.0`?
- **Problem:** You *can't tell* just from `(0, 4)`! You would have to look back through the player's entire move history to check whether they already picked up `C1` ten turns ago. That breaks the Markov Property!

### The Fix: Add a 3-Bit Checklist (`coin_mask`)
We attach 3 binary switches (bits) — one per coin:
- Bit 0 (`001` = `1`): Has `C1` been collected?
- Bit 1 (`010` = `2`): Has `C2` been collected?
- Bit 2 (`100` = `4`): Has `C3` been collected?

So `coin_mask` is a number from `0` (`000`, no coins) to `7` (`111`, all 3 coins). Now `(row, col, coin_mask)` tells you **everything** about the board!

### Packing `(row, col, coin_mask)` into One Integer (`0..287`)
RL algorithms store tables like `Q[state, action]` indexed by a single integer. Instead of a 3D dictionary, `encode_state()` packs all three numbers into one compact integer:

```python
state_id = ((row * 6 + col) << 3) | coin_mask
```

- `row * 6 + col` turns `(row, col)` into a cell number `0..35`.
- `<< 3` (bit-shift left by 3, same as multiplying by 8) makes room for the 3 coin bits at the right end.
- `| coin_mask` drops the 3 coin bits into those empty slots.
- Result: `36 cells × 8 coin masks = 288` unique IDs (`0..287`), with `27 walkable cells × 8 = 216` non-terminal states.
- `decode_state(state_id)` reverses the math with `>> 3` and `& 0b111` to recover `(row, col, coin_mask)`.

---

## 4. Slippery Floors & Merging Wall-Bounce Probabilities

In the `baseline` game, floors are dry (`slip_prob = 0.0`): pressing `RIGHT` moves you `RIGHT` 100% of the time.

In **`variant_slip_shift`** (`slip_prob = 0.25`), the floor is icy:
- **75%** chance (`1 - 0.25`): you move in your intended direction `a`.
- **12.5%** chance (`0.25 / 2`): you slip 90° left to `(a - 1) % 4`.
- **12.5%** chance (`0.25 / 2`): you slip 90° right to `(a + 1) % 4`.

### Why Wall-Bounce Merging Matters
Imagine standing in the top-left corner `(0, 0)` on ice and pressing `UP`:
- 75% intended `UP` → hits top wall → stays at `(0, 0)`.
- 12.5% slip `LEFT` → hits left wall → **also** stays at `(0, 0)`!
- 12.5% slip `RIGHT` → moves to `(0, 1)`.

Inside `get_transition_model()`, we **merge** duplicate `(next_state, reward, terminated)` outcomes by adding their probabilities:
- Stay at `(0, 0)`: `0.75 + 0.125 = 0.875`
- Move to `(0, 1)`: `0.125`
- Total: `0.875 + 0.125 = 1.000` (always sums strictly to `1.0`!).

### Why Hazards `H2=(3,4)` and `H3=(5,4)` Surround `(4,4)`
Look at `(4, 4)` right next to the Goal `(5, 5)`: above it is `H2=(3,4)` and below it is `H3=(5,4)`.
- On a dry floor (`baseline`), walking through `(4,4)` is 100% safe.
- On an icy floor (`variant_slip_shift`), pressing `RIGHT` from `(4,4)` has a **25% chance of slipping directly into a fatal hazard**! This intentionally stress-tests whether AI policies trained on a dry floor break when tested on an icy floor.

---

## 5. Zero Simulator–Model Drift (How `gridworld.py` Is Engineered)

Our project compares two kinds of RL algorithms:
1. **Model-Based (Value Iteration):** Reads the exact probability table `env.get_transition_model()` (like reading the complete rulebook).
2. **Model-Free (Q-Learning & REINFORCE):** Never sees the rulebook — only learns by playing episodes via `env.reset()` and `env.step(action)`.

**The Danger:** If you wrote movement logic twice (once in `step()` and once in `get_transition_model()`), a tiny typo in one would mean Value Iteration is solving a *different game* than Q-Learning!

**Our Solution in `gridworld.py`:**
Both `step()` and `get_transition_model()` call **one single private helper**:

```text
                _resolve_deterministic_move(row, col, coin_mask, exec_action)
                 ▲                                                        ▲
                 │ (samples 1 direction with self._rng)                   │ (evaluates all 3 slip directions)
             step(action)                                      get_transition_model()
     (used by Q-Learning & REINFORCE)                         (used by Value Iteration)
```

Because both paths execute the exact same move/wall/coin/reward code, **simulator–model drift is mathematically impossible**.

---

## 6. Walking Through `gridworld.py` Piece by Piece

1. **Constants (`N_ROWS..COINS`)**: Lock the exact 6×6 layout in one place so walls, hazards, and coins can never disagree across files.
2. **`encode_state` / `decode_state`**: Convert between human-readable `(row, col, coin_mask)` and array index `0..287`, raising `ValueError` if out of bounds.
3. **`EnvConfig` & `ENV_PRESETS`**: A `@dataclass(frozen=True)` (immutable — cannot be accidentally changed mid-experiment) holding the 4 official test conditions:
   - `baseline`: fixed start `(0,0)`, no slip, `+3.0` coins
   - `variant_start_shift`: random start anywhere on the 27 safe cells
   - `variant_slip_shift`: 25% icy slip
   - `variant_reward_shift`: coins drop from `+3.0` to `+0.2` (barely covering the `-0.2` step cost!)
4. **`GridQuestEnv.reset(seed)`**: Starts a fresh game, resets step count to `0`, sets `coin_mask = 0`, and seeds a private `np.random.Generator` when `seed` is given so every run is 100% reproducible.
5. **`GridQuestEnv.step(action)`**: Checks that the episode is active (raises `RuntimeError` if called before `reset()` or after the game ended), samples the executed direction if `slip_prob > 0`, calls `_resolve_deterministic_move()`, checks if `steps >= 60` (`truncated = True`), and returns `(next_state, reward, terminated, truncated, info)`.

---

## 7. How to Explain This in 60 Seconds (Presentation Cheat Sheet)

> *"In Issue #1, we formalized our 6×6 Treasure-Hunt game as a finite Markov Decision Process. Because coins can only be collected once, `(row, col)` alone isn't Markov — so we pack a 3-bit `coin_mask` into a compact integer state ID from `0` to `287`, giving `216` non-terminal states. To guarantee that Value Iteration and our model-free agents (Q-Learning and REINFORCE) experience the exact same MDP with zero drift, both `step()` and `get_transition_model()` share a single deterministic move helper, and `get_transition_model()` merges duplicate wall-bounce probabilities so every transition distribution sums strictly to `1.0`. Finally, we exposed four frozen `ENV_PRESETS` so we can train on `baseline` and test frozen policies under start, slip, and reward shifts."*
