# `gridquest.env` — 6×6 Treasure-Hunt Gridworld MDP (`GridQuestEnv`)

This package implements the shared 6×6 Markov Decision Process (`GridQuestEnv`), exact transition table $P(s', r \mid s, a)$, bitmask state encoding, and all 4 evaluation presets specified in [`docs/architecture.md`](../../../docs/architecture.md).

> **New to Reinforcement Learning?** Read the beginner-friendly walkthrough in [`docs/explanations/01-gridworld-mdp.md`](../../../docs/explanations/01-gridworld-mdp.md) for a zero-prerequisites explanation of MDPs, bitmask states, slip physics, and every function in this package.

---

## Files in This Folder

| File | Purpose |
| :--- | :--- |
| `__init__.py` | Public package exports (`GridQuestEnv`, `EnvConfig`, `ENV_PRESETS`, `encode_state`, `decode_state`, constants). |
| `gridworld.py` | Complete 6×6 gridworld simulator, exact MDP transition model, and preset configurations. |

---

## Board Layout & MDP Formulation

```text
  Col:  0   1   2   3   4   5
Row 0: [S] [.] [.] [#] [C1][.]
Row 1: [.] [#] [.] [.] [.] [.]
Row 2: [.] [C2][H1][.] [#] [.]
Row 3: [.] [.] [.] [.] [H2][.]
Row 4: [#] [.] [#] [C3][.] [.]
Row 5: [.] [.] [.] [.] [H3][G]
```

- **Start `S`:** `(0, 0)` (fixed in `baseline`, random over 27 walkable non-terminal cells in `variant_start_shift`)
- **Goal `G`:** `(5, 5)` — terminal (`+10.0`, `success=True`)
- **Walls `#` (5):** `(0, 3)`, `(1, 1)`, `(2, 4)`, `(4, 0)`, `(4, 2)` — impassable (agent stays in place)
- **Hazards `H1..H3` (3):** `(2, 2)`, `(3, 4)`, `(5, 4)` — terminal (`-10.0`, `hit_hazard=True`)
- **Coins `C1..C3` (3):** `C1=(0, 4)` (bit 0), `C2=(2, 1)` (bit 1), `C3=(4, 3)` (bit 2) — one-time pickup (`+3.0` baseline, `+0.2` in `variant_reward_shift`)
- **Walkable non-terminal cells:** `27` (`36 - 5 - 3 - 1`), all mutually reachable from `(0, 0)` without touching hazards.

### State Encoding (`0..287`)
Because coins can only be collected once, `(row, col)` alone is not Markov. Packing a 3-bit `coin_mask ∈ {0..7}` restores the Markov property:

$$\text{state\_id} = ((r \cdot 6 + c) \ll 3) \mid \text{coin\_mask} \in \{0, \dots, 287\}$$

- Total encoded states: `N_STATES = 288` (`36 × 8`)
- Non-terminal states: `len(env.non_terminal_states) == 216` (`27 × 8`)
- Use `encode_state(row, col, coin_mask)` and `decode_state(state_id)` to convert back and forth safely.

### Actions (`0..3`) & Stochastic Slip
- `ACTION_UP = 0`, `ACTION_RIGHT = 1`, `ACTION_DOWN = 2`, `ACTION_LEFT = 3`
- Under `slip_prob` ($p$):
  - Intended action `a` executes with probability $1 - p$
  - Left-perpendicular `(a - 1) % 4` executes with probability $p / 2$
  - Right-perpendicular `(a + 1) % 4` executes with probability $p / 2$

### Additive Reward Convention
Every step incurs `step_penalty = -0.2`, plus any event reward on that transition:
- Normal step / wall bump / already-collected coin: **`-0.2`**
- First pickup of a coin: **`+2.8`** (baseline) or **`0.0`** (`variant_reward_shift`)
- Entering Goal `G`: **`+9.8`** (`terminated=True`, `info["success"]=True`)
- Entering Hazard `H`: **`-10.2`** (`terminated=True`, `info["hit_hazard"]=True`)
- Reaching `max_steps = 60` without terminating: **`truncated=True`**, `info["success"]=False`

---

## Single Source of Truth (Zero Simulator–Model Drift)

Both `step()` (used by Q-Learning & REINFORCE) and `get_transition_model()` (used by Value Iteration) call the exact same private helper `_resolve_deterministic_move(row, col, coin_mask, exec_action)`.

In `get_transition_model()`:
- Returns `P[state_id][action] -> list[tuple[prob, next_state, reward, terminated]]` for all 216 non-terminal states.
- Zero-probability branches are omitted.
- Duplicate `(next_state, reward, terminated)` outcomes (such as two slip directions bouncing off walls into the same corner cell) are merged by summing their probabilities so $\sum p = 1.0$ strictly.

---

## Named Presets (`ENV_PRESETS`)

| Preset Key | `start_mode` | `slip_prob` | `coin_reward` | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| `"baseline"` | `"fixed"` | `0.0` | `3.0` | Training & baseline evaluation |
| `"variant_start_shift"` | `"random_valid"` | `0.0` | `3.0` | Tests generalization to unseen start cells (`coin_mask=0` on reset) |
| `"variant_slip_shift"` | `"fixed"` | `0.25` | `3.0` | Tests robustness to stochastic transitions (especially around `(4,4)`) |
| `"variant_reward_shift"` | `"fixed"` | `0.0` | `0.2` | Tests frozen policy behavior when coin detours are no longer worth it |

---

## Quick Usage Examples

### For Model-Free Agents (`#6` Q-Learning, `#7` REINFORCE) & Evaluation (`#8`, `#9`)
```python
from gridquest.env import ENV_PRESETS, GridQuestEnv, decode_state

env = GridQuestEnv(ENV_PRESETS["baseline"])
state, info = env.reset(seed=42)

terminated = False
truncated = False
while not (terminated or truncated):
    action = 1  # ACTION_RIGHT
    state, reward, terminated, truncated, info = env.step(action)
    row, col, coin_mask = decode_state(state)
```

`info` always contains:
`{"row", "col", "coin_mask", "steps", "success", "hit_hazard", "collected_coin"}`.

### For Dynamic Programming (`#5` Value Iteration)
```python
from gridquest.env import ENV_PRESETS, GridQuestEnv, N_ACTIONS

env = GridQuestEnv(ENV_PRESETS["baseline"])
P = env.get_transition_model()

for s in env.non_terminal_states:
    for a in range(N_ACTIONS):
        for prob, next_s, reward, terminated in P[s][a]:
            ...
```

---

## Running Tests

```bash
ruff check .
pytest tests/test_env.py -v
```
