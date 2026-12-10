# 04 — 2D Matplotlib Renderer & Animated GIF Exporter (Complete Code & Visual Guide)

> **Who is this for?** Anyone — even if you have **never studied Reinforcement Learning, Matplotlib, or computer graphics before**. This guide walks through **every major building block** in [`src/gridquest/viz/renderer.py`](../../src/gridquest/viz/renderer.py) in plain English so you can understand, verify, and present how our AI episodes are turned into clean 2D animations.

---

## 1. Big Picture: Why Visualize an RL Agent, and Why Matplotlib Instead of Pygame?

Numbers like `mean_return = +15.40` or `success_rate = 100%` tell you *how well* an agent performed, but they do not show *how* the agent moved. Watching an animated replay immediately reveals:
- Whether the agent actually collects `C1`, `C2`, and `C3` or takes shortcuts.
- Where a frozen policy gets hurt during distribution shifts (for example, slipping into `H2=(3, 4)` or `H3=(5, 4)` under `variant_slip_shift`, or wasting steps chasing `C1` under `variant_reward_shift`).

### Why Pure Matplotlib + `PillowWriter` Instead of Pygame?
| Criteria | Pure Matplotlib (`MPLBACKEND=Agg`) + `PillowWriter` | Pygame / GUI Window |
| :--- | :--- | :--- |
| **Headless CI & Servers** | Runs cleanly with zero screen or display server (`MPLBACKEND=Agg`) | Requires SDL / virtual display (`xvfb`) in CI |
| **GIF Export for Reports & Slides** | Built in via `FuncAnimation` + `PillowWriter` | Requires manual frame capture + external encoder |
| **Shared Stack** | Already installed for heatmaps & learning curves (`viz/plots.py`) | Extra native dependency to maintain |
| **Crisp Labels & HUD** | Vector-sharp gridlines, badges (`H`, `G`, `S`, `C1..C3`), title bar, legend | Pixel blitting / font file management |

```mermaid
flowchart LR
    Env["GridQuestEnv + BaseAgent"] -- "rollout_trajectory(seed)" --> Frames["List of Step Dictionaries<br/>(step 0 .. terminal frame)"]
    Frames -- "render_frame() per tick" --> Anim["Matplotlib FuncAnimation<br/>(+ 2 hold ticks on outcome)"]
    Anim -- "PillowWriter(fps=4)" --> Gif["Animated .gif File"]
```

---

## 2. Imports, Palette & Layer `zorder` (`renderer.py` Lines 1–55)

```python
from gridquest.agents import BaseAgent, make_rng
from gridquest.env import (
    ACTION_NAMES,
    COINS,
    GOAL_CELL,
    HAZARDS,
    N_COINS,
    N_COLS,
    N_ROWS,
    START_CELL,
    WALLS,
    GridQuestEnv,
    decode_state,
)

COLOR_FLOOR: str = "#F8FAFC"
COLOR_GRIDLINE: str = "#CBD5E1"
COLOR_WALL: str = "#1E293B"
COLOR_HAZARD: str = "#EF4444"
COLOR_COIN: str = "#F59E0B"
COLOR_GOAL: str = "#10B981"
COLOR_AGENT: str = "#2563EB"

ZORDER_TILE: int = 1
ZORDER_BADGE: int = 2
ZORDER_COIN: int = 3
ZORDER_TRAIL: int = 4
ZORDER_AGENT: int = 5
```

### Plain-English Explanation
- **Single source of truth for board layout:** Instead of hardcoding wall, hazard, or coin coordinates a second time, `renderer.py` imports `WALLS`, `HAZARDS`, `COINS`, `GOAL_CELL`, and `START_CELL` directly from `gridquest.env`. That guarantees the visual board can **never** drift out of sync with the simulator.
- **High-contrast colorblind-friendly palette:**
  - Light floor (`#F8FAFC`) with crisp slate gridlines (`#CBD5E1`).
  - Dark navy walls (`#1E293B`).
  - Red hazard pits (`#EF4444`) paired with an explicit `"H"` badge so meaning never depends on color alone.
  - Gold collectible coins (`#F59E0B`) with `"C1"`, `"C2"`, `"C3"` labels.
  - Emerald goal (`#10B981`) with a `"G"` badge.
  - Bright blue agent (`#2563EB`) with a faint dotted trail showing where it has walked.
- **Why `zorder` (layer stacking) matters:** In Matplotlib, shapes with a larger `zorder` are painted **on top of** shapes with a smaller `zorder`. In `variant_start_shift`, an episode can spawn the agent directly on top of an uncollected coin cell (remember: `reset()` initializes `coin_mask = 0`). Because coins are drawn at `zorder=3` with radius `0.33` and the agent is drawn at `zorder=5` with a smaller radius `0.23` and white outline, the gold coin forms a visible ring around the blue agent—so **both** stay clearly visible!

---

## 3. Coordinate Inversion: Making `(0, 0)` Top-Left (`render_frame`)

One of the most common bugs when plotting a 2D grid in Matplotlib is getting the board **upside down** or **transposed**:
- In **matrix coordinates** (used by `GridQuestEnv`), `(row, col)` has `row=0` at the **top** and `row=5` at the **bottom**, while `col=0` is on the **left** and `col=5` is on the **right**.
- In **standard Cartesian graphs**, `y=0` is at the **bottom** and increases **upward**.

To match our 6×6 board map (`S=(0, 0)` top-left, `G=(5, 5)` bottom-right), `render_frame()` does two things on every frame:
1. Maps `(row, col)` → `(x = col, y = row)`.
2. Sets `ax.set_xlim(-0.5, N_COLS - 0.5)` and `ax.set_ylim(-0.5, N_ROWS - 0.5)`, then calls **`ax.invert_yaxis()`**.

After `ax.invert_yaxis()`, `ax.get_ylim()` returns `(5.5, -0.5)` (`y_top = -0.5 < y_bottom = 5.5`), pinning Row `0` at the top and Row `5` at the bottom. Notice we also call `ax.invert_yaxis()` again after `ax.clear()` whenever `FuncAnimation` reuses the same axes, because `ax.clear()` resets axis inversion.

---

## 4. Dynamic Bitmask Coin Rendering & HUD Title Bar

```python
agent_row, agent_col, coin_mask = decode_state(state)

for (coin_row, coin_col), bit in COINS.items():
    if (coin_mask & (1 << bit)) == 0:
        coin_patch = Circle(
            (coin_col, coin_row),
            radius=0.33,
            facecolor=COLOR_COIN,
            edgecolor="#B45309",
            linewidth=1.5,
            zorder=ZORDER_COIN,
            gid=f"coin_{bit}",
        )
        ax.add_patch(coin_patch)
```

### Plain-English Explanation
- Every integer state ID (`0..287`) packs three pieces of information: `(row, col, coin_mask)`. Calling `decode_state(state)` unpacks all three in one line.
- Each coin owns one bit of `coin_mask`:
  - `C1=(0, 4)` → bit `0` (`1 << 0 = 0b001`)
  - `C2=(2, 1)` → bit `1` (`1 << 1 = 0b010`)
  - `C3=(4, 3)` → bit `2` (`1 << 2 = 0b100`)
- The check `(coin_mask & (1 << bit)) == 0` asks: *"Is this coin's bit still `0` (uncollected)?"*
  - If **yes**, we draw its gold circle.
  - Once the agent steps onto the coin, `GridQuestEnv` flips that bit to `1`, so on the very next frame the gold circle **vanishes automatically**—no separate coin tracking list needed!
- **HUD Title Bar:** `_format_hud_title()` uses Python's `coin_mask.bit_count()` to count collected coins (`0/3` through `3/3`) and formats a concise status bar:
  ```text
  Value Iteration (baseline) | Step: 10/60 | Coins: 2/3 | Return: +14.00 | DOWN (GOAL)
  ```
  When `title` is empty (`""`), the leading `" | "` is omitted automatically (`Step: 0/60 | Coins: 0/3 | Return: +0.00`).
- **Headless safety:** `render_frame()` never calls `plt.show()`. It either creates a fresh `(fig, ax)` or clears and redraws on a caller-provided `ax` (which `FuncAnimation` reuses across frames).

---

## 5. Rolling Out an Episode (`rollout_trajectory`)

```python
def rollout_trajectory(
    env: GridQuestEnv,
    agent: BaseAgent,
    seed: int,
    greedy: bool = True,
) -> list[dict[str, Any]]:
    rng = make_rng(seed)
    state, info = env.reset(seed=seed)
    trajectory = [
        {
            "state": int(state),
            "step": 0,
            "action": None,
            "reward": 0.0,
            "total_reward": 0.0,
            "terminated": False,
            "truncated": False,
            "info": dict(info),
        }
    ]
    ...
```

### Plain-English Explanation
- **Reproducible rollout:** Uses `make_rng(seed)` and `env.reset(seed=seed)` so replaying the same `(env, agent, seed)` always produces the exact same trajectory.
- **Frame 0 included:** Recording `step=0` before the first `env.step()` lets viewers see where the agent starts (crucial in `variant_start_shift`) and see all 3 coins before any move happens.
- **Terminal frame included:** The loop continues until `terminated or truncated` and appends the final step, so the animation finishes right on `G=(5, 5)` (`GOAL`), a hazard `H` (`HAZARD`), or step `60` (`TIMEOUT`).
- **Algorithm-agnostic:** Because it accepts any `BaseAgent` (Value Iteration, Q-Learning, or REINFORCE), the exact same recorder works across all three RL families.

---

## 6. Exporting an Animated GIF (`record_episode_gif`)

```python
last_idx = len(trajectory) - 1
frame_indices = list(range(len(trajectory))) + [last_idx] * FINAL_FRAME_HOLD_TICKS

fig, ax = plt.subplots(figsize=(6.4, 6.8))
try:
    anim = FuncAnimation(
        fig,
        _update,
        frames=frame_indices,
        interval=max(1, round(1000 / fps)),
        repeat=False,
        cache_frame_data=False,
    )
    anim.save(str(target), writer=PillowWriter(fps=fps))
finally:
    plt.close(fig)
```

### Plain-English Explanation
- **Input validation & directory creation:** Rejects non-positive or boolean `fps` early with `ValueError`, and calls `target.parent.mkdir(parents=True, exist_ok=True)` so saving into nested paths like `experiments/gifs/vi_baseline.gif` never crashes.
- **Cumulative trail:** For each frame `i`, `trails[i]` stores the list of `(row, col)` cells visited from step `0` up to step `i`, letting the faint dotted trail grow step by step.
- **Final-frame pause (`FINAL_FRAME_HOLD_TICKS = 2`):** Repeating the last frame index twice gives viewers a brief visual pause on the Goal/Hazard/Timeout outcome before the GIF loops.
- **Zero memory leaks (`try ... finally: plt.close(fig)`):** Generating dozens of GIFs in a batch evaluation script can quickly exhaust memory if Matplotlib figures stay open in the background. Closing `fig` inside `finally` guarantees cleanup even if saving raises an error.

---

## 7. How to Explain This in 60 Seconds (Presentation Cheat Sheet)

> *"In Issue #4, we built a pure-Matplotlib, headless-safe 2D renderer and GIF exporter in `src/gridquest/viz/renderer.py`. Rather than adding a GUI dependency like Pygame that breaks on headless servers and CI, we draw directly onto Matplotlib axes (`MPLBACKEND=Agg`) using the canonical board constants from `gridquest.env`, map `(row, col)` to `(x=col, y=row)` with `ax.invert_yaxis()` so `S=(0,0)` is top-left and `G=(5,5)` is bottom-right, and read the 3-bit `coin_mask` directly from `decode_state(state)` so coins vanish the instant they are collected. `rollout_trajectory()` records any `BaseAgent` from `step=0` through termination, and `record_episode_gif()` exports clean `.gif` animations via `FuncAnimation` + `PillowWriter` while always closing figures in a `try/finally` block."*
