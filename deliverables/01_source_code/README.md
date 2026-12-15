# Deliverable 1 — GridQuest-RL Source Code & Run Instructions

This self-contained package contains the complete pure-NumPy/Matplotlib implementation of **GridQuest-RL** (`src/gridquest/`), the full unit and integration test suite (`tests/`, `163` tests), the failure-case parity script (`experiments/analyze_failure_cases.py`), and `pyproject.toml`.

## Directory Layout

- `pyproject.toml` — Package metadata, dependencies, `pytest`, and `ruff` configuration
- `LICENSE` — MIT License
- `src/gridquest/env/` — 6×6 `GridQuestEnv`, bitmask state encoding (`288` encoded / `216` active states), exact `get_transition_model()`, and the 4 `ENV_PRESETS`
- `src/gridquest/agents/` — `BaseAgent` ABC, seeding (`TRAIN_SEEDS`, `make_eval_seed`), `ValueIterationAgent` (DP), `QLearningAgent` (TD), and `ReinforceAgent` (PG)
- `src/gridquest/viz/` — Headless 2D Matplotlib renderer/GIF exporter (`renderer.py`) and analytical plotting suite (`plots.py`)
- `src/gridquest/eval/` — Unified 5-seed × 100-episode baseline runner (`evaluate.py`) and 6,000-episode zero-retraining robustness runner with programmatic freeze guard (`robustness.py`)
- `tests/` — Deterministic headless test suite (`test_env.py`, `test_base_agent.py`, `test_renderer.py`, `test_value_iteration.py`, `test_plots.py`, `test_q_learning.py`, `test_reinforce.py`, `test_ablation_pg.py`, `test_eval.py`)
- `experiments/analyze_failure_cases.py` — Zero-retraining trajectory parity verifier and failure-case visualizer

## Setup & Reproduction Commands

Run every command below from inside `deliverables/01_source_code/` (or from the repository root):

```bash
# 1. Create and activate a Python 3.10+ virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the package and development dependencies (pytest, ruff)
pip install -e ".[dev]"

# 3. Run linter and full headless test suite (163 tests)
ruff check .
MPLBACKEND=Agg pytest -v

# 4. Run 5-seed x 100-episode baseline training & held-out evaluation (gamma = 0.99)
#    Exports 15 frozen .npz checkpoints, baseline CSVs/JSON, PNG plots & GIF demos
MPLBACKEND=Agg python -m gridquest.eval.evaluate

# 5. Run 6,000-episode zero-retraining robustness benchmark (4 conditions, 60/60 freeze guards)
#    Exports robustness_raw.csv, robustness_summary.csv/.md, variant_configs.json, seeds.json & PNGs
MPLBACKEND=Agg python -m gridquest.eval.robustness

# 6. Verify concrete failure-case trajectory parity against robustness_raw.csv
MPLBACKEND=Agg python experiments/analyze_failure_cases.py
```

All scripts run headlessly under `MPLBACKEND=Agg` with zero display or network requirements.
