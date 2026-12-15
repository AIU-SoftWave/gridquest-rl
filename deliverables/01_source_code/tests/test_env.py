"""Unit tests and MDP invariant checks for GridQuestEnv (Issue #1)."""

from __future__ import annotations

from collections import deque

import pytest

from gridquest.env import (
    ACTION_DELTAS,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    ACTION_UP,
    COINS,
    ENV_PRESETS,
    GOAL_CELL,
    HAZARDS,
    N_ACTIONS,
    N_COLS,
    N_ROWS,
    N_STATES,
    START_CELL,
    WALLS,
    EnvConfig,
    GridQuestEnv,
    decode_state,
    encode_state,
)


def test_grid_counts_and_non_terminal_states() -> None:
    env = GridQuestEnv()
    assert len(WALLS) == 5
    assert len(HAZARDS) == 3
    assert len(COINS) == 3
    assert len(env.valid_start_cells) == 27
    assert len(env.non_terminal_states) == 216  # 27 * 8


def test_all_valid_cells_and_goal_reachable_without_hazards() -> None:
    """BFS from START_CELL avoiding walls and hazards must reach all 27 cells + GOAL."""
    env = GridQuestEnv()
    visited: set[tuple[int, int]] = {START_CELL}
    queue: deque[tuple[int, int]] = deque([START_CELL])

    while queue:
        r, c = queue.popleft()
        if (r, c) == GOAL_CELL:
            continue
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < N_ROWS and 0 <= nc < N_COLS):
                continue
            if (nr, nc) in WALLS or (nr, nc) in HAZARDS:
                continue
            if (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))

    expected = set(env.valid_start_cells) | {GOAL_CELL}
    assert visited == expected


def test_state_encoding_bijection() -> None:
    for s in range(N_STATES):
        row, col, mask = decode_state(s)
        assert encode_state(row, col, mask) == s

    with pytest.raises(ValueError):
        encode_state(-1, 0, 0)
    with pytest.raises(ValueError):
        encode_state(0, N_COLS, 0)
    with pytest.raises(ValueError):
        encode_state(0, 0, 8)
    with pytest.raises(ValueError):
        decode_state(-1)
    with pytest.raises(ValueError):
        decode_state(N_STATES)


def test_env_presets_match_architecture() -> None:
    assert set(ENV_PRESETS.keys()) == {
        "baseline",
        "variant_start_shift",
        "variant_slip_shift",
        "variant_reward_shift",
    }
    assert ENV_PRESETS["baseline"].start_mode == "fixed"
    assert ENV_PRESETS["baseline"].slip_prob == 0.0
    assert ENV_PRESETS["baseline"].coin_reward == 3.0

    assert ENV_PRESETS["variant_start_shift"].start_mode == "random_valid"
    assert ENV_PRESETS["variant_slip_shift"].slip_prob == 0.25
    assert ENV_PRESETS["variant_reward_shift"].coin_reward == 0.2

    with pytest.raises(ValueError):
        EnvConfig(start_mode="invalid")
    with pytest.raises(ValueError):
        EnvConfig(slip_prob=1.5)
    with pytest.raises(ValueError):
        EnvConfig(max_steps=0)


@pytest.mark.parametrize("preset_name", ["baseline", "variant_slip_shift"])
def test_transition_model_probabilities_sum_to_one(preset_name: str) -> None:
    env = GridQuestEnv(ENV_PRESETS[preset_name])
    model = env.get_transition_model()

    assert len(model) == 216
    for s in env.non_terminal_states:
        assert s in model
        for a in range(N_ACTIONS):
            outcomes = model[s][a]
            assert len(outcomes) >= 1
            assert all(p > 0.0 for p, *_ in outcomes)
            assert abs(sum(p for p, *_ in outcomes) - 1.0) < 1e-12


def test_transition_model_merges_duplicate_wall_bounces() -> None:
    """At corner (0, 0) under slip_prob=0.25, UP stays at (0, 0) for both UP (0.75) and LEFT (0.125)."""
    env = GridQuestEnv(ENV_PRESETS["variant_slip_shift"])
    model = env.get_transition_model()
    s0 = encode_state(0, 0, 0)
    outcomes = model[s0][ACTION_UP]

    # Should have exactly 2 merged outcomes: stay at (0,0) with p=0.875, move to (0,1) with p=0.125
    assert len(outcomes) == 2
    by_state = {next_s: prob for prob, next_s, _, _ in outcomes}
    assert by_state[encode_state(0, 0, 0)] == pytest.approx(0.875)
    assert by_state[encode_state(0, 1, 0)] == pytest.approx(0.125)


def test_goal_entry_reward_and_termination() -> None:
    """Walking from (4, 5) DOWN into G=(5, 5) yields +9.8 and terminated=True."""
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    env.reset(seed=42)
    # Deterministic path from (0,0) to (4,5) avoiding walls and hazards
    path_to_4_5 = [
        ACTION_RIGHT,  # (0,1)
        ACTION_RIGHT,  # (0,2)
        ACTION_DOWN,   # (1,2)
        ACTION_RIGHT,  # (1,3)
        ACTION_RIGHT,  # (1,4)
        ACTION_RIGHT,  # (1,5)
        ACTION_DOWN,   # (2,5)
        ACTION_DOWN,   # (3,5)
        ACTION_DOWN,   # (4,5)
    ]
    for action in path_to_4_5:
        _, _, terminated, truncated, _ = env.step(action)
        assert not terminated
        assert not truncated

    next_s, reward, terminated, truncated, info = env.step(ACTION_DOWN)
    assert decode_state(next_s)[:2] == GOAL_CELL
    assert reward == pytest.approx(9.8)
    assert terminated is True
    assert truncated is False
    assert info["success"] is True
    assert info["hit_hazard"] is False


def test_hazard_entry_reward_and_termination() -> None:
    """Walking into H1=(2, 2) yields -10.2, terminated=True, hit_hazard=True."""
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    env.reset(seed=42)
    for action in (ACTION_RIGHT, ACTION_RIGHT, ACTION_DOWN):
        env.step(action)  # arrives at (1, 2)

    next_s, reward, terminated, truncated, info = env.step(ACTION_DOWN)  # enters H1=(2, 2)
    assert decode_state(next_s)[:2] == (2, 2)
    assert reward == pytest.approx(-10.2)
    assert terminated is True
    assert truncated is False
    assert info["success"] is False
    assert info["hit_hazard"] is True


def test_coin_collection_no_double_counting() -> None:
    """Collecting C2=(2, 1) grants +2.8 once; stepping off and returning grants only -0.2."""
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    env.reset(seed=42)
    env.step(ACTION_DOWN)  # (1, 0)
    env.step(ACTION_DOWN)  # (2, 0)

    s_c2, r_first, terminated, truncated, info_first = env.step(ACTION_RIGHT)  # (2, 1) = C2 (bit 1)
    assert decode_state(s_c2) == (2, 1, 0b010)
    assert r_first == pytest.approx(2.8)
    assert terminated is False
    assert truncated is False
    assert info_first["collected_coin"] is True

    env.step(ACTION_LEFT)  # back to (2, 0)
    s_again, r_second, _, _, info_second = env.step(ACTION_RIGHT)  # revisit (2, 1)
    assert decode_state(s_again) == (2, 1, 0b010)
    assert r_second == pytest.approx(-0.2)
    assert info_second["collected_coin"] is False


def test_reward_shift_coin_pickup() -> None:
    """In variant_reward_shift (coin_reward=0.2), coin pickup yields -0.2 + 0.2 = 0.0."""
    env = GridQuestEnv(ENV_PRESETS["variant_reward_shift"])
    env.reset(seed=42)
    env.step(ACTION_DOWN)
    env.step(ACTION_DOWN)
    _, reward, _, _, info = env.step(ACTION_RIGHT)  # enters C2=(2, 1)
    assert reward == pytest.approx(0.0)
    assert info["collected_coin"] is True


def test_truncation_after_60_wall_bumps() -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    s, _ = env.reset(seed=42)
    assert s == encode_state(0, 0, 0)

    total_return = 0.0
    terminated = False
    truncated = False
    info: dict[str, object] = {}

    for step_idx in range(1, 61):
        s, reward, terminated, truncated, info = env.step(ACTION_UP)  # bumps top boundary
        total_return += reward
        assert s == encode_state(0, 0, 0)
        if step_idx < 60:
            assert terminated is False
            assert truncated is False

    assert truncated is True
    assert terminated is False
    assert info["success"] is False
    assert info["steps"] == 60
    assert total_return == pytest.approx(-12.0)


def test_step_lifecycle_and_validation_errors() -> None:
    env = GridQuestEnv(ENV_PRESETS["baseline"])
    with pytest.raises(RuntimeError):
        env.step(ACTION_RIGHT)

    env.reset(seed=42)
    with pytest.raises(ValueError):
        env.step(99)

    # Terminate by walking into H1=(2,2)
    for action in (ACTION_RIGHT, ACTION_RIGHT, ACTION_DOWN, ACTION_DOWN):
        env.step(action)

    with pytest.raises(RuntimeError):
        env.step(ACTION_RIGHT)


def test_seeding_reproducibility_and_zero_drift() -> None:
    """Same seed produces identical rollouts; empirical slip frequencies match P(s',r|s,a)."""
    env_a = GridQuestEnv(ENV_PRESETS["variant_start_shift"])
    env_b = GridQuestEnv(ENV_PRESETS["variant_start_shift"])
    assert env_a.reset(seed=123)[0] == env_b.reset(seed=123)[0]

    slip_env = GridQuestEnv(ENV_PRESETS["variant_slip_shift"])
    model = slip_env.get_transition_model()
    s0 = encode_state(0, 0, 0)
    expected = {next_s: prob for prob, next_s, _, _ in model[s0][ACTION_UP]}

    n_trials = 4000
    counts: dict[int, int] = {next_s: 0 for next_s in expected}
    slip_env.reset(seed=2026)
    for _ in range(n_trials):
        slip_env.reset()  # keeps RNG stream advancing without re-seeding
        next_s, _, _, _, _ = slip_env.step(ACTION_UP)
        counts[next_s] += 1

    for next_s, expected_prob in expected.items():
        empirical_prob = counts[next_s] / n_trials
        assert abs(empirical_prob - expected_prob) < 0.025
