"""Unit tests for BaseAgent contract, seed utilities, and ExperimentConfig (Issue #2)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gridquest.agents import (
    DEFAULT_CONDITIONS,
    EVAL_EPISODES_PER_SEED,
    N_ACTIONS,
    N_STATES,
    TRAIN_SEEDS,
    BaseAgent,
    ExperimentConfig,
    make_eval_seed,
    make_rng,
    validate_policy,
    validate_train_metrics,
)


class _DummyUniformAgent(BaseAgent):
    """Minimal concrete BaseAgent used to verify the shared interface contract."""

    name = "dummy_uniform"

    def __init__(self) -> None:
        self._policy = np.full((N_STATES, N_ACTIONS), 1.0 / N_ACTIONS, dtype=np.float64)

    def train(self, env: Any, seed: int, **kwargs: Any) -> dict[str, Any]:
        rng = make_rng(seed)
        logits = rng.normal(size=(N_STATES, N_ACTIONS))
        shifted = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted)
        self._policy = probs / probs.sum(axis=1, keepdims=True)
        return {
            "train_time_sec": 0.01,
            "convergence_curve": [-5.0, 2.0, 10.0],
        }

    def select_action(
        self,
        state: int,
        greedy: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        if greedy:
            return int(np.argmax(self._policy[state]))
        generator = rng if rng is not None else make_rng()
        return int(generator.choice(N_ACTIONS, p=self._policy[state]))

    def get_policy(self) -> np.ndarray:
        return self._policy.copy()

    def save(self, path: Path) -> None:
        target = self._prepare_save_path(path)
        np.savez(target, policy=self._policy)

    def load(self, path: Path) -> None:
        with np.load(path) as data:
            self._policy = np.array(data["policy"], dtype=np.float64)


def test_base_agent_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        BaseAgent()  # type: ignore[abstract]

    class _IncompleteAgent(BaseAgent):
        name = "incomplete"

        def train(self, env: Any, seed: int, **kwargs: Any) -> dict[str, Any]:
            return {}

    with pytest.raises(TypeError):
        _IncompleteAgent()  # type: ignore[abstract]


def test_dummy_agent_contract_and_npz_roundtrip(tmp_path: Path) -> None:
    agent = _DummyUniformAgent()
    metrics = agent.train(env=None, seed=42)
    validate_train_metrics(metrics)

    policy = agent.get_policy()
    validate_policy(policy)

    # Greedy action is deterministic; stochastic action is reproducible with seed
    assert agent.select_action(0, greedy=True) == int(np.argmax(policy[0]))
    a1 = agent.select_action(0, greedy=False, rng=make_rng(777))
    a2 = agent.select_action(0, greedy=False, rng=make_rng(777))
    assert a1 == a2

    # Save into nested nonexistent directory and reload bit-for-bit
    ckpt_path = tmp_path / "nested" / "checkpoints" / "dummy.npz"
    agent.save(ckpt_path)
    assert ckpt_path.exists()

    reloaded = _DummyUniformAgent()
    reloaded.load(ckpt_path)
    assert np.array_equal(reloaded.get_policy(), policy)


def test_prepare_save_path_rejects_non_npz(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.npz"):
        BaseAgent._prepare_save_path(tmp_path / "model.pt")


def test_eval_seeds_unique_and_disjoint_from_train_seeds() -> None:
    assert len(TRAIN_SEEDS) == 5
    assert EVAL_EPISODES_PER_SEED == 100

    eval_seeds = [
        make_eval_seed(train_seed, ep_idx)
        for train_seed in TRAIN_SEEDS
        for ep_idx in range(EVAL_EPISODES_PER_SEED)
    ]
    assert len(eval_seeds) == 500
    assert len(set(eval_seeds)) == 500
    assert set(eval_seeds).isdisjoint(set(TRAIN_SEEDS))


def test_make_eval_seed_bounds_validation() -> None:
    assert make_eval_seed(42, 0) == 14_200
    assert make_eval_seed(42, 99) == 14_299

    with pytest.raises(ValueError):
        make_eval_seed(-1, 0)
    with pytest.raises(ValueError):
        make_eval_seed(42, -1)
    with pytest.raises(ValueError):
        make_eval_seed(42, EVAL_EPISODES_PER_SEED)
    with pytest.raises(ValueError):
        make_eval_seed(True, 0)
    with pytest.raises(ValueError):
        make_eval_seed(42, False)


def test_make_rng_reproducibility() -> None:
    r1 = make_rng(12345).random(5)
    r2 = make_rng(12345).random(5)
    assert np.array_equal(r1, r2)


def test_validate_policy_rejects_invalid_inputs() -> None:
    valid = np.full((N_STATES, N_ACTIONS), 0.25)
    validate_policy(valid)

    with pytest.raises(TypeError):
        validate_policy([[0.25] * N_ACTIONS] * N_STATES)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="shape"):
        validate_policy(np.ones((10, N_ACTIONS)))

    bad_neg = valid.copy()
    bad_neg[0] = [-0.5, 0.5, 0.5, 0.5]
    with pytest.raises(ValueError, match="non-negative"):
        validate_policy(bad_neg)

    bad_nan = valid.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_policy(bad_nan)

    bad_sum = valid.copy()
    bad_sum[0] = [0.5, 0.5, 0.5, 0.0]
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_policy(bad_sum)

    # Exact atol enforcement: 5e-6 error must fail atol=1e-6 (rtol=0.0)
    near_miss = valid.copy()
    near_miss[0] = [0.25 + 5e-6, 0.25, 0.25, 0.25]
    with pytest.raises(ValueError, match="exact atol"):
        validate_policy(near_miss, atol=1e-6)

    # Unreachable/terminal rows: default rejects zeroed rows, states=... restricts check
    partial = valid.copy()
    partial[287] = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_policy(partial)
    validate_policy(partial, states=range(287))


def test_validate_train_metrics_accepts_numpy_and_rejects_invalid_inputs() -> None:
    validate_train_metrics({"train_time_sec": 0.5, "convergence_curve": [1.0, 2.0]})
    validate_train_metrics(
        {
            "train_time_sec": np.float64(0.25),
            "convergence_curve": [np.float32(-1.5), np.int64(3)],
        }
    )
    validate_train_metrics(
        {
            "train_time_sec": np.int64(0),
            "convergence_curve": np.array([-2.0, 4.5, 10.0], dtype=np.float64),
        }
    )

    with pytest.raises(TypeError):
        validate_train_metrics("not_a_dict")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="train_time_sec"):
        validate_train_metrics({"convergence_curve": [1.0]})

    with pytest.raises(ValueError, match="train_time_sec"):
        validate_train_metrics({"train_time_sec": -1.0, "convergence_curve": [1.0]})

    with pytest.raises(ValueError, match="train_time_sec"):
        validate_train_metrics({"train_time_sec": True, "convergence_curve": [1.0]})

    with pytest.raises(ValueError, match="train_time_sec"):
        validate_train_metrics({"train_time_sec": np.bool_(True), "convergence_curve": [1.0]})

    with pytest.raises(ValueError, match="convergence_curve"):
        validate_train_metrics({"train_time_sec": 1.0})

    with pytest.raises(ValueError, match="non-empty"):
        validate_train_metrics({"train_time_sec": 1.0, "convergence_curve": []})

    with pytest.raises(ValueError, match="non-empty"):
        validate_train_metrics({"train_time_sec": 1.0, "convergence_curve": np.array([])})

    with pytest.raises(ValueError, match="1D"):
        validate_train_metrics({"train_time_sec": 1.0, "convergence_curve": np.ones((2, 2))})

    with pytest.raises(ValueError, match="convergence_curve"):
        validate_train_metrics({"train_time_sec": 1.0, "convergence_curve": [1.0, float("nan")]})

    with pytest.raises(ValueError, match="NaN"):
        validate_train_metrics(
            {"train_time_sec": 1.0, "convergence_curve": np.array([1.0, np.nan])}
        )


def test_experiment_config_defaults_immutability_and_validation() -> None:
    cfg = ExperimentConfig()
    assert cfg.train_seeds == TRAIN_SEEDS
    assert cfg.eval_episodes_per_seed == EVAL_EPISODES_PER_SEED
    assert cfg.gamma == 0.99
    assert cfg.conditions == DEFAULT_CONDITIONS
    assert cfg.output_dir == Path("experiments")

    with pytest.raises(FrozenInstanceError):
        cfg.gamma = 0.95  # type: ignore[misc]

    with pytest.raises(ValueError, match="non-empty"):
        ExperimentConfig(train_seeds=())
    with pytest.raises(ValueError, match="duplicates"):
        ExperimentConfig(train_seeds=(42, 42))
    with pytest.raises(ValueError, match="eval_episodes_per_seed"):
        ExperimentConfig(eval_episodes_per_seed=0)
    with pytest.raises(ValueError, match="gamma"):
        ExperimentConfig(gamma=1.5)
    with pytest.raises(ValueError, match="conditions"):
        ExperimentConfig(conditions=())
