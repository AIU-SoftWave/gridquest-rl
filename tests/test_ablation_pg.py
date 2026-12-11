"""Focused tests for the Issue #7 REINFORCE baseline ablation script.

The script lives in ``experiments/`` (not an importable package), so it is
loaded directly from its file path.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "experiments" / "ablation_pg.py"


def _load_ablation_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ablation_pg", _SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ablation = _load_ablation_module()


def test_prepare_output_dir_accepts_a_temporary_directory(tmp_path: Path) -> None:
    output_dir = tmp_path / "nested" / "ablation_smoke"

    prepared_dir = ablation._prepare_output_dir(output_dir)

    assert prepared_dir == output_dir.resolve()
    assert prepared_dir.is_dir()


def test_prepare_output_dir_rejects_system_temporary_directory() -> None:
    output_dir = Path(tempfile.gettempdir()).resolve()

    with pytest.raises(SystemExit, match="must resolve inside"):
        ablation._prepare_output_dir(output_dir)


def test_prepare_output_dir_rejects_project_root() -> None:
    output_dir = Path(__file__).resolve().parents[1]

    with pytest.raises(SystemExit, match="must resolve inside"):
        ablation._prepare_output_dir(output_dir)


def test_prepare_output_dir_rejects_parent_traversal(tmp_path: Path) -> None:
    output_dir = tmp_path / ".." / "outside"

    with pytest.raises(SystemExit, match="parent traversal"):
        ablation._prepare_output_dir(output_dir)


def test_prepare_output_dir_rejects_symlink_escape(tmp_path: Path) -> None:
    output_dir = tmp_path / "outside"
    try:
        output_dir.symlink_to(Path("/etc"), target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Cannot create symlinks in this environment: {exc}")

    with pytest.raises(SystemExit, match="must resolve inside"):
        ablation._prepare_output_dir(output_dir)


def test_run_experiment_uses_a_fresh_agent_for_every_condition_and_seed() -> None:
    """Every run must be a new agent with zeroed theta and baseline."""
    records: list[dict[str, object]] = []
    instances: list[object] = []

    class RecordingAgent(ablation.ReinforceAgent):
        def train(self, env, seed, **kwargs):  # type: ignore[no-untyped-def]
            records.append(
                {
                    "seed": seed,
                    "use_baseline": self.use_baseline,
                    "theta_fresh": bool(np.all(self.theta == 0.0)),
                    "baseline_fresh": bool(np.all(self.baseline == 0.0)),
                }
            )
            return super().train(env, seed, **kwargs)

    def factory(use_baseline: bool) -> RecordingAgent:
        agent = RecordingAgent(use_baseline=use_baseline, n_episodes=1)
        # Keep a live reference so Python cannot recycle the object's address
        # before the identity check below.
        instances.append(agent)
        return agent

    curves, train_times = ablation.run_experiment(
        factory, ablation.CONDITIONS, episodes=1, final_window=1
    )

    expected_runs = len(ablation.TRAIN_SEEDS) * len(ablation.CONDITIONS)
    assert expected_runs == 10
    assert len(records) == expected_runs
    # Ten distinct live Python objects: no agent instance is reused between runs.
    assert len(instances) == expected_runs
    assert len({id(agent) for agent in instances}) == expected_runs
    assert all(record["theta_fresh"] for record in records)
    assert all(record["baseline_fresh"] for record in records)
    assert {record["seed"] for record in records} == set(ablation.TRAIN_SEEDS)

    for flag in ablation.CONDITIONS.values():
        matching = [record for record in records if record["use_baseline"] is flag]
        assert len(matching) == len(ablation.TRAIN_SEEDS)

    assert set(curves) == set(ablation.CONDITIONS)
    assert set(train_times) == set(ablation.CONDITIONS)
    for condition in ablation.CONDITIONS:
        assert set(curves[condition]) == set(ablation.TRAIN_SEEDS)
        assert all(curve.size == 1 for curve in curves[condition].values())


def test_condition_templates_differ_only_in_use_baseline() -> None:
    def factory(use_baseline: bool):
        return ablation.make_agent(use_baseline, n_episodes=5)

    templates = ablation.build_agent_templates(factory)
    ablation.verify_fairness(templates)

    assert templates["with_baseline"].use_baseline is True
    assert templates["without_baseline"].use_baseline is False
    for field in ablation.FAIRNESS_FIELDS:
        values = {getattr(agent, field) for agent in templates.values()}
        assert len(values) == 1


def test_verify_fairness_rejects_a_hyperparameter_mismatch() -> None:
    agents = {
        "with_baseline": ablation.ReinforceAgent(use_baseline=True, n_episodes=5),
        "without_baseline": ablation.ReinforceAgent(
            use_baseline=False, n_episodes=5, lr_policy=0.1
        ),
    }
    with pytest.raises(RuntimeError, match="lr_policy"):
        ablation.verify_fairness(agents)


def test_aggregate_and_summary_statistics_match_raw_curves() -> None:
    rng = np.random.default_rng(0)
    episodes = 7
    requested_window = 500
    curves = {
        condition: {
            seed: rng.normal(size=episodes).astype(np.float64)
            for seed in ablation.TRAIN_SEEDS
        }
        for condition in ablation.CONDITIONS
    }
    train_times = {
        condition: {seed: 0.1 for seed in ablation.TRAIN_SEEDS}
        for condition in ablation.CONDITIONS
    }
    templates = ablation.build_agent_templates(
        lambda use_baseline: ablation.make_agent(use_baseline, n_episodes=episodes)
    )

    stats = ablation.aggregate_curves(curves)
    for condition, per_seed in curves.items():
        matrix = np.stack([per_seed[seed] for seed in ablation.TRAIN_SEEDS])
        assert np.allclose(stats[condition]["mean"], matrix.mean(axis=0))
        assert np.allclose(stats[condition]["population_std"], matrix.std(axis=0))

    summary = ablation.build_summary(
        curves, train_times, templates, episodes, requested_window
    )

    # The requested window is clamped to the actual episode budget.
    assert summary["final_window_requested"] == requested_window
    assert summary["final_window_episodes"] == episodes
    assert summary["episodes_per_seed"] == episodes
    assert summary["training_seeds"] == list(ablation.TRAIN_SEEDS)
    assert "raw stochastic on-policy training returns" in summary["measurement_note"]

    for condition, per_seed in curves.items():
        condition_summary = summary["conditions"][condition]
        hyperparameters = condition_summary["hyperparameters"]
        assert set(hyperparameters) == {
            "lr_policy",
            "lr_baseline",
            "gamma",
            "entropy_coef",
            "entropy_coef_end",
            "n_episodes",
        }
        assert condition_summary["use_baseline"] is ablation.CONDITIONS[condition]

        final_means = [
            float(np.mean(per_seed[seed][-episodes:]))
            for seed in ablation.TRAIN_SEEDS
        ]
        all_returns = np.concatenate(
            [per_seed[seed] for seed in ablation.TRAIN_SEEDS]
        )
        assert np.allclose(
            condition_summary["final_window_mean_return_per_seed"], final_means
        )
        assert np.isclose(
            condition_summary["final_window_cross_seed_mean"], np.mean(final_means)
        )
        assert np.isclose(
            condition_summary["final_window_cross_seed_std_of_means"],
            np.std(final_means),
        )
        assert np.isclose(
            condition_summary["all_episodes_mean_return"], np.mean(all_returns)
        )
        assert np.isclose(
            condition_summary["pooled_std_all_episodes"], np.std(all_returns)
        )
