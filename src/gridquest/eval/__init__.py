"""GridQuest-RL evaluation and robustness benchmark package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gridquest.eval.evaluate import (
        DEFAULT_AGENT_SPECS,
        RAW_EPISODE_COLUMNS,
        SUMMARY_COLUMNS,
        AgentSpec,
        evaluate_frozen_agent,
        format_baseline_summary_markdown,
        run_baseline_suite,
        summarize_baseline_results,
    )
    from gridquest.eval.robustness import (
        ROBUSTNESS_SUMMARY_COLUMNS,
        compute_ci95,
        evaluate_with_freeze_guard,
        format_robustness_summary_markdown,
        run_robustness_suite,
        summarize_robustness_results,
        validate_single_factor_variants,
    )

__all__ = [
    "AgentSpec",
    "DEFAULT_AGENT_SPECS",
    "RAW_EPISODE_COLUMNS",
    "ROBUSTNESS_SUMMARY_COLUMNS",
    "SUMMARY_COLUMNS",
    "compute_ci95",
    "evaluate_frozen_agent",
    "evaluate_with_freeze_guard",
    "format_baseline_summary_markdown",
    "format_robustness_summary_markdown",
    "run_baseline_suite",
    "run_robustness_suite",
    "summarize_baseline_results",
    "summarize_robustness_results",
    "validate_single_factor_variants",
]

_EVALUATE_EXPORTS: frozenset[str] = frozenset(
    {
        "AgentSpec",
        "DEFAULT_AGENT_SPECS",
        "RAW_EPISODE_COLUMNS",
        "SUMMARY_COLUMNS",
        "evaluate_frozen_agent",
        "format_baseline_summary_markdown",
        "run_baseline_suite",
        "summarize_baseline_results",
    }
)

_ROBUSTNESS_EXPORTS: frozenset[str] = frozenset(
    {
        "ROBUSTNESS_SUMMARY_COLUMNS",
        "compute_ci95",
        "evaluate_with_freeze_guard",
        "format_robustness_summary_markdown",
        "run_robustness_suite",
        "summarize_robustness_results",
        "validate_single_factor_variants",
    }
)


def __getattr__(name: str) -> Any:
    if name in _EVALUATE_EXPORTS:
        from gridquest.eval import evaluate

        return getattr(evaluate, name)
    if name in _ROBUSTNESS_EXPORTS:
        from gridquest.eval import robustness

        return getattr(robustness, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
