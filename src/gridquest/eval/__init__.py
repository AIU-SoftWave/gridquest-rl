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

__all__ = [
    "AgentSpec",
    "DEFAULT_AGENT_SPECS",
    "RAW_EPISODE_COLUMNS",
    "SUMMARY_COLUMNS",
    "evaluate_frozen_agent",
    "format_baseline_summary_markdown",
    "run_baseline_suite",
    "summarize_baseline_results",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from gridquest.eval import evaluate

        return getattr(evaluate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
