"""Python SDK for evaluating outputs from existing RAG systems."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

__version__ = "0.1.0"


@dataclass(frozen=True)
class EvaluationRun:
	summary: dict[str, Any]
	report_directory: Path


async def evaluate(config: str | Path = "rageval.yaml") -> EvaluationRun:
	"""Evaluate the configured dataset and write local reports asynchronously."""
	from .cli import run_config

	report_directory, summary = await run_config(config)
	return EvaluationRun(summary=summary, report_directory=report_directory)


__all__ = ["EvaluationRun", "__version__", "evaluate"]