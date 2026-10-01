"""Command-line interface for the Phase 1 foundation."""

import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import httpx
import typer

from . import __version__
from .config import ConfigLoadError, load_config
from .dataset import DatasetLoadError, load_dataset
from .engine import evaluate_dataset
from .metrics import METRIC_REQUIREMENTS, MetricValidationError, validate_metric_dependencies
from .models import SampleEvaluation
from .providers import LiquidDecisionProvider, OpenRouterJevProvider
from .providers.groq_judge import GroqJudgeProvider, JudgeProviderError
from .providers.base import DecisionProviderError
from .reports import write_reports

app = typer.Typer(help="Evaluate an existing RAG system's dataset.", no_args_is_help=True)

EXAMPLE_DATASET = (
    '{"id":"001","question":"What is the refund policy?",'
    '"answer":"Customers can request a refund within 30 days.",'
    '"contexts":["Customers can request a refund within 30 days of purchase."],'
    '"reference_answer":"Customers can request a refund within 30 days.",'
    '"reference_contexts":["Customers can request a refund within 30 days of purchase."],'
    '"metadata":{"category":"policy"}}\n'
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"rageval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
    ),
) -> None:
    """Run RAG dataset validation and evaluation locally with configured model APIs."""
    del version


@app.command()
def init() -> None:
    """Create a starter configuration and example dataset in the current directory."""
    root = Path.cwd()
    config_path = root / "rageval.yaml"
    dataset_path = root / "data" / "evaluation.jsonl"
    if config_path.exists() or dataset_path.exists():
        existing = [str(path.relative_to(root)) for path in (config_path, dataset_path) if path.exists()]
        typer.echo(f"Refusing to overwrite existing file(s): {', '.join(existing)}", err=True)
        raise typer.Exit(code=1)

    config_path.write_text(
        """dataset:\n  path: ./data/evaluation.jsonl\n\nmetrics:\n  - context_relevance\n  - context_recall\n  - contextual_precision\n  - faithfulness\n  - answer_relevance\n  - answer_correctness\n\nmodels:\n  decision:\n    provider: liquid\n    model: d1:free\n  judge:\n    provider: groq\n    model: openai/gpt-oss-120b\n\nevaluation:\n  strategy: adaptive\n  escalation:\n    confidence_threshold: 0.85\n\nexecution:\n  concurrency: 8\n  max_retries: 2\n\noutput:\n  directory: ./reports\n  formats:\n    - csv\n    - json\n    - markdown\n""",
        encoding="utf-8",
    )
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(EXAMPLE_DATASET, encoding="utf-8")
    typer.echo(f"Created {config_path} and {dataset_path}")


@app.command()
def validate(dataset: Path = typer.Argument(..., exists=False, dir_okay=False)) -> None:
    """Validate a JSONL or CSV evaluation dataset without making model calls."""
    try:
        loaded = load_dataset(dataset)
    except DatasetLoadError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Valid dataset: {dataset} ({len(loaded.samples)} samples)")


@app.command()
def run(config: Path = typer.Argument(..., exists=False, dir_okay=False)) -> None:
    """Evaluate a dataset and write local reports."""
    try:
        run_directory, summary = asyncio.run(run_config(config))
    except (
        ConfigLoadError,
        DatasetLoadError,
        MetricValidationError,
        DecisionProviderError,
        JudgeProviderError,
        OSError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("RAG Evaluation")
    typer.echo("──────────────")
    typer.echo(f"Samples: {summary['samples']}")
    typer.echo("")
    for metric, result in summary["metrics"].items():
        score = result["average_score"]
        display = "N/A" if score is None else f"{score:.1%}"
        label = metric.replace("_", " ").title()
        typer.echo(f"{label:<22} {display:>7}")
    evaluation = summary["evaluation"]
    path_cases = evaluation["decision_model_cases"] + evaluation["llm_judge_cases"]
    decision_rate = evaluation["decision_model_cases"] / path_cases if path_cases else 0.0
    judge_rate = evaluation["llm_judge_cases"] / path_cases if path_cases else 0.0
    typer.echo("")
    typer.echo(f"Decision model       {decision_rate:>7.1%}")
    typer.echo(f"LLM judge            {judge_rate:>7.1%}")
    typer.echo(f"Escalation rate      {evaluation['escalation_rate']:>7.1%}")
    cost = summary["cost"]["estimated_total_usd"]
    typer.echo(f"Estimated cost       ${cost:.4f}" if cost is not None else "Estimated cost       unavailable")
    typer.echo(f"Errors               {summary['errors']}")
    typer.echo(f"Skipped metrics      {summary['skipped_metrics']['count']}")
    typer.echo("")
    typer.echo(f"Reports: {run_directory}")
    if summary["errors"]:
        raise typer.Exit(code=1)


async def run_config(config_path: str | Path) -> tuple[Path, dict]:
    """Load inputs, initialize configured providers, evaluate, and report."""
    config = load_config(config_path)
    dataset = load_dataset(config.dataset.path)
    skips = validate_metric_dependencies(dataset.samples, config.metrics)
    has_evaluable_metrics = len(skips) < len(dataset.samples) * len(config.metrics)
    if not has_evaluable_metrics:
        skipped_by_id: dict[str, list] = {sample.id: [] for sample in dataset.samples}
        for item in skips:
            skipped_by_id[item.sample_id].append({"metric": item.metric, "reason": item.reason})
        evaluations = [
            SampleEvaluation(id=sample.id, results=[], skipped=skipped_by_id[sample.id])
            for sample in dataset.samples
        ]
    else:
        async with httpx.AsyncClient(timeout=60.0) as client:
            if config.models.decision.provider == "liquid":
                decision_provider = LiquidDecisionProvider(
                    model=config.models.decision.model,
                    max_retries=config.execution.max_retries,
                    client=client,
                )
            else:
                decision_provider = OpenRouterJevProvider(
                    model=config.models.decision.model,
                    max_retries=config.execution.max_retries,
                    client=client,
                )
            judge_provider = (
                GroqJudgeProvider(
                    model=config.models.judge.model,
                    max_retries=config.execution.max_retries,
                    client=client,
                )
                if os.getenv("GROQ_API_KEY")
                else None
            )
            evaluations = await evaluate_dataset(
                dataset.samples,
                config.metrics,
                decision_provider,
                judge_provider,
                concurrency=config.execution.concurrency,
                confidence_threshold=config.evaluation.escalation.confidence_threshold,
            )
    return write_reports(evaluations, len(dataset.samples), config)


@app.command()
def metrics() -> None:
    """List supported metrics and their required input fields."""
    for metric, fields in METRIC_REQUIREMENTS.items():
        typer.echo(f"{metric}: {', '.join(fields)}")


if __name__ == "__main__":
    app()
