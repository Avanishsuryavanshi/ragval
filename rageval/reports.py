"""Local report aggregation and file output."""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import MetricResult, RagevalConfig, SampleEvaluation

RESULT_COLUMNS = [
    "id",
    "metric",
    "score",
    "decision",
    "confidence",
    "evaluator",
    "provider",
    "model",
    "escalated",
    "failure_type",
    "reason",
    "error_stage",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "status",
    "decision_model_provider",
    "decision_model",
    "decision_model_decision",
    "decision_model_score",
    "decision_model_confidence",
    "decision_model_probabilities",
    "decision_model_answer_type",
    "decision_input_tokens",
    "decision_output_tokens",
    "decision_cost_usd",
]
FAILURE_COLUMNS = [
    "id",
    "metric",
    "failure_type",
    "score",
    "reason",
    "evidence",
    "evaluator",
    "escalated",
]
METRIC_LABELS = {
    "context_relevance": "Context relevance",
    "context_recall": "Context recall",
    "contextual_precision": "Contextual precision",
    "faithfulness": "Faithfulness",
    "answer_relevance": "Answer relevance",
    "answer_correctness": "Answer correctness",
}


def build_summary(
    evaluations: list[SampleEvaluation], sample_count: int, config: RagevalConfig
) -> dict[str, Any]:
    results = [result for evaluation in evaluations for result in evaluation.results]
    successful = [result for result in results if result.status == "success"]
    metric_summaries: dict[str, dict[str, int | float | None]] = {}

    for metric in config.metrics:
        metric_results = [result for result in results if result.metric == metric]
        metric_successes = [result for result in metric_results if result.status == "success"]
        metric_skips = sum(
            1 for evaluation in evaluations for skipped in evaluation.skipped if skipped.metric == metric
        )
        scores = [result.score for result in metric_successes if result.score is not None]
        metric_summaries[metric] = {
            "average_score": sum(scores) / len(scores) if scores else None,
            "evaluated": len(metric_successes),
            "skipped": metric_skips,
            "errors": sum(1 for result in metric_results if result.status == "error"),
        }

    decision_model_cases = sum(1 for result in successful if result.evaluator == "decision_model")
    judge_cases = sum(1 for result in successful if result.evaluator == "llm_judge")
    escalated = sum(1 for result in results if result.escalated)
    skipped_rows = [
        {"id": evaluation.id, "metric": item.metric, "reason": item.reason}
        for evaluation in evaluations
        for item in evaluation.skipped
    ]
    errors = sum(1 for result in results if result.status == "error")

    decision_calls = [evaluation for evaluation in evaluations if evaluation.decision_provider]
    judge_results = [result for result in results if result.evaluator == "llm_judge"]
    known_costs = [
        evaluation.decision_cost_usd
        for evaluation in decision_calls
    ] + [result.cost_usd for result in judge_results if result.status == "success"]
    has_decision_errors = any(
        result.status == "error"
        and result.error_stage in ("decision_provider", "decision_response")
        for result in results
    )
    has_judge_errors = any(
        result.status == "error" and result.error_stage == "judge" for result in results
    )
    cost_is_known = bool(decision_calls or judge_results) and all(
        cost is not None for cost in known_costs
    ) and not has_decision_errors and not has_judge_errors
    estimated_cost = sum(cost for cost in known_costs if cost is not None) if cost_is_known else None
    judge_successes = [result for result in judge_results if result.status == "success"]

    def usage_total(values: list[int | None], has_calls: bool, has_errors: bool) -> int | None:
        if not has_calls or has_errors or any(value is None for value in values):
            return None
        return sum(value or 0 for value in values)

    attempted_results = len(results)
    skipped_count = len(skipped_rows)
    successful_count = len(successful)
    consistent_counts = successful_count + errors + skipped_count


    return {
        "samples": sample_count,
        "metrics": metric_summaries,
        "evaluation": {
            "requested_metric_cases": sample_count * len(config.metrics),
            "evaluated_cases": successful_count,
            "error_cases": errors,
            "skipped_cases": skipped_count,
            "accounted_metric_cases": consistent_counts,
            "unaccounted_metric_cases": max(sample_count * len(config.metrics) - consistent_counts, 0),
            "decision_model_cases": decision_model_cases,
            "llm_judge_cases": judge_cases,
            "decision_model_calls": len(decision_calls),
            "escalated_cases": escalated,
            "escalation_rate": escalated / attempted_results if attempted_results else 0.0,
            "decision_model_errors": sum(
                1
                for result in results
                if result.status == "error"
                and result.error_stage in ("decision_provider", "decision_response")
            ),
            "llm_judge_errors": sum(
                1 for result in results if result.status == "error" and result.error_stage == "judge"
            ),
        },
        "cost": {"estimated_total_usd": estimated_cost},
        "usage": {
            "decision_input_tokens": usage_total(
                [evaluation.decision_input_tokens for evaluation in decision_calls],
                bool(decision_calls),
                has_decision_errors,
            ),
            "decision_output_tokens": usage_total(
                [evaluation.decision_output_tokens for evaluation in decision_calls],
                bool(decision_calls),
                has_decision_errors,
            ),
            "judge_input_tokens": usage_total(
                [result.input_tokens for result in judge_successes],
                bool(judge_successes),
                has_judge_errors,
            ),
            "judge_output_tokens": usage_total(
                [result.output_tokens for result in judge_successes],
                bool(judge_successes),
                has_judge_errors,
            ),
        },
        "errors": errors,
        "skipped_metrics": {"count": len(skipped_rows), "items": skipped_rows},
        "models": {
            "decision": {"provider": config.models.decision.provider, "model": config.models.decision.model},
            "judge": {"provider": config.models.judge.provider, "model": config.models.judge.model},
            "observed_decision": sorted(
                [
                    {"provider": provider, "model": model}
                    for provider, model in {
                        (evaluation.decision_provider, evaluation.decision_model)
                        for evaluation in evaluations
                        if evaluation.decision_provider is not None
                        and evaluation.decision_model is not None
                    }
                ],
                key=lambda item: (item["provider"], item["model"]),
            ),
        },
    }


def write_reports(
    evaluations: list[SampleEvaluation], sample_count: int, config: RagevalConfig
) -> tuple[Path, dict[str, Any]]:
    """Write configured local report formats into a unique run directory."""
    output_directory = _new_run_directory(config.output.directory)
    summary = build_summary(evaluations, sample_count, config)
    formats = set(config.output.formats)
    rows = [result for evaluation in evaluations for result in evaluation.results]

    if "csv" in formats:
        _write_results_csv(output_directory / "results.csv", evaluations)
        _write_failures_csv(output_directory / "failures.csv", rows)
    if "json" in formats:
        (output_directory / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if "markdown" in formats:
        (output_directory / "report.md").write_text(
            _build_markdown(summary, rows, config), encoding="utf-8"
        )
    return output_directory, summary


def _new_run_directory(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    base_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    candidate = parent / base_name
    suffix = 1
    while candidate.exists():
        candidate = parent / f"{base_name}_{suffix:03d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def _write_results_csv(path: Path, evaluations: list[SampleEvaluation]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for evaluation in evaluations:
            for result_index, result in enumerate(evaluation.results):
                writer.writerow(
                    {
                        "id": result.id,
                        "metric": result.metric,
                        "score": result.score,
                        "decision": result.decision,
                        "confidence": result.confidence,
                        "evaluator": result.evaluator,
                        "provider": result.provider,
                        "model": result.model,
                        "escalated": result.escalated,
                        "failure_type": result.failure_type,
                        "reason": result.reason,
                        "error_stage": result.error_stage,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "cost_usd": result.cost_usd,
                        "status": result.status,
                        "decision_model_provider": result.decision_model_provider,
                        "decision_model": result.decision_model,
                        "decision_model_decision": result.decision_model_decision,
                        "decision_model_score": result.decision_model_score,
                        "decision_model_confidence": result.decision_model_confidence,
                        "decision_model_probabilities": (
                            json.dumps(result.decision_model_probabilities, ensure_ascii=False)
                            if result.decision_model_probabilities is not None
                            else None
                        ),
                        "decision_model_answer_type": result.decision_model_answer_type,
                        "decision_input_tokens": (
                            evaluation.decision_input_tokens if result_index == 0 else None
                        ),
                        "decision_output_tokens": (
                            evaluation.decision_output_tokens if result_index == 0 else None
                        ),
                        "decision_cost_usd": (
                            evaluation.decision_cost_usd if result_index == 0 else None
                        ),
                    }
                )


def _write_failures_csv(path: Path, results: list[MetricResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FAILURE_COLUMNS)
        writer.writeheader()
        for result in results:
            if result.status != "success" or result.score is None or result.score >= 1.0:
                continue
            writer.writerow(
                {
                    "id": result.id,
                    "metric": result.metric,
                    "failure_type": result.failure_type,
                    "score": result.score,
                    "reason": result.reason,
                    "evidence": json.dumps(
                        [item.model_dump() for item in result.evidence], ensure_ascii=False
                    ),
                    "evaluator": result.evaluator,
                    "escalated": result.escalated,
                }
            )


def _build_markdown(
    summary: dict[str, Any], results: list[MetricResult], config: RagevalConfig
) -> str:
    lines = [
        "# RAG Evaluation Report",
        "",
        "## Dataset",
        "",
        f"- Samples: {summary['samples']}",
        f"- Path: `{_markdown_inline(str(config.dataset.path))}`",
        "",
        "## Metric Results",
        "",
        "| Metric | Average | Evaluated | Skipped | Errors |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric in config.metrics:
        values = summary["metrics"][metric]
        average = values["average_score"]
        display = "N/A" if average is None else f"{average:.1%}"
        lines.append(
            f"| {METRIC_LABELS[metric]} | {display} | {values['evaluated']} | "
            f"{values['skipped']} | {values['errors']} |"
        )

    evaluation = summary["evaluation"]
    total_path_cases = evaluation["decision_model_cases"] + evaluation["llm_judge_cases"]
    decision_rate = evaluation["decision_model_cases"] / total_path_cases if total_path_cases else 0.0
    judge_rate = evaluation["llm_judge_cases"] / total_path_cases if total_path_cases else 0.0
    cost = summary["cost"]["estimated_total_usd"]
    lines.extend(
        [
            "",
            "## Evaluation Path",
            "",
            f"- Decision model accepted: {evaluation['decision_model_cases']} ({decision_rate:.1%})",
            f"- LLM judge accepted: {evaluation['llm_judge_cases']} ({judge_rate:.1%})",
            f"- Escalation rate: {evaluation['escalation_rate']:.1%}",
            f"- Decision provider errors: {evaluation['decision_model_errors']}",
            f"- Judge errors: {evaluation['llm_judge_errors']}",
            f"- Metric count reconciliation: {evaluation['accounted_metric_cases']} accounted / "
            f"{evaluation['requested_metric_cases']} requested",
            f"- Estimated cost: ${cost:.6f}" if cost is not None else "- Estimated cost unavailable",
            "",
            "## Non-perfect Metric Outcomes",
            "",
            "These are evaluated quality scores below 1.0, not framework execution errors.",
            "",
        ]
    )
    failures = [
        result for result in results
        if result.status == "success" and result.score is not None and result.score < 1.0
    ]
    if failures:
        for result in failures[:10]:
            reason = result.reason or "No explanation returned."
            lines.append(
                f"- `{_markdown_inline(result.id)}` / `{result.metric}`: {result.decision} "
                f"(score {result.score:.2f}); {_markdown_inline(reason)}"
            )
    else:
        lines.append("No non-perfect metric outcomes.")

    lines.extend(["", "## Errors and Skipped Metrics", ""])
    errors = [result for result in results if result.status == "error"]
    lines.append(f"- Errors: {len(errors)}")
    for result in errors[:10]:
        lines.append(
            f"- `{_markdown_inline(result.id)}` / `{result.metric}` "
            f"({result.error_stage or 'unknown stage'}): "
            f"{_markdown_inline(result.error or 'No error detail available.') }"
        )
    skips = summary["skipped_metrics"]["items"]
    lines.append(f"- Skipped metrics: {len(skips)}")
    for skipped in skips[:10]:
        lines.append(
            f"- `{_markdown_inline(skipped['id'])}` / `{skipped['metric']}`: "
            f"{_markdown_inline(skipped['reason'])}"
        )
    lines.extend(
        [
            "",
            "## Configuration",
            "",
            f"- Decision model: `{config.models.decision.provider}/{config.models.decision.model}`",
            f"- Judge model: `{config.models.judge.provider}/{config.models.judge.model}`",
            f"- Strategy: `{config.evaluation.strategy}`",
            f"- Confidence threshold: `{config.evaluation.escalation.confidence_threshold}` "
            "(routing threshold; calibrate on representative labeled data)",
            "",
        ]
    )
    return "\n".join(lines)


def _markdown_inline(value: str) -> str:
    return " ".join(value.replace("|", "\\|").replace("`", "\\`").splitlines())