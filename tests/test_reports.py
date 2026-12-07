import csv
import json

from rageval.models import EvaluationSample, MetricResult, RagevalConfig, SampleEvaluation
from rageval.reports import FAILURE_COLUMNS, RESULT_COLUMNS, build_summary, write_reports


def config(tmp_path):
    return RagevalConfig.model_validate(
        {
            "dataset": {"path": str(tmp_path / "data.jsonl")},
            "metrics": ["faithfulness", "context_recall", "contextual_precision"],
            "output": {"directory": str(tmp_path / "reports")},
        }
    )


def sample():
    return EvaluationSample.model_validate(
        {"id": "a", "question": "Q", "answer": "A", "contexts": []}
    )


def result(metric="faithfulness", score=0.5, status="success"):
    return MetricResult(
        id="a",
        metric=metric,
        decision="partially_supported" if status == "success" else None,
        score=score if status == "success" else None,
        evaluator="decision_model",
        provider="openrouter",
        model="typesafe/jev",
        status=status,
        error="AuthenticationError" if status == "error" else None,
    )


def test_summary_averages_successes_and_counts_skip_and_error(tmp_path):
    record = SampleEvaluation(
        id="a",
        results=[result(), result(status="error")],
        skipped=[{"metric": "context_recall", "reason": "context_recall requires reference_contexts"}],
    )

    summary = build_summary([record], 1, config(tmp_path))

    assert summary["metrics"]["faithfulness"]["average_score"] == 0.5
    assert summary["metrics"]["faithfulness"]["evaluated"] == 1
    assert summary["metrics"]["faithfulness"]["errors"] == 1
    assert summary["metrics"]["context_recall"]["skipped"] == 1
    assert summary["errors"] == 1
    assert "cost" not in summary


def test_reports_write_requested_files_with_readable_csv_and_no_secrets(tmp_path):
    settings = config(tmp_path)
    evaluation = SampleEvaluation(
        id="a",
        results=[
            result(),
            MetricResult(
                id="a",
                metric="contextual_precision",
                decision="mixed_ranking",
                score=0.5,
                evaluator="decision_model",
                provider="liquid",
                model="d1:free",
            ),
            MetricResult(
                id="a",
                metric="context_relevance",
                decision="strongly_relevant",
                score=0.9986,
                evaluator="decision_model",
                provider="liquid",
                model="d1:free",
            ),
            MetricResult(
                id="a",
                metric="faithfulness",
                decision="unsupported",
                score=0.0,
                evaluator="decision_model",
                provider="liquid",
                model="d1:free",
            ),
        ],
        skipped=[{"metric": "context_recall", "reason": "requires reference_contexts"}],
        decision_provider="liquid",
        decision_model="d1:free",
        decision_input_tokens=44,
        decision_output_tokens=12,
        decision_cost_usd=0.0004,
    )

    output, summary = write_reports([evaluation], 1, settings)

    assert set(path.name for path in output.iterdir()) == {
        "results.csv",
        "failures.csv",
        "summary.json",
        "report.md",
    }
    with (output / "results.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == RESULT_COLUMNS
    assert rows[0]["score"] == "0.5"
    assert [row["decision_input_tokens"] for row in rows] == ["44", "44", "44", "44"]
    assert [row["decision_cost_usd"] for row in rows] == ["0.0004", "0.0004", "0.0004", "0.0004"]
    with (output / "failures.csv").open(encoding="utf-8", newline="") as file:
        failures = list(csv.DictReader(file))
    assert list(failures[0]) == FAILURE_COLUMNS
    assert len(failures) == 1
    assert failures[0]["id"] == "a"
    assert failures[0]["metric"] == "faithfulness"
    assert failures[0]["failure_type"] == ""
    assert failures[0]["score"] == "0.0"
    json_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert json_summary == summary
    assert json_summary["results"][0]["reason"] is None
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "USD cost is omitted; consult each provider dashboard" in markdown
    assert "requires reference_contexts" in markdown
    assert "API_KEY" not in markdown


def test_run_directory_is_unique(tmp_path):
    settings = config(tmp_path)
    first, _ = write_reports([], 0, settings)
    second, _ = write_reports([], 0, settings)

    assert first != second
    assert first.is_dir()
    assert second.is_dir()


def test_markdown_preserves_near_perfect_scores_and_explains_decision_model_reason_absence(tmp_path):
    evaluation = SampleEvaluation(
        id="near-perfect",
        results=[result(score=0.998866)],
    )

    output, _ = write_reports([evaluation], 1, config(tmp_path))
    markdown = (output / "report.md").read_text(encoding="utf-8")

    assert "(score 0.9989)" in markdown
    assert "No provider reason is available." in markdown


def test_missing_decision_usage_and_cost_remain_unavailable_in_summary_and_reports(tmp_path):
    evaluation = SampleEvaluation(
        id="usage-missing",
        results=[result(score=1.0)],
        decision_provider="liquid",
        decision_model="d1:free",
        decision_input_tokens=None,
        decision_output_tokens=None,
        decision_cost_usd=None,
    )
    output, summary = write_reports([evaluation], 1, config(tmp_path))

    assert summary["usage"]["decision_input_tokens"] is None
    assert summary["usage"]["decision_output_tokens"] is None
    assert "cost" not in summary
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "USD cost is omitted; consult each provider dashboard" in markdown


def test_configured_model_pricing_is_consistent_across_report_formats(tmp_path):
    settings = RagevalConfig.model_validate(
        {
            "dataset": {"path": str(tmp_path / "data.jsonl")},
            "metrics": ["context_relevance", "faithfulness"],
            "output": {"directory": str(tmp_path / "reports")},
            "pricing": {
                "models": [
                    {
                        "provider": "liquid",
                        "model": "d1:free",
                        "input_usd_per_million_tokens": 2.0,
                        "output_usd_per_million_tokens": 4.0,
                    },
                    {
                        "provider": "groq",
                        "model": "openai/gpt-oss-120b",
                        "input_usd_per_million_tokens": 1.0,
                        "output_usd_per_million_tokens": 2.0,
                    },
                ]
            },
        }
    )
    evaluation = SampleEvaluation(
        id="priced",
        results=[
            MetricResult(
                id="priced", metric="context_relevance", decision="strongly_relevant",
                score=0.95, evaluator="decision_model", provider="liquid", model="d1:free",
                reason="Liquid explanation", decision_model_reason="Liquid explanation",
                decision_model_evidence=[{"claim": "claim", "support": "source"}],
            ),
            MetricResult(
                id="priced", metric="faithfulness", decision="partially_supported",
                score=0.5, evaluator="llm_judge", provider="groq",
                model="openai/gpt-oss-120b", reason="Groq reason",
                input_tokens=500, output_tokens=100,
            ),
        ],
        decision_provider="liquid", decision_model="d1:free",
        decision_input_tokens=1000, decision_output_tokens=250,
    )

    output, summary = write_reports([evaluation], 1, settings)

    # (1000*2 + 250*4 + 500*1 + 100*2) / 1,000,000
    assert "cost" not in summary
    with (output / "results.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["decision_cost_usd"] == ""
    assert rows[1]["cost_usd"] == ""
    assert rows[0]["decision_model_reason"] == "Liquid explanation"
    assert json.loads(rows[0]["decision_model_evidence"])[0]["claim"] == "claim"
    summary_json = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["results"][0]["reason"] == "Liquid explanation"
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "USD cost is omitted; consult each provider dashboard" in markdown
    assert "Liquid explanation" in markdown
    assert '"claim": "claim"' in markdown


def test_csv_and_markdown_preserve_final_probabilities_and_separate_usage(tmp_path):
    evaluation = SampleEvaluation(
        id="usage",
        results=[
            MetricResult(
                id="usage", metric="faithfulness", decision="fully_supported",
                score=1.0, probabilities={"fully_supported": 0.98, "unsupported": 0.02},
                evaluator="llm_judge", provider="groq", model="openai/gpt-oss-120b",
                input_tokens=10, output_tokens=3, escalated=True,
                decision_model_provider="liquid", decision_model="d1:free",
            )
        ],
        decision_provider="liquid", decision_model="d1:free",
        decision_input_tokens=44, decision_output_tokens=0,
    )
    output, _ = write_reports([evaluation], 1, config(tmp_path))

    with (output / "results.csv").open(encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file))
    assert json.loads(row["probabilities"]) == {"fully_supported": 0.98, "unsupported": 0.02}

    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "10/3" in markdown
    assert "44/0" in markdown


def test_report_reconciles_success_error_skip_and_failed_escalation(tmp_path):
    settings = RagevalConfig.model_validate(
        {
            "dataset": {"path": str(tmp_path / "data.jsonl")},
            "metrics": ["faithfulness", "context_recall", "contextual_precision"],
            "output": {"directory": str(tmp_path / "reports")},
        }
    )
    success = result(score=0.75)
    failure = MetricResult(
        id="a",
        metric="contextual_precision",
        decision=None,
        score=None,
        evaluator="llm_judge",
        provider="groq",
        model="openai/gpt-oss-120b",
        status="error",
        escalated=True,
        error="GroqTransientError",
        error_stage="judge",
        decision_model_provider="liquid",
        decision_model="d1:free",
        decision_model_decision="mixed_ranking",
        decision_model_score=0.5,
        decision_model_confidence=0.4,
    )
    evaluation = SampleEvaluation(
        id="a",
        results=[success, failure],
        skipped=[{"metric": "context_recall", "reason": "requires reference_contexts"}],
    )

    summary = build_summary([evaluation], 1, settings)

    assert summary["metrics"]["faithfulness"]["average_score"] == 0.75
    assert summary["metrics"]["faithfulness"]["errors"] == 0
    assert summary["metrics"]["context_recall"]["skipped"] == 1
    assert summary["metrics"]["contextual_precision"]["errors"] == 1
    assert summary["evaluation"]["requested_metric_cases"] == 3
    assert summary["evaluation"]["accounted_metric_cases"] == 3
    assert summary["evaluation"]["unaccounted_metric_cases"] == 0
    assert summary["evaluation"]["escalated_cases"] == 1
    assert summary["evaluation"]["llm_judge_errors"] == 1
    assert summary["errors"] == 1
    assert "cost" not in summary
    output, _ = write_reports([evaluation], 1, settings)
    with (output / "results.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    error_row = next(row for row in rows if row["status"] == "error")
    assert error_row["error"] == "GroqTransientError"


def test_empty_dataset_and_all_error_dataset_reports_do_not_invent_scores(tmp_path):
    settings = RagevalConfig.model_validate(
        {
            "dataset": {"path": str(tmp_path / "data.jsonl")},
            "metrics": ["faithfulness", "answer_relevance"],
            "output": {"directory": str(tmp_path / "reports")},
        }
    )
    empty = build_summary([], 0, settings)
    assert empty["metrics"]["faithfulness"]["average_score"] is None
    assert empty["evaluation"]["requested_metric_cases"] == 0
    assert empty["errors"] == 0

    errors = SampleEvaluation(
        id="broken",
        results=[
            MetricResult(
                id="broken", metric=metric, decision=None, score=None,
                evaluator="decision_model", provider="liquid", model="d1:free",
                status="error", error="TransientProviderError",
                error_stage="decision_provider",
            )
            for metric in settings.metrics
        ],
    )
    summary = build_summary([errors], 1, settings)
    assert summary["metrics"]["faithfulness"]["average_score"] is None
    assert summary["metrics"]["answer_relevance"]["average_score"] is None
    assert summary["evaluation"]["evaluated_cases"] == 0
    assert summary["evaluation"]["error_cases"] == 2
    assert summary["evaluation"]["accounted_metric_cases"] == 2
    assert summary["evaluation"]["decision_model_errors"] == 2
    assert "cost" not in summary

    output, _ = write_reports([errors], 1, settings)
    with (output / "results.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert all(row["score"] == "" and row["status"] == "error" for row in rows)
