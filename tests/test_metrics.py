import pytest

from rageval.metrics import MetricValidationError, validate_metric_dependencies
from rageval.models import EvaluationSample


def sample(**overrides):
    values = {
        "id": "001",
        "question": "What is the refund policy?",
        "answer": "Refunds are available within 30 days.",
        "contexts": ["Refunds are available within 30 days of purchase."],
    }
    values.update(overrides)
    return EvaluationSample.model_validate(values)


def test_reference_metrics_are_skipped_with_clear_reasons():
    skips = validate_metric_dependencies(
        [sample()], ["context_recall", "contextual_precision", "answer_correctness", "faithfulness"]
    )

    assert [(item.metric, item.reason) for item in skips] == [
        ("context_recall", "context_recall requires reference_contexts"),
        ("contextual_precision", "contextual_precision requires reference_contexts"),
        ("answer_correctness", "answer_correctness requires reference_answer"),
    ]


def test_metrics_run_when_their_dependencies_exist():
    complete = sample(
        reference_answer="Refunds within 30 days.",
        reference_contexts=["Refunds within 30 days of purchase."],
    )

    assert validate_metric_dependencies(
        [complete], ["context_recall", "contextual_precision", "answer_correctness"]
    ) == []


def test_unsupported_metric_fails_clearly():
    with pytest.raises(MetricValidationError, match="unsupported metric.*custom_metric"):
        validate_metric_dependencies([sample()], ["custom_metric"])