import pytest
from pydantic import ValidationError

from rageval.metrics import (
    CHOICE_SCORES,
    METRIC_QUESTIONS,
    build_jev_request,
    build_sample_results,
    validate_metric_dependencies,
)
from rageval.models import DecisionResponse, DecisionUsage, EvaluationSample


def sample(**overrides):
    data = {
        "id": "metric-case",
        "question": "What is the refund period?",
        "answer": "Eligible customers can request refunds within 30 days.",
        "contexts": [
            "Refunds are allowed within 30 days for eligible purchases.",
            "Orders ship within two business days.",
            "Customers must provide proof of purchase.",
        ],
        "reference_answer": "Eligible customers can request refunds within 30 days.",
        "reference_contexts": [
            "Refunds are available within 30 days to eligible customers.",
            "A proof of purchase is required for a refund.",
        ],
    }
    data.update(overrides)
    return EvaluationSample.model_validate(data)


def response(answers):
    return DecisionResponse(
        answers=answers,
        model="d1:free",
        provider="liquid",
        usage=DecisionUsage(input_tokens=100, output_tokens=30, cost=None),
    )


def test_all_six_metrics_normalize_decision_score_confidence_and_raw_output():
    record = sample()
    answers = {
        "context_relevance": {
            "type": "score",
            "score": 1.996531,
            "confidence": 0.94,
            "legend": {"0": "irrelevant prose", "1": "some prose", "2": "strong prose"},
            "probabilities": {"0": 0.0, "1": 0.003, "2": 0.997},
        },
        "context_recall": {
            "type": "score",
            "score": 1.903427,
            "confidence": 0.91,
            "probabilities": {"0": 0.01, "1": 0.07, "2": 0.92},
        },
        "contextual_precision": {
            "type": "choice",
            "choice": "mixed_ranking",
            "confidence": 0.82,
            "probabilities": {"well_ranked": 0.12, "mixed_ranking": 0.82, "poorly_ranked": 0.06},
        },
        "faithfulness": {"type": "choice", "choice": "fully_supported", "confidence": 0.96},
        "answer_relevance": {"type": "choice", "choice": "direct", "confidence": 0.95},
        "answer_correctness": {"type": "choice", "choice": "partially_correct", "confidence": 0.73},
    }

    evaluation = build_sample_results(record, list(answers), response(answers))
    results = {result.metric: result for result in evaluation.results}

    assert results["context_relevance"].decision == "strongly_relevant"
    assert results["context_relevance"].score == pytest.approx(1.996531 / 2)
    assert results["context_relevance"].confidence == 0.94
    assert results["context_relevance"].raw_answer.score == pytest.approx(1.996531)
    assert results["context_recall"].decision == "complete"
    assert results["context_recall"].score == pytest.approx(1.903427 / 2)
    assert results["contextual_precision"].decision == "mixed_ranking"
    assert results["contextual_precision"].score == 0.5
    assert results["faithfulness"].score == 1.0
    assert results["answer_relevance"].score == 1.0
    assert results["answer_correctness"].score == 0.5
    assert all(result.provider == "liquid" for result in results.values())
    faithfulness = results["faithfulness"]
    assert faithfulness.reason is None
    assert faithfulness.reason_source is None
    assert faithfulness.decision_model_evidence is None


def test_context_recall_uses_retrieved_and_reference_contexts_in_one_state():
    record = sample()
    state, questions, skips = build_jev_request(record, ["context_recall"])

    assert skips == []
    assert state["contexts"] == record.contexts
    assert state["reference_contexts"] == record.reference_contexts
    assert "reference_contexts" in METRIC_QUESTIONS["context_recall"]["instructions"]
    assert "cover" in METRIC_QUESTIONS["context_recall"]["instructions"]
    assert set(questions) == {
        "context_recall", "context_recall__reason", "context_recall__evidence",
        "context_recall__failure_type",
    }
    assert METRIC_QUESTIONS["context_recall"] != METRIC_QUESTIONS["context_relevance"]


def test_contextual_precision_state_preserves_original_retrieval_order():
    ordered_contexts = ["irrelevant first", "relevant second", "irrelevant third"]
    record = sample(contexts=ordered_contexts)

    state, questions, skips = build_jev_request(record, ["contextual_precision"])

    assert state["contexts"] == ordered_contexts
    assert state["reference_contexts"] == record.reference_contexts
    assert set(questions) == {
        "contextual_precision", "contextual_precision__reason", "contextual_precision__evidence",
        "contextual_precision__failure_type",
    }
    assert skips == []
    instructions = METRIC_QUESTIONS["contextual_precision"]["instructions"]
    assert "original retrieval order" in instructions
    assert "near the beginning" in instructions
    assert CHOICE_SCORES["contextual_precision"] == {
        "well_ranked": 1.0,
        "mixed_ranking": 0.5,
        "poorly_ranked": 0.0,
    }


@pytest.mark.parametrize(
    "contexts, decision, expected_score",
    [
        (["relevant A", "relevant B", "unrelated"], "well_ranked", 1.0),
        (["unrelated A", "unrelated B", "relevant A"], "poorly_ranked", 0.0),
        (["relevant A", "unrelated", "relevant B"], "mixed_ranking", 0.5),
        (["unrelated A", "unrelated B"], "poorly_ranked", 0.0),
        ([], "poorly_ranked", 0.0),
    ],
)
def test_contextual_precision_outcome_categories(contexts, decision, expected_score):
    record = sample(contexts=contexts)
    result = build_sample_results(
        record,
        ["contextual_precision"],
        response({"contextual_precision": {"type": "choice", "choice": decision}}),
    ).results[0]

    assert result.decision == decision
    assert result.score == expected_score


def test_missing_or_empty_reference_contexts_skip_reference_metrics():
    for reference_contexts in (None, []):
        record = sample(reference_contexts=reference_contexts)
        skips = validate_metric_dependencies(
            [record], ["context_recall", "contextual_precision"]
        )
        assert [item.metric for item in skips] == ["context_recall", "contextual_precision"]


def test_blank_context_chunks_are_invalid_but_an_empty_context_list_is_valid():
    with pytest.raises(ValidationError):
        sample(contexts=["valid", ""])
    assert sample(contexts=[]).contexts == []


def test_invalid_probabilities_are_rejected_in_typed_answers():
    with pytest.raises(ValidationError):
        response(
            {
                "faithfulness": {
                    "type": "choice",
                    "choice": "fully_supported",
                    "probabilities": {"fully_supported": 1.2},
                }
            }
        )


def test_liquid_supplemental_choice_answers_supply_reason_and_evidence():
    record = sample()
    evaluation = build_sample_results(
        record,
        ["faithfulness"],
        response(
            {
                "faithfulness": {"type": "choice", "choice": "fully_supported"},
                "faithfulness__reason": {
                    "type": "choice", "choice": "fully_supported"
                },
                "faithfulness__evidence": {"type": "choice", "choice": "context_1"},
                "faithfulness__failure_type": {
                    "type": "choice", "choice": "unsupported_claim"
                },
            }
        ),
    )
    result = evaluation.results[0]

    assert result.reason_source == "liquid"
    assert result.reason.startswith("Liquid reason category 'fully_supported'")
    assert result.decision_model_evidence == {
        "choice": "context_1", "content": record.contexts[0]
    }
    assert result.failure_type == "unsupported_claim"


def test_malformed_metric_answer_does_not_discard_a_valid_sibling_result():
    record = sample()
    parsed = response(
        {
            "faithfulness": {"type": "choice", "choice": "fully_supported"},
        }
    ).model_copy(update={"answer_errors": {"contextual_precision": "malformed provider answer"}})

    evaluation = build_sample_results(
        record, ["faithfulness", "contextual_precision"], parsed
    )

    by_metric = {result.metric: result for result in evaluation.results}
    assert by_metric["faithfulness"].status == "success"
    assert by_metric["faithfulness"].score == 1.0
    assert by_metric["contextual_precision"].status == "error"
    assert by_metric["contextual_precision"].score is None
