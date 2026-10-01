import asyncio

import pytest

from rageval.engine import evaluate_dataset, evaluate_sample
from rageval.models import (
    ChoiceAnswer,
    DecisionResponse,
    DecisionUsage,
    EvaluationSample,
    JudgeResponse,
    MetricResult,
    NoulAnswer,
    ScoreAnswer,
)
from rageval.providers.openrouter_jev import MalformedResponseError
from rageval.router import should_escalate
from rageval.providers.openrouter_jev import AuthenticationError


def sample(sample_id="001"):
    return EvaluationSample.model_validate(
        {
            "id": sample_id,
            "question": "What is the refund policy?",
            "answer": "Refunds are available in 30 days.",
            "contexts": ["Refunds are available within 30 days of purchase."],
        }
    )


class StubDecisionProvider:
    model = "typesafe/jev-test"
    provider = "openrouter"

    def __init__(self, confidence=0.95, probabilities=None, error=None):
        self.confidence = confidence
        self.probabilities = probabilities
        self.error = error
        self.calls = 0
        self.active = 0
        self.max_active = 0

    async def evaluate(self, state, questions):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.001)
        self.active -= 1
        if self.error:
            raise self.error
        answers = {
            metric: {
                "type": "choice",
                "choice": "fully_supported",
                **({"confidence": self.confidence} if self.confidence is not None else {}),
                **({"probabilities": self.probabilities} if self.probabilities is not None else {}),
            }
            for metric in questions
        }
        return DecisionResponse(
            answers=answers,
            model=self.model,
            provider=self.provider,
            usage=DecisionUsage(input_tokens=21, output_tokens=8, cost=0.0001),
        )


class StubJudgeProvider:
    model = "mock-judge"
    provider = "groq"

    def __init__(self, decision="unsupported", score=0.0, error=None):
        self.decision = decision
        self.score = score
        self.error = error
        self.calls = []

    async def evaluate(self, metric, sample_record):
        self.calls.append((metric, sample_record.id))
        if self.error:
            raise self.error
        return JudgeResponse(
            decision=self.decision,
            score=self.score,
            reason="The answer adds an unsupported refund period.",
            failure_type="unsupported_claim",
            evidence=[{"claim": "Refunds in 60 days", "support": None}],
            provider=self.provider,
            model=self.model,
        )


def run(coroutine):
    return asyncio.run(coroutine)


def test_high_confidence_jev_is_accepted_without_judge():
    decision = StubDecisionProvider(confidence=0.96)
    judge = StubJudgeProvider()

    result = run(evaluate_sample(sample(), ["faithfulness"], decision, judge))

    assert decision.calls == 1
    assert judge.calls == []
    assert result.results[0].evaluator == "decision_model"
    assert result.results[0].score == 1.0
    assert result.results[0].escalated is False


def test_confidence_exactly_at_threshold_is_accepted():
    decision = StubDecisionProvider(
        confidence=0.85,
        probabilities={"fully_supported": 0.85, "partially_supported": 0.15},
    )
    judge = StubJudgeProvider()

    result = run(evaluate_sample(sample(), ["faithfulness"], decision, judge, 0.85))

    assert result.results[0].evaluator == "decision_model"
    assert result.results[0].escalated is False
    assert judge.calls == []


@pytest.mark.parametrize(
    "confidence, threshold, expected_escalation",
    [(0.0, 0.0, False), (1.0, 1.0, False), (0.99, 1.0, True)],
)
def test_confidence_threshold_endpoints(confidence, threshold, expected_escalation):
    decision = StubDecisionProvider(
        confidence=confidence,
        probabilities={"fully_supported": confidence, "partially_supported": 1.0 - confidence},
    )
    judge = StubJudgeProvider()

    result = run(evaluate_sample(sample(), ["faithfulness"], decision, judge, threshold))

    assert result.results[0].escalated is expected_escalation
    assert bool(judge.calls) is expected_escalation


def test_low_confidence_judge_replaces_jev_result_and_preserves_raw_decision():
    decision = StubDecisionProvider(
        confidence=0.7,
        probabilities={"fully_supported": 0.72, "partially_supported": 0.28},
    )
    judge = StubJudgeProvider(decision="unsupported", score=0.0)

    result = run(evaluate_sample(sample(), ["faithfulness"], decision, judge))

    metric_result = result.results[0]
    assert judge.calls == [("faithfulness", "001")]
    assert metric_result.evaluator == "llm_judge"
    assert metric_result.decision == "unsupported"
    assert metric_result.score == 0.0
    assert metric_result.escalated is True
    assert metric_result.raw_answer is None
    assert metric_result.jev_answer.choice == "fully_supported"
    assert metric_result.jev_probabilities["fully_supported"] == 0.72


def test_missing_confidence_and_probabilities_escalates():
    decision = StubDecisionProvider(confidence=None)
    judge = StubJudgeProvider(decision="unsupported", score=0.0)

    result = run(evaluate_sample(sample(), ["faithfulness"], decision, judge))

    assert len(judge.calls) == 1
    assert result.results[0].evaluator == "llm_judge"


@pytest.mark.parametrize(
    "answer, expected",
    [
        (NoulAnswer(type="noul", noul=0.51), True),
        (NoulAnswer(type="noul", noul=0.98), False),
        (ScoreAnswer(type="score", score=1.2), True),
        (ScoreAnswer(type="score", score=1.2, confidence=0.93), False),
        (
            ChoiceAnswer(
                type="choice", choice="fully_supported", confidence=0.99,
                probabilities={"fully_supported": 0.7},
            ),
            True,
        ),
    ],
)
def test_typed_uncertainty_rules(answer, expected):
    result = MetricResult(
        id="a", metric="faithfulness", decision="x", score=0.5,
        evaluator="decision_model", provider="openrouter", model="jev", raw_answer=answer,
    )

    assert should_escalate(result, 0.85) is expected


def test_malformed_decision_response_escalates_to_judge():
    class MalformedDecisionProvider:
        async def evaluate(self, state, questions):
            raise MalformedResponseError("invalid response")

    judge = StubJudgeProvider(decision="unsupported", score=0.0)
    result = run(evaluate_sample(sample(), ["faithfulness"], MalformedDecisionProvider(), judge))

    assert judge.calls == [("faithfulness", "001")]
    assert result.results[0].evaluator == "llm_judge"
    assert result.results[0].escalated is True
    assert "malformed decision response" in result.results[0].reason


def test_malformed_metric_answer_escalates_only_that_metric():
    class PartiallyMalformedProvider:
        provider = "liquid"
        model = "d1:free"

        async def evaluate(self, state, questions):
            return DecisionResponse(
                answers={
                    "faithfulness": {"type": "choice", "choice": "fully_supported", "confidence": 0.99},
                },
                answer_errors={"answer_relevance": "malformed typed response"},
                provider="liquid",
                model=self.model,
                usage=DecisionUsage(input_tokens=18, output_tokens=9),
            )

    record = sample()
    judge = StubJudgeProvider(decision="poor", score=0.0)
    result = run(
        evaluate_sample(record, ["faithfulness", "answer_relevance"], PartiallyMalformedProvider(), judge)
    )

    by_metric = {item.metric: item for item in result.results}
    assert by_metric["faithfulness"].status == "success"
    assert by_metric["faithfulness"].provider == "liquid"
    assert by_metric["answer_relevance"].status == "success"
    assert by_metric["answer_relevance"].evaluator == "llm_judge"
    assert by_metric["answer_relevance"].decision_model_provider == "liquid"
    assert by_metric["answer_relevance"].decision_model_score is None


def test_permanent_decision_error_is_an_error_not_a_score_and_hides_credentials():
    secret = "do-not-leak-this-token"
    decision = StubDecisionProvider(error=AuthenticationError(secret))

    result = run(evaluate_sample(sample(), ["faithfulness"], decision))
    serialized = result.model_dump_json()

    assert result.results[0].status == "error"
    assert result.results[0].score is None
    assert secret not in serialized
    assert "AuthenticationError" in result.results[0].error


def test_unexpected_decision_provider_exception_becomes_error_result():
    decision = StubDecisionProvider(error=RuntimeError("private provider detail"))

    result = run(evaluate_sample(sample(), ["faithfulness"], decision))

    assert result.results[0].status == "error"
    assert result.results[0].score is None
    assert result.results[0].provider == "openrouter"
    assert "private provider detail" not in result.model_dump_json()


def test_judge_error_does_not_fall_back_to_jev_score():
    decision = StubDecisionProvider(confidence=0.3)
    judge = StubJudgeProvider(error=RuntimeError("secret diagnostic"))

    result = run(evaluate_sample(sample(), ["faithfulness"], decision, judge))

    assert result.results[0].status == "error"
    assert result.results[0].score is None
    assert result.results[0].evaluator == "llm_judge"
    assert result.results[0].decision_model_score == 1.0
    assert "secret diagnostic" not in result.model_dump_json()


def test_dataset_requests_obey_configured_concurrency():
    decision = StubDecisionProvider(confidence=0.98)
    records = [sample(str(index)) for index in range(7)]

    results = run(
        evaluate_dataset(records, ["faithfulness"], decision, concurrency=2)
    )

    assert len(results) == 7
    assert decision.calls == 7
    assert decision.max_active <= 2