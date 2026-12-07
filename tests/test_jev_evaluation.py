import asyncio
import json

import httpx
import pytest

from rageval.engine import evaluate_sample
from rageval.metrics import build_sample_results
from rageval.models import ChoiceAnswer, EvaluationSample, NoulAnswer, ScoreAnswer
from rageval.providers.base import normalize_decision_response
from rageval.providers.openrouter_jev import (
    AuthenticationError,
    InvalidModelError,
    InvalidRequestError,
    MalformedResponseError,
    OpenRouterJevProvider,
    TransientProviderError,
)


def sample(**overrides):
    values = {
        "id": "001",
        "question": "What is the refund policy?",
        "answer": "Customers can request a refund within 30 days.",
        "contexts": ["Customers can request a refund within 30 days of purchase."],
        "metadata": {"private": "must not be sent"},
    }
    values.update(overrides)
    return EvaluationSample.model_validate(values)


def run(coroutine):
    return asyncio.run(coroutine)


def make_provider(handler, **kwargs):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenRouterJevProvider(
        api_key="test-secret",
        client=client,
        retry_delay=0,
        **kwargs,
    ), client


def response_body(answers, model="typesafe/jev-1.13-20260917", provider="TypeSafe"):
    return {
        "id": "gen-dec-test",
        "model": model,
        "provider": provider,
        "answers": answers,
        "usage": {"input_tokens": 120, "output_tokens": 36, "cost": 0.0002},
    }


def test_normalizer_preserves_explanation_evidence_and_usage_aliases():
    normalized = normalize_decision_response(
        {
            "answers": {
                "faithfulness": {
                    "type": "choice",
                    "choice": "fully_supported",
                    "explanation": "The answer claims are supported.",
                    "evidence": [{"claim": "Refunds within 30 days", "support": "30 days"}],
                }
            },
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 14,
                "cost_usd": 0.0003,
            },
        },
        provider="liquid",
        default_model="d1:free",
    )
    metric = build_sample_results(sample(), ["faithfulness"], normalized).results[0]

    assert normalized.usage.input_tokens == 120
    assert normalized.usage.output_tokens == 14
    assert normalized.usage.cost == 0.0003
    assert metric.reason == "The answer claims are supported."
    assert metric.decision_model_evidence == [
        {"claim": "Refunds within 30 days", "support": "30 days"}
    ]


def test_normalizer_preserves_explicit_zero_and_missing_usage_as_none():
    answer = {"answers": {"faithfulness": {"type": "choice", "choice": "fully_supported"}}}
    explicit_zero = normalize_decision_response(
        {**answer, "usage": {"input_tokens": 25, "output_tokens": 0}}, "liquid", "d1:free"
    )
    absent = normalize_decision_response(answer, "liquid", "d1:free")

    assert explicit_zero.usage.output_tokens == 0
    assert absent.usage.input_tokens is None
    assert absent.usage.output_tokens is None


def test_openrouter_parses_choice_score_and_noul_response_types():
    payload = response_body(
        {
            "faithfulness": {
                "type": "choice",
                "choice": "fully_supported",
                "confidence": 0.93,
                "probabilities": {"fully_supported": 0.93, "unsupported": 0.07},
            },
            "context_relevance": {
                "type": "score",
                "score": 1.92,
                "confidence": 0.91,
                "legend": {"0": "irrelevant", "1": "partial", "2": "relevant"},
                "probabilities": {"0": 0, "1": 0.08, "2": 0.92},
            },
            "is_relevant": {"type": "noul", "noul": 0.97},
        }
    )
    provider, client = make_provider(lambda _: httpx.Response(200, json=payload))

    try:
        result = run(provider.evaluate({"question": "Q"}, {"faithfulness": {"type": "choice"}}))
    finally:
        run(client.aclose())

    assert isinstance(result.answers["faithfulness"], ChoiceAnswer)
    assert result.answers["faithfulness"].probabilities["fully_supported"] == 0.93
    assert isinstance(result_body_answer(payload, "context_relevance"), ScoreAnswer)
    assert isinstance(result_body_answer(payload, "is_relevant"), NoulAnswer)
    assert result.usage.input_tokens == 120
    assert result.usage.cost == 0.0002


def result_body_answer(payload, key):
    from rageval.models import DecisionResponse

    return DecisionResponse.model_validate(payload).answers[key]


def test_engine_sends_all_available_metrics_in_one_request_and_maps_results():
    sample_data = sample(
        reference_answer="Refunds are available within 30 days.",
        reference_contexts=["Refunds are available within 30 days of purchase."],
    )
    requested = [
        "context_relevance",
        "context_recall",
        "faithfulness",
        "answer_relevance",
        "answer_correctness",
    ]
    requests = []

    def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        assert str(request.url) == "https://openrouter.ai/api/alpha/decisions"
        assert request.headers["Authorization"] == "Bearer test-secret"
        assert body["model"] == "typesafe/jev-1.13"
        assert set(body["questions"]) == set(requested) | {
            f"{metric}__reason" for metric in requested
        } | {f"{metric}__evidence" for metric in requested} | {
            f"{metric}__failure_type" for metric in requested
        }
        assert body["state"] == {
            "question": sample_data.question,
            "answer": sample_data.answer,
            "contexts": sample_data.contexts,
            "reference_answer": sample_data.reference_answer,
            "reference_contexts": sample_data.reference_contexts,
        }
        assert "metadata" not in body["state"]
        return httpx.Response(
            200,
            json=response_body(
                {
                    "context_relevance": {
                        "type": "score",
                        "score": 1.8,
                        "confidence": 0.94,
                        "probabilities": {"0": 0.01, "1": 0.1, "2": 0.89},
                    },
                    "context_recall": {
                        "type": "score",
                        "score": 2,
                        "confidence": 0.99,
                        "probabilities": {"0": 0, "1": 0.01, "2": 0.99},
                    },
                    "faithfulness": {
                        "type": "choice",
                        "choice": "fully_supported",
                        "confidence": 0.96,
                        "probabilities": {"fully_supported": 0.96, "unsupported": 0.04},
                    },
                    "answer_relevance": {
                        "type": "choice",
                        "choice": "direct",
                        "confidence": 0.92,
                        "probabilities": {"direct": 0.92, "partial": 0.08},
                    },
                    "answer_correctness": {
                        "type": "choice",
                        "choice": "correct",
                        "confidence": 0.95,
                        "probabilities": {"correct": 0.95, "partially_correct": 0.05},
                    },
                }
            ),
        )

    provider, client = make_provider(handler)
    try:
        evaluated = run(evaluate_sample(sample_data, requested, provider))
    finally:
        run(client.aclose())

    assert len(requests) == 1
    assert len(evaluated.results) == 5
    relevance = evaluated.results[0]
    assert relevance.metric == "context_relevance"
    assert relevance.score == pytest.approx(0.9)
    assert relevance.raw_answer.score == pytest.approx(1.8)
    assert relevance.probabilities == {"0": 0.01, "1": 0.1, "2": 0.89}
    assert relevance.confidence == 0.94
    assert relevance.provider == "openrouter"
    assert relevance.model == "typesafe/jev-1.13-20260917"
    assert evaluated.results[2].score == 1.0
    assert evaluated.results[2].decision == "fully_supported"
    assert evaluated.results[2].raw_answer.probabilities["fully_supported"] == 0.96


def test_missing_reference_metric_is_skipped_and_not_sent():
    record = sample()

    def handler(request):
        body = json.loads(request.content)
        assert set(body["questions"]) == {"faithfulness"}
        assert set(body["state"]) == {"question", "answer", "contexts"}
        return httpx.Response(
            200,
            json=response_body(
                {
                    "faithfulness": {
                        "type": "choice",
                        "choice": "partially_supported",
                        "probabilities": {"partially_supported": 0.8, "unsupported": 0.2},
                    }
                }
            ),
        )

    provider, client = make_provider(handler)
    try:
        evaluated = run(
            evaluate_sample(record, ["context_recall", "faithfulness"], provider)
        )
    finally:
        run(client.aclose())

    assert len(evaluated.results) == 1
    assert evaluated.skipped[0].metric == "context_recall"
    assert evaluated.skipped[0].reason == "context_recall requires reference_contexts"


@pytest.mark.parametrize(
    "status, expected_error",
    [
        (401, AuthenticationError),
        (403, AuthenticationError),
        (404, InvalidModelError),
        (400, InvalidRequestError),
    ],
)
def test_permanent_http_errors_are_classified_without_exposing_body(status, expected_error):
    provider, client = make_provider(
        lambda _: httpx.Response(status, json={"error": {"message": "private diagnostic"}}),
        max_retries=2,
    )
    try:
        with pytest.raises(expected_error) as exc:
            run(provider.evaluate({"question": "Q"}, {"metric": {"type": "noul"}}))
    finally:
        run(client.aclose())

    assert "private diagnostic" not in str(exc.value)
    assert "test-secret" not in str(exc.value)


def test_malformed_success_response_is_not_converted_to_decision():
    provider, client = make_provider(lambda _: httpx.Response(200, json={"answers": {}}))
    try:
        with pytest.raises(MalformedResponseError):
            run(provider.evaluate({"question": "Q"}, {"metric": {"type": "noul"}}))
    finally:
        run(client.aclose())


def test_rate_limit_retries_and_respects_retry_after():
    statuses = iter([429, 200])
    delays = []
    payload = response_body({"metric": {"type": "noul", "noul": 0.7}})

    async def sleep(delay):
        delays.append(delay)

    def handler(_):
        status = next(statuses)
        if status == 429:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json=payload)

    provider, client = make_provider(handler, max_retries=1, sleep=sleep)
    try:
        result = run(provider.evaluate({"question": "Q"}, {"metric": {"type": "noul"}}))
    finally:
        run(client.aclose())

    assert isinstance(result.answers["metric"], NoulAnswer)
    assert delays == [3.0]


def test_server_failure_exhausts_retries_as_transient_error():
    calls = 0

    def handler(_):
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    provider, client = make_provider(handler, max_retries=1)
    try:
        with pytest.raises(TransientProviderError, match="HTTP 500"):
            run(provider.evaluate({"question": "Q"}, {"metric": {"type": "noul"}}))
    finally:
        run(client.aclose())

    assert calls == 2


def test_network_timeout_retries_then_succeeds():
    calls = 0
    payload = response_body({"metric": {"type": "noul", "noul": 0.8}})

    def handler(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json=payload)

    provider, client = make_provider(handler, max_retries=1)
    try:
        result = run(provider.evaluate({"question": "Q"}, {"metric": {"type": "noul"}}))
    finally:
        run(client.aclose())

    assert calls == 2
    assert isinstance(result.answers["metric"], NoulAnswer)


def test_empty_question_set_is_rejected_before_http():
    provider, client = make_provider(lambda _: pytest.fail("unexpected HTTP request"))
    try:
        with pytest.raises(ValueError, match="at least one Jev question"):
            run(provider.evaluate({"question": "Q"}, {}))
    finally:
        run(client.aclose())
