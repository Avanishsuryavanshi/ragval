import asyncio
import json

import httpx
import pytest

from rageval.models import EvaluationSample
from rageval.providers.groq_judge import (
    GroqAuthenticationError,
    GroqInvalidModelError,
    GroqJudgeProvider,
    GroqMalformedResponseError,
    GroqTransientError,
)


SAMPLE = EvaluationSample.model_validate(
    {
        "id": "001",
        "question": "What is the refund policy?",
        "answer": "Refunds are available in 30 days.",
        "contexts": ["Refunds are available within 30 days of purchase."],
        "metadata": {"must_not_send": True},
    }
)


def response(content, model="openai/gpt-oss-120b"):
    return {
        "model": model,
        "choices": [{"message": {"content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 90, "completion_tokens": 40},
    }


def run(coroutine):
    return asyncio.run(coroutine)


def test_groq_sends_metric_rubric_and_returns_structured_judgment():
    requests = []
    answer = {
        "decision": "unsupported",
        "score": 0.0,
        "reason": "The answer adds a refund period not in evidence.",
        "failure_type": "unsupported_claim",
        "evidence": [{"claim": "Refunds in 60 days", "support": None}],
    }

    def handler(request):
        requests.append(request)
        body = json.loads(request.content)
        assert request.url == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-secret"
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        user_content = json.loads(body["messages"][1]["content"])
        assert user_content["metric"] == "faithfulness"
        assert user_content["sample"] == {
            "question": SAMPLE.question,
            "answer": SAMPLE.answer,
            "contexts": SAMPLE.contexts,
        }
        assert "metadata" not in body["messages"][1]["content"]
        return httpx.Response(200, json=response(answer))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GroqJudgeProvider(api_key="test-secret", client=client)
    try:
        result = run(provider.evaluate("faithfulness", SAMPLE))
    finally:
        run(client.aclose())

    assert len(requests) == 1
    assert result.decision == "unsupported"
    assert result.score == 0.0
    assert result.evidence[0].support is None
    assert result.input_tokens == 90
    assert result.output_tokens == 40
    assert result.provider == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert "test-secret" not in result.model_dump_json()


def test_groq_contextual_precision_receives_reference_and_rank_order():
    sample = EvaluationSample.model_validate(
        {
            **SAMPLE.model_dump(),
            "contexts": ["unrelated first", "relevant evidence second"],
            "reference_contexts": ["relevant evidence"],
        }
    )
    answer = {
        "decision": "mixed_ranking",
        "score": 0.5,
        "reason": "Relevant evidence follows an unrelated result.",
        "failure_type": "irrelevant_context",
        "evidence": [],
    }

    def handler(request):
        payload = json.loads(request.content)
        user_content = json.loads(payload["messages"][1]["content"])
        assert user_content["sample"]["contexts"] == sample.contexts
        assert user_content["sample"]["reference_contexts"] == sample.reference_contexts
        assert "reference_contexts" in user_content["instructions"]
        return httpx.Response(200, json=response(answer))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GroqJudgeProvider(api_key="test-secret", client=client)
    try:
        result = run(provider.evaluate("contextual_precision", sample))
    finally:
        run(client.aclose())

    assert result.decision == "mixed_ranking"
    assert result.score == 0.5


def test_groq_retries_rate_limit_then_succeeds():
    statuses = iter([429, 200])
    delays = []
    good = {
        "decision": "fully_supported",
        "score": 1.0,
        "reason": "The claims match the context.",
        "failure_type": None,
        "evidence": [],
    }

    async def sleep(delay):
        delays.append(delay)

    def handler(_request):
        status = next(statuses)
        if status == 429:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json=response(good))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = GroqJudgeProvider(
        api_key="test-secret", client=client, max_retries=1, sleep=sleep
    )
    try:
        result = run(provider.evaluate("faithfulness", SAMPLE))
    finally:
        run(client.aclose())

    assert result.score == 1.0
    assert delays == [2.0]


@pytest.mark.parametrize("status, error", [(401, GroqAuthenticationError), (403, GroqAuthenticationError)])
def test_groq_authentication_errors_do_not_leak_response_body(status, error):
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(status, json={"error": "sensitive provider detail"})
        )
    )
    provider = GroqJudgeProvider(api_key="test-secret", client=client)
    try:
        with pytest.raises(error) as raised:
            run(provider.evaluate("faithfulness", SAMPLE))
    finally:
        run(client.aclose())

    assert "sensitive provider detail" not in str(raised.value)
    assert "test-secret" not in str(raised.value)


def test_groq_malformed_structured_output_fails_explicitly():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={"choices": []}))
    )
    provider = GroqJudgeProvider(api_key="test-secret", client=client)
    try:
        with pytest.raises(GroqMalformedResponseError):
            run(provider.evaluate("faithfulness", SAMPLE))
    finally:
        run(client.aclose())


def test_groq_exhausted_server_errors_are_transient():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(500))
    )
    provider = GroqJudgeProvider(api_key="test-secret", client=client, max_retries=1, retry_delay=0)
    try:
        with pytest.raises(GroqTransientError, match="HTTP 500"):
            run(provider.evaluate("faithfulness", SAMPLE))
    finally:
        run(client.aclose())


def test_groq_model_not_found_code_is_classified_without_leaking_message():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                400,
                json={"error": {"code": "model_not_found", "message": "private details"}},
            )
        )
    )
    provider = GroqJudgeProvider(api_key="test-secret", client=client)
    try:
        with pytest.raises(GroqInvalidModelError) as raised:
            run(provider.evaluate("faithfulness", SAMPLE))
    finally:
        run(client.aclose())

    assert "private details" not in str(raised.value)