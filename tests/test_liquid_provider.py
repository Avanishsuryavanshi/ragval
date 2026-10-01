import asyncio
import json

import httpx
import pytest

from rageval.models import ChoiceAnswer, NoulAnswer, ScoreAnswer
from rageval.providers.liquid import (
    LIQUID_DECISIONS_URL,
    LiquidDecisionProvider,
    LiquidTransientError,
)


def run(coroutine):
    return asyncio.run(coroutine)


def test_liquid_sends_one_grouped_request_and_normalizes_answer_types():
    request_records = []

    def handler(request):
        request_records.append(request)
        payload = json.loads(request.content)
        assert str(request.url) == LIQUID_DECISIONS_URL
        assert request.headers["Authorization"] == "Bearer liquid-test-key"
        assert payload == {
            "model": "d1:free",
            "state": {"question": "Q", "answer": "A"},
            "questions": {
                "choice_metric": {"type": "Choice"},
                "score_metric": {"type": "Score"},
                "noul_metric": {"type": "Noul"},
            },
        }
        return httpx.Response(
            200,
            json={
                "answers": {
                    "choice_metric": {
                        "type": "Choice",
                        "choice": "yes",
                        "confidence": 0.91,
                        "probabilities": {"yes": 0.91, "no": 0.09},
                    },
                    "score_metric": {
                        "type": "Score",
                        "score": 1.5,
                        "confidence": 0.88,
                        "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                    },
                    "noul_metric": {"type": "Noul", "noul": 0.52},
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LiquidDecisionProvider(api_key="liquid-test-key", client=client)
    try:
        result = run(
            provider.evaluate(
                {"question": "Q", "answer": "A"},
                {
                    "choice_metric": {"type": "Choice"},
                    "score_metric": {"type": "Score"},
                    "noul_metric": {"type": "Noul"},
                },
            )
        )
    finally:
        run(client.aclose())

    assert len(request_records) == 1
    assert result.provider == "liquid"
    assert result.model == "d1:free"
    assert isinstance(result.answers["choice_metric"], ChoiceAnswer)
    assert isinstance(result.answers["score_metric"], ScoreAnswer)
    assert isinstance(result.answers["noul_metric"], NoulAnswer)
    assert result.usage.input_tokens is None
    assert result.usage.output_tokens is None


def test_liquid_retries_rate_limit_and_respects_retry_after():
    statuses = iter([429, 200])
    delays = []

    async def sleep(delay):
        delays.append(delay)

    def handler(_request):
        if next(statuses) == 429:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(
            200,
            json={
                "model": "d1:free",
                "answers": {"metric": {"type": "noul", "noul": 0.8}},
                "usage": {"input_tokens": 5, "output_tokens": 3},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = LiquidDecisionProvider(
        api_key="liquid-test-key", client=client, max_retries=1, sleep=sleep
    )
    try:
        result = run(provider.evaluate({"question": "Q"}, {"metric": {"type": "Noul"}}))
    finally:
        run(client.aclose())

    assert result.usage.input_tokens == 5
    assert delays == [2.0]


def test_liquid_exhausted_server_failure_is_transient():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(500))
    )
    provider = LiquidDecisionProvider(
        api_key="liquid-test-key", client=client, max_retries=0, retry_delay=0
    )
    try:
        with pytest.raises(LiquidTransientError, match="HTTP 500"):
            run(provider.evaluate({"question": "Q"}, {"metric": {"type": "Noul"}}))
    finally:
        run(client.aclose())