"""Groq structured-output judge provider."""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from pydantic import ValidationError

from ..metrics import METRIC_QUESTIONS, METRIC_REQUIREMENTS
from ..models import EvaluationSample, JudgeResponse
from .base import JudgeProvider

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FAILURE_TYPES = [
    "unsupported_claim",
    "irrelevant_context",
    "missing_required_context",
    "incorrect_answer",
    "partially_correct_answer",
    "off_topic_answer",
    "contradicts_context",
    "other",
]

JUDGE_DECISIONS: dict[str, dict[str, float]] = {
    "context_relevance": {"irrelevant": 0.0, "partially_relevant": 0.5, "strongly_relevant": 1.0},
    "context_recall": {"missing": 0.0, "partial": 0.5, "complete": 1.0},
    "contextual_precision": {"poorly_ranked": 0.0, "mixed_ranking": 0.5, "well_ranked": 1.0},
    "faithfulness": {"unsupported": 0.0, "partially_supported": 0.5, "fully_supported": 1.0},
    "answer_relevance": {"poor": 0.0, "partial": 0.5, "direct": 1.0},
    "answer_correctness": {"incorrect": 0.0, "partially_correct": 0.5, "correct": 1.0},
}


class JudgeProviderError(RuntimeError):
    """Base exception for strong judge provider failures."""


class MissingGroqApiKeyError(JudgeProviderError):
    """Raised when GROQ_API_KEY is unavailable."""


class GroqAuthenticationError(JudgeProviderError):
    """Raised for rejected Groq credentials."""


class GroqInvalidModelError(JudgeProviderError):
    """Raised when Groq does not recognize the configured model."""


class GroqInvalidRequestError(JudgeProviderError):
    """Raised when Groq rejects the request or structured-output schema."""


class GroqTransientError(JudgeProviderError):
    """Raised after transient Groq failures exhaust retries."""


class GroqMalformedResponseError(JudgeProviderError):
    """Raised when Groq returns data outside the judge response contract."""


class GroqJudgeProvider:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_GROQ_MODEL,
        max_retries: int = 2,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
        retry_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be zero or greater")
        self.api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise MissingGroqApiKeyError("GROQ_API_KEY is required for the Groq judge")
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._sleep = sleep
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = client is None

    async def __aenter__(self) -> "GroqJudgeProvider":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def evaluate(self, metric: str, sample: EvaluationSample) -> JudgeResponse:
        if metric not in METRIC_QUESTIONS:
            raise ValueError(f"unsupported metric for judge: {metric}")
        requirements = METRIC_REQUIREMENTS[metric]
        missing = [field for field in requirements if getattr(sample, field) is None]
        if missing:
            raise ValueError(f"{metric} requires {', '.join(missing)}")

        rubric = METRIC_QUESTIONS[metric]
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Evaluate the requested RAG metric using only the supplied sample fields "
                        "and the rubric. Return concise structured data. Do not provide hidden "
                        "reasoning; reason should be a brief evidence-based explanation."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "metric": metric,
                            "instructions": rubric["instructions"],
                            "criteria": rubric["criteria"],
                            "decision_definitions": _decision_definitions(metric, rubric["criteria"]),
                            "decision_scores": JUDGE_DECISIONS[metric],
                            "sample": {field: getattr(sample, field) for field in requirements},
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "rag_metric_judgment",
                    "strict": True,
                    "schema": _judge_json_schema(metric),
                },
            },
        }

        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post(
                    GROQ_CHAT_COMPLETIONS_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt == self.max_retries:
                    raise GroqTransientError(
                        f"Groq request failed after {attempt + 1} attempt(s): {type(exc).__name__}"
                    ) from exc
                await self._sleep(self.retry_delay * (2**attempt))
                continue

            if response.status_code in (401, 403):
                raise GroqAuthenticationError(
                    f"Groq authentication failed (HTTP {response.status_code})"
                )
            if response.status_code == 404:
                raise GroqInvalidModelError("Groq could not find the configured model (HTTP 404)")
            if response.status_code == 400:
                if _response_error_code(response) in {
                    "model_not_found",
                    "model_decommissioned",
                    "invalid_model",
                }:
                    raise GroqInvalidModelError("Groq could not find the configured model (HTTP 400)")
                raise GroqInvalidRequestError("Groq rejected the judge request (HTTP 400)")
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    raise GroqTransientError(
                        f"Groq temporary failure after {attempt + 1} attempt(s) "
                        f"(HTTP {response.status_code})"
                    )
                retry_after = response.headers.get("Retry-After")
                delay = _retry_delay(retry_after, self.retry_delay, attempt)
                await self._sleep(delay)
                continue
            if response.is_error:
                raise JudgeProviderError(f"Groq request failed (HTTP {response.status_code})")

            try:
                body: Any = response.json()
                content = body["choices"][0]["message"]["content"]
                structured = json.loads(content) if isinstance(content, str) else content
                parsed = JudgeResponse.model_validate(
                    {
                        **structured,
                        "provider": "groq",
                        "model": body.get("model", self.model),
                        "input_tokens": _usage_value(
                            body.get("usage") or {}, "prompt_tokens", "input_tokens"
                        ),
                        "output_tokens": _usage_value(
                            body.get("usage") or {}, "completion_tokens", "output_tokens"
                        ),
                        "cost_usd": _usage_value(body.get("usage") or {}, "cost", "cost_usd"),
                    }
                )
                if parsed.decision not in JUDGE_DECISIONS[metric]:
                    raise ValueError("judge returned a decision outside the metric rubric")
                expected_score = JUDGE_DECISIONS[metric][parsed.decision]
                if parsed.score != expected_score:
                    raise ValueError("judge score does not match the metric decision mapping")
                return parsed
            except (KeyError, IndexError, TypeError, ValueError, ValidationError) as exc:
                raise GroqMalformedResponseError(
                    "Groq returned a response that does not match the structured judge contract"
                ) from exc

        raise AssertionError("unreachable retry state")


def _judge_json_schema(metric: str) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": list(JUDGE_DECISIONS[metric])},
            "score": {"type": "number"},
            "reason": {"type": "string"},
            "failure_type": {
                "anyOf": [{"type": "string", "enum": FAILURE_TYPES}, {"type": "null"}]
            },
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "support": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    },
                    "required": ["claim", "support"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["decision", "score", "reason", "failure_type", "evidence"],
        "additionalProperties": False,
    }


def _retry_delay(retry_after: str | None, retry_delay: float, attempt: int) -> float:
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(retry_after)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    return retry_delay * (2**attempt)


def _decision_definitions(metric: str, criteria: object) -> dict[str, object]:
    if isinstance(criteria, dict):
        return criteria
    if isinstance(criteria, list):
        labels = {
            "context_relevance": ["irrelevant", "partially_relevant", "strongly_relevant"],
            "context_recall": ["missing", "partial", "complete"],
        }[metric]
        return dict(zip(labels, criteria, strict=True))
    raise ValueError(f"invalid rubric criteria for {metric}")


def _response_error_code(response: httpx.Response) -> str | None:
    try:
        error = response.json().get("error", {})
        code = error.get("code") if isinstance(error, dict) else None
        return code if isinstance(code, str) else None
    except (ValueError, TypeError):
        return None


def _usage_value(usage: dict[str, object], *keys: str) -> object:
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return value
    return None