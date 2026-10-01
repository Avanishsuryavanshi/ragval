"""Minimal interface for typed decision providers."""

from typing import Protocol

from pydantic import TypeAdapter, ValidationError

from ..models import (
    DecisionAnswer,
    DecisionResponse,
    DecisionUsage,
    EvaluationSample,
    JudgeResponse,
)


class DecisionProviderError(RuntimeError):
    """Base exception for decision provider failures."""


class MalformedDecisionResponseError(DecisionProviderError):
    """Raised when a decision response cannot be normalized at all."""


def normalize_decision_response(
    payload: object, provider: str, default_model: str
) -> DecisionResponse:
    """Validate common response fields and isolate malformed metric answers."""
    if not isinstance(payload, dict):
        raise MalformedDecisionResponseError("provider response must be an object")
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, dict) or not raw_answers:
        raise MalformedDecisionResponseError("provider response answers must be an object")

    answers: dict[str, DecisionAnswer] = {}
    answer_errors: dict[str, str] = {}
    answer_adapter = TypeAdapter(DecisionAnswer)
    for question_id, raw_answer in raw_answers.items():
        if not isinstance(question_id, str):
            continue
        if isinstance(raw_answer, dict) and isinstance(raw_answer.get("type"), str):
            raw_answer = {**raw_answer, "type": raw_answer["type"].lower()}
        try:
            answers[question_id] = answer_adapter.validate_python(raw_answer, strict=True)
        except ValidationError:
            answer_errors[question_id] = "provider returned a malformed typed answer"

    raw_usage = payload.get("usage")
    if raw_usage is None:
        usage = DecisionUsage()
    elif isinstance(raw_usage, dict):
        normalized_usage = {
            "input_tokens": _usage_value(raw_usage, "input_tokens", "prompt_tokens", "inputTokens"),
            "output_tokens": _usage_value(
                raw_usage, "output_tokens", "completion_tokens", "outputTokens"
            ),
            "cost": _usage_value(raw_usage, "cost", "cost_usd"),
        }
        try:
            usage = DecisionUsage.model_validate(normalized_usage)
        except ValidationError as exc:
            raise MalformedDecisionResponseError("provider returned malformed usage data") from exc
    else:
        raise MalformedDecisionResponseError("provider usage must be an object")

    model = payload.get("model") or default_model
    if not isinstance(model, str):
        raise MalformedDecisionResponseError("provider model identifier must be a string")
    response_id = payload.get("id")
    if response_id is not None and not isinstance(response_id, str):
        response_id = None
    return DecisionResponse(
        id=response_id,
        answers=answers,
        answer_errors=answer_errors,
        model=model,
        provider=provider,
        usage=usage,
    )


def _usage_value(usage: dict[str, object], *keys: str) -> object:
    for key in keys:
        value = usage.get(key)
        if value is not None:
            return value
    return None


class DecisionProvider(Protocol):
    async def evaluate(
        self,
        state: dict[str, object],
        questions: dict[str, dict[str, object]],
    ) -> DecisionResponse:
        """Evaluate all questions against one state in a single request."""


class JudgeProvider(Protocol):
    async def evaluate(self, metric: str, sample: EvaluationSample) -> JudgeResponse:
        """Evaluate one metric against only the sample fields it needs."""