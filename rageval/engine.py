"""Adaptive per-sample and bounded dataset evaluation."""

import asyncio
from collections.abc import Iterable

from .metrics import MetricSkip, build_decision_request, build_sample_results
from .models import (
    EvaluationSample,
    JudgeResponse,
    MetricName,
    MetricResult,
    SampleEvaluation,
)
from .providers.base import DecisionProvider, DecisionProviderError, JudgeProvider
from .providers.base import MalformedDecisionResponseError
from .router import should_escalate


async def evaluate_sample(
    sample: EvaluationSample,
    metrics: list[str],
    provider: DecisionProvider,
    judge_provider: JudgeProvider | None = None,
    confidence_threshold: float = 0.85,
) -> SampleEvaluation:
    """Evaluate one sample with one grouped decision request and metric-level escalation."""
    state, questions, skips = build_decision_request(sample, metrics)
    if not questions:
        return SampleEvaluation(
            id=sample.id,
            results=[],
            skipped=[{"metric": item.metric, "reason": item.reason} for item in skips],
        )

    skipped_metrics = {item.metric for item in skips}
    active_metrics = [metric for metric in metrics if metric not in skipped_metrics]
    try:
        response = await provider.evaluate(state=state, questions=questions)
    except MalformedDecisionResponseError:
        results = [
            await _escalate_or_error(
                sample,
                metric,
                judge_provider,
                reason="malformed decision response",
                decision_provider=provider,
            )
            for metric in active_metrics
        ]
        evaluation = _sample_evaluation(sample.id, results, skips)
        _record_decision_provider(evaluation, provider)
        return evaluation
    except DecisionProviderError as exc:
        results = [_error_result(sample.id, metric, provider, exc) for metric in active_metrics]
        evaluation = _sample_evaluation(sample.id, results, skips)
        _record_decision_provider(evaluation, provider)
        return evaluation
    except Exception as exc:
        results = [_error_result(sample.id, metric, provider, exc) for metric in active_metrics]
        evaluation = _sample_evaluation(sample.id, results, skips)
        _record_decision_provider(evaluation, provider)
        return evaluation

    decision_evaluation = build_sample_results(sample, active_metrics, response)
    decision_evaluation.decision_provider = response.provider or getattr(provider, "provider", "unknown")
    decision_evaluation.decision_model = response.model
    decision_evaluation.decision_input_tokens = response.usage.input_tokens
    decision_evaluation.decision_output_tokens = response.usage.output_tokens
    decision_evaluation.decision_cost_usd = response.usage.cost

    accepted_results: list[MetricResult] = []
    for result in decision_evaluation.results:
        if result.status == "error":
            if judge_provider is None:
                accepted_results.append(result)
                continue
            accepted_results.append(
                await _escalate_or_error(
                    sample,
                    result.metric,
                    judge_provider,
                    reason=result.error or "malformed decision metric answer",
                    prior=result,
                    decision_provider=provider,
                )
            )
        elif should_escalate(result, confidence_threshold):
            accepted_results.append(
                await _escalate_or_error(
                    sample,
                    result.metric,
                    judge_provider,
                    prior=result,
                    decision_provider=provider,
                )
            )
        else:
            accepted_results.append(result)
    evaluation = _sample_evaluation(sample.id, accepted_results, skips)
    evaluation.decision_provider = decision_evaluation.decision_provider
    evaluation.decision_model = decision_evaluation.decision_model
    evaluation.decision_input_tokens = decision_evaluation.decision_input_tokens
    evaluation.decision_output_tokens = decision_evaluation.decision_output_tokens
    evaluation.decision_cost_usd = decision_evaluation.decision_cost_usd
    return evaluation


async def evaluate_dataset(
    samples: Iterable[EvaluationSample],
    metrics: list[str],
    decision_provider: DecisionProvider,
    judge_provider: JudgeProvider | None = None,
    concurrency: int = 8,
    confidence_threshold: float = 0.85,
) -> list[SampleEvaluation]:
    """Evaluate in bounded chunks, never scheduling more than concurrency rows."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    sample_list = list(samples)
    evaluations: list[SampleEvaluation] = []
    for offset in range(0, len(sample_list), concurrency):
        chunk = sample_list[offset : offset + concurrency]
        chunk_results = await asyncio.gather(
            *(
                evaluate_sample(
                    sample,
                    metrics,
                    decision_provider,
                    judge_provider,
                    confidence_threshold,
                )
                for sample in chunk
            )
        )
        evaluations.extend(chunk_results)
    return evaluations


async def _escalate_or_error(
    sample: EvaluationSample,
    metric: MetricName,
    judge_provider: JudgeProvider | None,
    reason: str | None = None,
    prior: MetricResult | None = None,
    decision_provider: DecisionProvider | None = None,
) -> MetricResult:
    if judge_provider is None:
        return MetricResult(
            id=sample.id,
            metric=metric,
            decision=None,
            score=None,
            evaluator="decision_model",
            provider=prior.provider if prior else getattr(decision_provider, "provider", "unknown"),
            model=prior.model if prior else getattr(decision_provider, "model", "unknown"),
            status="error",
            escalated=True,
            error="A confident decision was unavailable and no Groq judge provider is configured",
            error_stage="judge",
            jev_answer=prior.jev_answer if prior else None,
            jev_probabilities=prior.jev_probabilities if prior else None,
            jev_confidence=prior.jev_confidence if prior else None,
            decision_model_provider=prior.provider if prior else getattr(decision_provider, "provider", None),
            decision_model=prior.model if prior else getattr(decision_provider, "model", None),
            decision_model_decision=prior.decision if prior else None,
            decision_model_score=prior.score if prior else None,
            decision_model_confidence=prior.confidence if prior else None,
            decision_model_probabilities=prior.probabilities if prior else None,
            decision_model_answer_type=prior.answer_type if prior else None,
            decision_model_answer=prior.raw_answer if prior else None,
            decision_model_reason=prior.reason if prior else None,
            decision_model_evidence=prior.decision_model_evidence if prior else None,
        )
    try:
        judged = await judge_provider.evaluate(metric, sample)
    except Exception as exc:
        model = getattr(judge_provider, "model", "unknown")
        diagnostic_code = getattr(exc, "diagnostic_code", None)
        error = f"Judge evaluation failed: {type(exc).__name__}"
        if isinstance(diagnostic_code, str):
            error += f" ({diagnostic_code})"
        return MetricResult(
            id=sample.id,
            metric=metric,
            decision=None,
            score=None,
            evaluator="llm_judge",
            provider="groq",
            model=model,
            status="error",
            escalated=True,
            error=error,
            error_stage="judge",
            jev_answer=prior.jev_answer if prior else None,
            jev_probabilities=prior.jev_probabilities if prior else None,
            jev_confidence=prior.jev_confidence if prior else None,
            decision_model_provider=prior.provider if prior else getattr(decision_provider, "provider", None),
            decision_model=prior.model if prior else getattr(decision_provider, "model", None),
            decision_model_decision=prior.decision if prior else None,
            decision_model_score=prior.score if prior else None,
            decision_model_confidence=prior.confidence if prior else None,
            decision_model_probabilities=prior.probabilities if prior else None,
            decision_model_answer_type=prior.answer_type if prior else None,
            decision_model_answer=prior.raw_answer if prior else None,
            decision_model_reason=prior.reason if prior else None,
            decision_model_evidence=prior.decision_model_evidence if prior else None,
        )
    return _merge_judge_result(sample.id, metric, judged, prior, reason, decision_provider)


def _merge_judge_result(
    sample_id: str,
    metric: MetricName,
    judged: JudgeResponse,
    prior: MetricResult | None,
    reason: str | None,
    decision_provider: DecisionProvider | None,
) -> MetricResult:
    return MetricResult(
        id=sample_id,
        metric=metric,
        decision=judged.decision,
        score=judged.score,
        evaluator="llm_judge",
        provider=judged.provider,
        model=judged.model,
        escalated=True,
        failure_type=judged.failure_type,
        reason=judged.reason if reason is None else f"{judged.reason} (escalated: {reason})",
        reason_source="groq",
        evidence=judged.evidence,
        input_tokens=judged.input_tokens,
        output_tokens=judged.output_tokens,
        cost_usd=judged.cost_usd,
        jev_answer=prior.jev_answer if prior else None,
        jev_probabilities=prior.jev_probabilities if prior else None,
        jev_confidence=prior.jev_confidence if prior else None,
        decision_model_provider=prior.provider if prior else getattr(decision_provider, "provider", None),
        decision_model=prior.model if prior else getattr(decision_provider, "model", None),
        decision_model_decision=prior.decision if prior else None,
        decision_model_score=prior.score if prior else None,
        decision_model_confidence=prior.confidence if prior else None,
        decision_model_probabilities=prior.probabilities if prior else None,
        decision_model_answer_type=prior.answer_type if prior else None,
        decision_model_answer=prior.raw_answer if prior else None,
        decision_model_reason=prior.reason if prior else None,
        decision_model_evidence=prior.decision_model_evidence if prior else None,
    )


def _error_result(
    sample_id: str, metric: MetricName, provider: DecisionProvider, error: Exception
) -> MetricResult:
    return MetricResult(
        id=sample_id,
        metric=metric,
        decision=None,
        score=None,
        evaluator="decision_model",
        provider=getattr(provider, "provider", "unknown"),
        model=getattr(provider, "model", "unknown"),
        status="error",
        error=f"Decision evaluation failed: {type(error).__name__}",
        error_stage="decision_provider",
    )


def _sample_evaluation(
    sample_id: str, results: list[MetricResult], skips: list[MetricSkip]
) -> SampleEvaluation:
    return SampleEvaluation(
        id=sample_id,
        results=results,
        skipped=[{"metric": item.metric, "reason": item.reason} for item in skips],
    )


def _record_decision_provider(
    evaluation: SampleEvaluation, provider: DecisionProvider
) -> None:
    evaluation.decision_provider = getattr(provider, "provider", "unknown")
    evaluation.decision_model = getattr(provider, "model", "unknown")
