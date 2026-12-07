"""Metric input requirements, shared model rubrics, and result normalization."""

from dataclasses import dataclass
from collections.abc import Iterable
import math
from typing import cast

from .models import (
    ChoiceAnswer,
    DecisionAnswer,
    DecisionResponse,
    EvaluationSample,
    MetricName,
    MetricResult,
    NoulAnswer,
    SampleEvaluation,
    ScoreAnswer,
)

METRIC_REQUIREMENTS: dict[MetricName, tuple[str, ...]] = {
    "context_relevance": ("question", "contexts"),
    "context_recall": ("question", "contexts", "reference_contexts"),
    "contextual_precision": ("question", "contexts", "reference_contexts"),
    "faithfulness": ("question", "answer", "contexts"),
    "answer_relevance": ("question", "answer"),
    "answer_correctness": ("question", "answer", "reference_answer"),
}

METRIC_QUESTIONS: dict[MetricName, dict[str, object]] = {
    "context_relevance": {
        "type": "score",
        "instructions": "How relevant are the retrieved contexts to answering the user's question?",
        "criteria": [
            "The contexts are mostly irrelevant and do not provide useful information for the question.",
            "The contexts contain some relevant information, but substantial information is irrelevant or missing.",
            "The contexts are strongly relevant to the question and contain useful evidence for answering it.",
        ],
    },
    "context_recall": {
        "type": "score",
        "instructions": "Treat reference_contexts as trusted relevant evidence. Compare the information needed from those references with the information present in the retrieved contexts. Measure coverage of reference information, not merely general relevance to the question.",
        "criteria": [
            "Little or none of the answer-relevant information in reference_contexts is present in the retrieved contexts.",
            "Some answer-relevant information from reference_contexts is present, but important information is missing.",
            "The retrieved contexts cover nearly all answer-relevant information in reference_contexts.",
        ],
    },
    "contextual_precision": {
        "type": "choice",
        "instructions": "Treat reference_contexts as trusted examples of relevant evidence. Judge contexts in their original retrieval order. Relevant evidence near the beginning is better than the same evidence appearing only after irrelevant chunks. Do not score highly merely because a relevant chunk appears somewhere in the list.",
        "criteria": {
            "well_ranked": "Most answer-relevant retrieved evidence appears near the beginning of the ordered contexts, with few irrelevant chunks ranked ahead of it.",
            "mixed_ranking": "The retrieved contexts include relevant evidence, but irrelevant chunks precede some useful evidence or relevance is inconsistently ranked.",
            "poorly_ranked": "No retrieved context is relevant to the reference evidence, or relevant evidence appears only after most retrieved chunks are irrelevant.",
        },
    },
    "faithfulness": {
        "type": "choice",
        "instructions": "Is the generated answer supported by the retrieved contexts?",
        "criteria": {
            "fully_supported": "Every substantive factual claim in the answer is supported by the provided contexts.",
            "partially_supported": "The answer is substantially supported, but at least one material claim is unsupported, overstated, or cannot be established from the contexts.",
            "unsupported": "The answer is mostly unsupported, contradicts the contexts, or relies on material information absent from them.",
        },
    },
    "answer_relevance": {
        "type": "choice",
        "instructions": "How well does the answer address the user's question?",
        "criteria": {
            "direct": "The answer directly and sufficiently addresses the question without major irrelevant content.",
            "partial": "The answer addresses the question but is incomplete, indirect, or contains meaningful irrelevant content.",
            "poor": "The answer does not actually answer the question or is substantially off-topic.",
        },
    },
    "answer_correctness": {
        "type": "choice",
        "instructions": "Compare the generated answer with the reference answer, allowing semantically equivalent wording.",
        "criteria": {
            "correct": "The generated answer is factually equivalent to the reference answer and includes its important information.",
            "partially_correct": "The generated answer contains some correct reference information but omits or misstates an important part.",
            "incorrect": "The generated answer conflicts with the reference answer or fails to convey its important information.",
        },
    },
}

CHOICE_SCORES: dict[MetricName, dict[str, float]] = {
    "contextual_precision": {"well_ranked": 1.0, "mixed_ranking": 0.5, "poorly_ranked": 0.0},
    "faithfulness": {"fully_supported": 1.0, "partially_supported": 0.5, "unsupported": 0.0},
    "answer_relevance": {"direct": 1.0, "partial": 0.5, "poor": 0.0},
    "answer_correctness": {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0},
}

SCORE_DECISIONS: dict[MetricName, tuple[str, str, str]] = {
    "context_relevance": ("irrelevant", "partially_relevant", "strongly_relevant"),
    "context_recall": ("missing", "partial", "complete"),
}
REASON_SUFFIX = "__reason"
EVIDENCE_SUFFIX = "__evidence"
FAILURE_TYPE_SUFFIX = "__failure_type"
FAILURE_TYPE_CHOICES: dict[MetricName, dict[str, str]] = {
    "context_relevance": {"no_failure": "Contexts are relevant.", "irrelevant_context": "Contexts are irrelevant."},
    "context_recall": {"no_failure": "Reference information is covered.", "missing_required_context": "Required reference information is missing."},
    "contextual_precision": {"no_failure": "Relevant context is appropriately ranked.", "irrelevant_context": "Irrelevant context is ranked ahead of relevant context."},
    "faithfulness": {"no_failure": "Answer is supported.", "unsupported_claim": "Answer includes an unsupported claim.", "contradicts_context": "Answer conflicts with context."},
    "answer_relevance": {"no_failure": "Answer addresses the question.", "off_topic_answer": "Answer does not address the question."},
    "answer_correctness": {"no_failure": "Answer matches the reference.", "partially_correct_answer": "Answer omits or misstates important reference information.", "incorrect_answer": "Answer conflicts with the reference."},
}


@dataclass(frozen=True)
class MetricSkip:
    sample_id: str
    metric: str
    reason: str


class MetricValidationError(ValueError):
    """Raised when a requested metric is not supported."""


def validate_metric_dependencies(
    samples: Iterable[EvaluationSample], metrics: Iterable[str]
) -> list[MetricSkip]:
    """Return per-sample skip explanations for metrics missing optional inputs."""
    sample_list = list(samples)
    metric_list = list(metrics)
    unknown_metrics = sorted(set(metric_list) - set(METRIC_REQUIREMENTS))
    if unknown_metrics:
        names = ", ".join(unknown_metrics)
        raise MetricValidationError(f"unsupported metric(s): {names}")

    skipped: list[MetricSkip] = []
    for sample in sample_list:
        for metric in metric_list:
            missing = [
                field
                for field in METRIC_REQUIREMENTS[metric]  # type: ignore[index]
                if getattr(sample, field) is None
            ]
            if metric in ("context_recall", "contextual_precision") and sample.reference_contexts == []:
                missing.append("non-empty reference_contexts")
            if missing:
                skipped.append(
                    MetricSkip(
                        sample_id=sample.id,
                        metric=metric,
                        reason=f"{metric} requires {', '.join(missing)}",
                    )
                )
    return skipped


def build_decision_request(
    sample: EvaluationSample, metrics: Iterable[str]
) -> tuple[dict[str, object], dict[str, dict[str, object]], list[MetricSkip]]:
    """Build one state and a set of all available requested metric questions."""
    metric_list = list(metrics)
    skips = validate_metric_dependencies([sample], metric_list)
    skipped_metrics = {item.metric for item in skips}
    active_metrics = [metric for metric in metric_list if metric not in skipped_metrics]

    required_fields = {
        field
        for metric in active_metrics
        for field in METRIC_REQUIREMENTS[metric]  # type: ignore[index]
    }
    state = {
        field: getattr(sample, field)
        for field in ("question", "answer", "contexts", "reference_answer", "reference_contexts")
        if field in required_fields
    }
    questions: dict[str, dict[str, object]] = {
        metric: METRIC_QUESTIONS[metric]  # type: ignore[index]
        for metric in active_metrics
    }
    for metric in active_metrics:
        metric_name = cast(MetricName, metric)
        questions[f"{metric}{REASON_SUFFIX}"] = _reason_question(metric_name)
        questions[f"{metric}{EVIDENCE_SUFFIX}"] = _evidence_question(sample, metric_name)
        questions[f"{metric}{FAILURE_TYPE_SUFFIX}"] = _failure_type_question(metric_name)
    return state, questions, skips


build_jev_request = build_decision_request


def build_sample_results(
    sample: EvaluationSample,
    metrics: Iterable[str],
    response: DecisionResponse,
) -> SampleEvaluation:
    """Convert a validated provider response into normalized per-metric results."""
    metric_list = list(metrics)
    state, questions, skips = build_decision_request(sample, metric_list)
    del state
    results: list[MetricResult] = []
    for metric in metric_list:
        if metric in {item.metric for item in skips}:
            continue
        if metric in response.answer_errors:
            results.append(_metric_error(sample.id, metric, response, response.answer_errors[metric]))
        elif metric not in response.answers:
            results.append(_metric_error(sample.id, metric, response, "provider omitted this metric answer"))
        else:
            try:
                results.append(_metric_result(sample, metric, response.answers[metric], response))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                results.append(
                    _metric_error(
                        sample.id,
                        metric,
                        response,
                        f"invalid metric answer ({type(exc).__name__})",
                    )
                )
    return SampleEvaluation(
        id=sample.id,
        results=results,
        skipped=[{"metric": item.metric, "reason": item.reason} for item in skips],
    )


def _metric_result(
    sample: EvaluationSample,
    metric: str,
    answer: DecisionAnswer,
    response: DecisionResponse,
) -> MetricResult:
    metric_name = cast(MetricName, metric)
    if isinstance(answer, ChoiceAnswer):
        scores = CHOICE_SCORES[metric_name]
        if answer.choice not in scores:
            raise ValueError(f"decision provider returned unknown choice for {metric}")
        score = scores[answer.choice]
        decision = answer.choice
        probabilities = answer.probabilities
        confidence = answer.confidence
    elif isinstance(answer, ScoreAnswer):
        if metric_name not in ("context_relevance", "context_recall"):
            raise ValueError(f"decision provider returned a score answer for choice metric {metric}")
        if not math.isfinite(answer.score) or answer.score < 0.0 or answer.score > 2.0:
            raise ValueError(f"decision provider returned out-of-range score for {metric}")
        score = answer.score / 2.0
        levels = SCORE_DECISIONS[metric_name]
        level = min(2, max(0, int(answer.score + 0.5)))
        decision = levels[level]
        probabilities = answer.probabilities
        confidence = answer.confidence
    elif isinstance(answer, NoulAnswer):
        raise ValueError(f"Noul answers are not configured for metric {metric}")
    else:
        raise ValueError(f"Unsupported Jev answer type for {metric}")

    returned_reason = answer.explanation or answer.rationale or answer.reason
    selected_reason = _liquid_reason(
        metric_name, response.answers.get(f"{metric}{REASON_SUFFIX}")
    )
    return MetricResult(
        id=sample.id,
        metric=metric_name,
        decision=decision,
        score=score,
        probabilities=probabilities,
        confidence=confidence,
        provider=response.provider or "unknown",
        model=response.model,
        answer_type=answer.type,
        raw_answer=answer,
        jev_answer=answer,
        jev_probabilities=probabilities,
        jev_confidence=confidence,
        reason=returned_reason or selected_reason,
        reason_source="liquid" if returned_reason or selected_reason else None,
        decision_model_reason=returned_reason or selected_reason,
        decision_model_evidence=answer.evidence or _liquid_evidence(
            sample, metric_name, response.answers.get(f"{metric}{EVIDENCE_SUFFIX}")
        ),
        failure_type=_liquid_failure_type(
            metric_name, response.answers.get(f"{metric}{FAILURE_TYPE_SUFFIX}")
        ),
    )


def _reason_choices(metric: MetricName) -> dict[str, str]:
    criteria = METRIC_QUESTIONS[metric]["criteria"]
    if isinstance(criteria, dict):
        return criteria
    return dict(zip(SCORE_DECISIONS[metric], criteria, strict=True))


def _reason_question(metric: MetricName) -> dict[str, object]:
    return {
        "type": "choice",
        "instructions": (
            "Select the rubric category that best explains the metric judgment. "
            "This is a structured reason category, not a free-form explanation."
        ),
        "criteria": _reason_choices(metric),
    }


def _evidence_candidates(sample: EvaluationSample, metric: MetricName) -> dict[str, str]:
    if metric in ("context_relevance", "context_recall", "contextual_precision", "faithfulness"):
        return {f"context_{index + 1}": value for index, value in enumerate(sample.contexts)}
    if metric == "answer_relevance":
        return {"answer": sample.answer}
    return {"reference_answer": sample.reference_answer or ""}


def _evidence_question(sample: EvaluationSample, metric: MetricName) -> dict[str, object]:
    candidates = _evidence_candidates(sample, metric)
    return {
        "type": "choice",
        "instructions": (
            "Select the single provided input item most relevant to the metric judgment. "
            "Select no_evidence when no candidate supports the judgment."
        ),
        "criteria": {"no_evidence": "No provided input item supports the judgment.", **candidates},
    }


def _liquid_reason(metric: MetricName, answer: DecisionAnswer | None) -> str | None:
    if not isinstance(answer, ChoiceAnswer) or answer.choice not in _reason_choices(metric):
        return None
    return f"Liquid reason category '{answer.choice}': {_reason_choices(metric)[answer.choice]}"


def _liquid_evidence(
    sample: EvaluationSample, metric: MetricName, answer: DecisionAnswer | None
) -> object | None:
    if not isinstance(answer, ChoiceAnswer):
        return None
    candidates = _evidence_candidates(sample, metric)
    if answer.choice == "no_evidence":
        return {"choice": "no_evidence", "content": None}
    if answer.choice not in candidates:
        return None
    return {"choice": answer.choice, "content": candidates[answer.choice]}


def _failure_type_question(metric: MetricName) -> dict[str, object]:
    return {
        "type": "choice",
        "instructions": "Select the standardized failure category for this metric, or no_failure.",
        "criteria": FAILURE_TYPE_CHOICES[metric],
    }


def _liquid_failure_type(metric: MetricName, answer: DecisionAnswer | None) -> str | None:
    if not isinstance(answer, ChoiceAnswer) or answer.choice == "no_failure":
        return None
    return answer.choice if answer.choice in FAILURE_TYPE_CHOICES[metric] else None


def _metric_error(
    sample_id: str, metric: MetricName, response: DecisionResponse, message: str
) -> MetricResult:
    return MetricResult(
        id=sample_id,
        metric=metric,
        decision=None,
        score=None,
        evaluator="decision_model",
        provider=response.provider or "unknown",
        model=response.model,
        status="error",
        error=message,
        error_stage="decision_response",
    )
