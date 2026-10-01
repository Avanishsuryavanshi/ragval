"""Confidence-based routing from Jev decisions to the strong judge."""

import math

from .models import ChoiceAnswer, MetricResult, NoulAnswer, ScoreAnswer


def should_escalate(result: MetricResult, confidence_threshold: float) -> bool:
    """Return whether a Jev result is too uncertain to accept as-is.

    The threshold is a configurable routing heuristic, not an accuracy claim.
    """
    if not math.isfinite(confidence_threshold) or not 0.0 <= confidence_threshold <= 1.0:
        return True

    answer = result.raw_answer
    if answer is None or result.status != "success":
        return True

    if isinstance(answer, ChoiceAnswer):
        probability = (answer.probabilities or {}).get(answer.choice)
        signals = [value for value in (probability, answer.confidence) if value is not None]
        return (
            not signals
            or any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in signals)
            or min(signals) < confidence_threshold
        )

    if isinstance(answer, NoulAnswer):
        certainty = max(answer.noul, 1.0 - answer.noul)
        return certainty < confidence_threshold

    if isinstance(answer, ScoreAnswer):
        return answer.confidence is None or answer.confidence < confidence_threshold

    return True