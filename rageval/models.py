"""Typed dataset and configuration models."""

from pathlib import Path
import math
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator, model_validator

MetricName = Literal[
    "context_relevance",
    "context_recall",
    "contextual_precision",
    "faithfulness",
    "answer_relevance",
    "answer_correctness",
]
OutputFormat = Literal["csv", "json", "markdown"]
ContextText = Annotated[StrictStr, Field(min_length=1)]


class EvaluationSample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: StrictStr = Field(min_length=1)
    question: StrictStr = Field(min_length=1)
    answer: StrictStr = Field(min_length=1)
    contexts: list[ContextText]
    reference_answer: StrictStr | None = Field(default=None, min_length=1)
    reference_contexts: list[ContextText] | None = None
    metadata: dict[str, object] | None = None


class EvaluationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    samples: list[EvaluationSample]

    @model_validator(mode="after")
    def ids_are_unique(self) -> "EvaluationDataset":
        seen: set[str] = set()
        duplicates: set[str] = set()
        for sample in self.samples:
            if sample.id in seen:
                duplicates.add(sample.id)
            seen.add(sample.id)
        if duplicates:
            duplicate_ids = ", ".join(sorted(duplicates))
            raise ValueError(f"duplicate sample id(s): {duplicate_ids}")
        return self


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["liquid", "openrouter", "groq"]
    model: StrictStr = Field(min_length=1)


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: ModelConfig = Field(default_factory=lambda: ModelConfig(
        provider="liquid", model="d1:free"
    ))
    judge: ModelConfig = Field(default_factory=lambda: ModelConfig(
        provider="groq", model="openai/gpt-oss-120b"
    ))

    @model_validator(mode="after")
    def providers_match_roles(self) -> "ModelsConfig":
        if self.decision.provider not in ("liquid", "openrouter"):
            raise ValueError("models.decision.provider must be 'liquid' or 'openrouter'")
        if self.judge.provider != "groq":
            raise ValueError("models.judge.provider must be 'groq' in this version")
        return self


class EscalationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    @field_validator("confidence_threshold")
    @classmethod
    def threshold_is_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("confidence_threshold must be finite")
        return value


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: Literal["adaptive"] = "adaptive"
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)


class ExecutionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concurrency: StrictInt = Field(default=8, ge=1)
    max_retries: StrictInt = Field(default=2, ge=0)


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: Path = Path("./reports")
    formats: list[OutputFormat] = Field(
        default_factory=lambda: ["csv", "json", "markdown"], min_length=1
    )

    @model_validator(mode="after")
    def formats_are_unique(self) -> "OutputConfig":
        if len(self.formats) != len(set(self.formats)):
            raise ValueError("output.formats must not contain duplicates")
        return self


class ModelPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["liquid", "openrouter", "groq"]
    model: StrictStr = Field(min_length=1)
    input_usd_per_million_tokens: float = Field(ge=0.0)
    output_usd_per_million_tokens: float = Field(ge=0.0)

    @field_validator("input_usd_per_million_tokens", "output_usd_per_million_tokens")
    @classmethod
    def rates_are_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("token pricing rates must be finite")
        return value


class PricingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelPricing] = Field(default_factory=list)

    @model_validator(mode="after")
    def model_prices_are_unique(self) -> "PricingConfig":
        keys = [(item.provider, item.model) for item in self.models]
        if len(keys) != len(set(keys)):
            raise ValueError("pricing.models must not repeat a provider/model pair")
        return self


class ModelPricing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["liquid", "openrouter", "groq"]
    model: StrictStr = Field(min_length=1)
    input_usd_per_million_tokens: float = Field(ge=0.0)
    output_usd_per_million_tokens: float = Field(ge=0.0)

    @field_validator("input_usd_per_million_tokens", "output_usd_per_million_tokens")
    @classmethod
    def rates_are_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("token pricing rates must be finite")
        return value


class PricingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelPricing] = Field(default_factory=list)

    @model_validator(mode="after")
    def model_prices_are_unique(self) -> "PricingConfig":
        keys = [(item.provider, item.model) for item in self.models]
        if len(keys) != len(set(keys)):
            raise ValueError("pricing.models must not repeat a provider/model pair")
        return self


class RagevalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetConfig
    metrics: list[MetricName] = Field(min_length=1)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)

    @model_validator(mode="after")
    def metrics_are_unique(self) -> "RagevalConfig":
        if len(self.metrics) != len(set(self.metrics)):
            raise ValueError("metrics must not contain duplicates")
        return self


class DecisionUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0.0)

    @field_validator("cost")
    @classmethod
    def cost_is_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("cost must be finite")
        return value


class ChoiceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["choice"]
    choice: StrictStr
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    probabilities: dict[StrictStr, float] | None = None
    reason: StrictStr | None = None
    explanation: StrictStr | None = None
    rationale: StrictStr | None = None
    evidence: object | None = None

    @field_validator("probabilities")
    @classmethod
    def probabilities_are_valid(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is not None and any(
            not math.isfinite(probability) or not 0.0 <= probability <= 1.0
            for probability in value.values()
        ):
            raise ValueError("probabilities must be finite values between 0 and 1")
        return value


class NoulAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["noul"]
    noul: float = Field(ge=0.0, le=1.0)
    reason: StrictStr | None = None
    explanation: StrictStr | None = None
    rationale: StrictStr | None = None
    evidence: object | None = None


class ScoreAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["score"]
    score: float
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    legend: dict[StrictStr, object] | None = None
    probabilities: dict[StrictStr, float] | None = None
    reason: StrictStr | None = None
    explanation: StrictStr | None = None
    rationale: StrictStr | None = None
    evidence: object | None = None

    @field_validator("probabilities")
    @classmethod
    def probabilities_are_valid(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is not None and any(
            not math.isfinite(probability) or not 0.0 <= probability <= 1.0
            for probability in value.values()
        ):
            raise ValueError("probabilities must be finite values between 0 and 1")
        return value


DecisionAnswer = Annotated[
    Union[ChoiceAnswer, NoulAnswer, ScoreAnswer], Field(discriminator="type")
]


class DecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answers: dict[StrictStr, DecisionAnswer]
    answer_errors: dict[StrictStr, StrictStr] = Field(default_factory=dict)
    id: StrictStr | None = None
    model: StrictStr
    provider: StrictStr | None = None
    usage: DecisionUsage = Field(default_factory=DecisionUsage)


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    claim: StrictStr
    support: StrictStr | None = None


FailureType = Literal[
    "unsupported_claim",
    "irrelevant_context",
    "missing_required_context",
    "incorrect_answer",
    "partially_correct_answer",
    "off_topic_answer",
    "contradicts_context",
    "other",
]
ErrorStage = Literal["decision_provider", "decision_response", "judge"]


class JudgeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    decision: StrictStr
    score: float = Field(ge=0.0, le=1.0)
    reason: StrictStr
    failure_type: FailureType | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    provider: StrictStr = "groq"
    model: StrictStr
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)

    @field_validator("cost_usd")
    @classmethod
    def cost_is_finite(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("cost_usd must be finite")
        return value


class MetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: StrictStr
    metric: MetricName
    decision: StrictStr | None
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    probabilities: dict[str, float] | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evaluator: Literal["decision_model", "llm_judge"] = "decision_model"
    decision_model_provider: StrictStr | None = None
    decision_model: StrictStr | None = None
    decision_model_decision: StrictStr | None = None
    decision_model_score: float | None = None
    decision_model_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    decision_model_probabilities: dict[str, float] | None = None
    decision_model_answer_type: Literal["choice", "score", "noul"] | None = None
    decision_model_answer: DecisionAnswer | None = None
    decision_model_reason: StrictStr | None = None
    decision_model_evidence: object | None = None
    provider: StrictStr
    model: StrictStr
    status: Literal["success", "error"] = "success"
    answer_type: Literal["choice", "score", "noul"] | None = None
    raw_answer: DecisionAnswer | None = None
    jev_answer: DecisionAnswer | None = None
    jev_probabilities: dict[str, float] | None = None
    jev_confidence: float | None = None
    escalated: bool = False
    failure_type: FailureType | None = None
    reason: StrictStr | None = None
    reason_source: Literal["liquid", "groq"] | None = None
    error: StrictStr | None = None
    error_stage: ErrorStage | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    input_tokens: StrictInt | None = Field(default=None, ge=0)
    output_tokens: StrictInt | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def status_matches_score(self) -> "MetricResult":
        if self.status == "success" and self.score is None:
            raise ValueError("successful metric results require a normalized score")
        if self.status == "error" and self.score is not None:
            raise ValueError("error metric results must not contain a score")
        return self


class SampleEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: StrictStr
    results: list[MetricResult]
    skipped: list["MetricSkipResult"] = Field(default_factory=list)
    decision_provider: StrictStr | None = None
    decision_model: StrictStr | None = None
    decision_input_tokens: StrictInt | None = Field(default=None, ge=0)
    decision_output_tokens: StrictInt | None = Field(default=None, ge=0)
    decision_cost_usd: float | None = Field(default=None, ge=0.0)


class MetricSkipResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    metric: MetricName
    reason: StrictStr
