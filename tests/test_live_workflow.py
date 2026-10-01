"""Live integration test for Liquid d1:free -> Groq -> local reports.

Loads API keys from .env and runs directly when this test file is executed.
This test calls real provider APIs and may consume API credits.
"""

import asyncio
import os
from pathlib import Path

import httpx
import pytest
from dotenv import load_dotenv

from rageval.engine import evaluate_dataset
from rageval.models import EvaluationSample, RagevalConfig
from rageval.providers.groq_judge import GroqJudgeProvider
from rageval.providers.liquid import LiquidDecisionProvider
from rageval.reports import write_reports

load_dotenv()
LIVE_TEST_ENABLED = os.getenv("RAGVAL_LIVE_TEST") == "1"


@pytest.mark.live_provider
@pytest.mark.skipif(
    not LIVE_TEST_ENABLED,
    reason="Set RAGVAL_LIVE_TEST=1 to enable real provider calls.",
)
def test_live_liquid_to_groq_and_local_reports():
    """Exercise real Liquid -> forced Groq escalation -> local reports."""

    liquid_key = os.getenv("LIQUID_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    if not liquid_key or not groq_key:
        pytest.fail(
            "LIQUID_API_KEY and GROQ_API_KEY must be present in .env."
        )

    sample = EvaluationSample.model_validate(
        {
            "id": "live-smoke-001",
            "question": "What is the refund period?",
            "answer": "Customers can request a refund within 60 days.",
            "contexts": [
                "Customers can request a refund within 30 days of purchase."
            ],
        }
    )

    output_directory = Path(
        os.getenv(
            "RAGVAL_LIVE_OUTPUT",
            str(Path.cwd() / "reports" / "live-smoke"),
        )
    ).resolve()

    async def run_workflow():
        async with httpx.AsyncClient(timeout=90.0) as client:
            decision_provider = LiquidDecisionProvider(
                api_key=liquid_key,
                model="d1:free",
                max_retries=2,
                client=client,
            )

            judge_provider = GroqJudgeProvider(
                api_key=groq_key,
                model="openai/gpt-oss-120b",
                max_retries=2,
                client=client,
            )

            evaluations = await evaluate_dataset(
                samples=[sample],
                metrics=["faithfulness"],
                decision_provider=decision_provider,
                judge_provider=judge_provider,
                concurrency=1,
                # Force Groq escalation so this test exercises both providers.
                confidence_threshold=1.01,
            )

        config = RagevalConfig.model_validate(
            {
                "dataset": {
                    "path": "synthetic-live-smoke-data.jsonl"
                },
                "metrics": ["faithfulness"],
                "models": {
                    "decision": {
                        "provider": "liquid",
                        "model": "d1:free",
                    },
                    "judge": {
                        "provider": "groq",
                        "model": "openai/gpt-oss-120b",
                    },
                },
                "output": {
                    "directory": str(output_directory),
                    "formats": ["csv", "json", "markdown"],
                },
            }
        )

        report_directory, summary = write_reports(
            evaluations,
            1,
            config,
        )

        return evaluations[0], report_directory, summary

    evaluation, report_directory, summary = asyncio.run(run_workflow())
    result = evaluation.results[0]

    assert result.status == "success", result.error
    assert result.evaluator == "llm_judge"
    assert result.escalated is True

    assert result.decision_model_answer is not None

    assert result.decision in {
        "fully_supported",
        "partially_supported",
        "unsupported",
    }
    assert 0.0 <= result.score <= 1.0

    assert summary["samples"] == 1
    assert summary["evaluation"]["llm_judge_cases"] == 1
    assert summary["evaluation"]["escalated_cases"] == 1

    assert (report_directory / "results.csv").is_file()
    assert (report_directory / "failures.csv").is_file()
    assert (report_directory / "summary.json").is_file()
    assert (report_directory / "report.md").is_file()

    print(f"Live provider smoke reports: {report_directory}")