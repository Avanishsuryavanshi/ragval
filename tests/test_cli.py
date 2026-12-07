from typer.testing import CliRunner

from rageval.cli import app

runner = CliRunner()


def test_validate_command_accepts_example_dataset():
    result = runner.invoke(app, ["validate", "examples/evaluation.jsonl"])

    assert result.exit_code == 0
    assert "Valid dataset: examples" in result.output
    assert "evaluation.jsonl (" in result.output
    assert " samples)" in result.output


def test_metrics_command_lists_required_fields():
    result = runner.invoke(app, ["metrics"])

    assert result.exit_code == 0
    assert "context_recall: question, contexts, reference_contexts" in result.output
    assert "contextual_precision: question, contexts, reference_contexts" in result.output
    assert "answer_correctness: question, answer, reference_answer" in result.output


def test_version_option():
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert "rageval 0.1.0" in result.output


def test_init_creates_starter_files_without_overwriting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    created = runner.invoke(app, ["init"])

    assert created.exit_code == 0
    assert (tmp_path / "rageval.yaml").is_file()
    assert (tmp_path / "data" / "evaluation.jsonl").is_file()
    starter_config = (tmp_path / "rageval.yaml").read_text(encoding="utf-8")
    assert "provider: liquid" in starter_config
    assert "- contextual_precision" in starter_config

    second_attempt = runner.invoke(app, ["init"])
    assert second_attempt.exit_code == 1
    assert "Refusing to overwrite" in second_attempt.output


def test_run_reports_metrics_that_are_skipped_for_missing_references(tmp_path):
    config_path = tmp_path / "rageval.yaml"
    config_path.write_text(
        "dataset:\n  path: ./data.jsonl\nmetrics:\n  - context_recall\n", encoding="utf-8"
    )
    (tmp_path / "data.jsonl").write_text(
        '{"id":"a","question":"Q","answer":"A","contexts":[]}\n',
        encoding="utf-8",
    )

    result = runner.invoke(app, ["run", str(config_path)])

    assert result.exit_code == 0
    assert "--------------" in result.output
    assert "Skipped metrics      1" in result.output
    assert "Reports:" in result.output
    assert list((tmp_path / "reports").glob("run_*/summary.json"))


def test_run_evaluates_and_writes_reports_with_mocked_providers(tmp_path, monkeypatch):
    from rageval import cli
    from rageval.models import DecisionResponse

    config_path = tmp_path / "rageval.yaml"
    config_path.write_text(
        "dataset:\n  path: ./data.jsonl\n"
        "metrics:\n  - faithfulness\n"
        "models:\n  decision:\n    provider: openrouter\n    model: typesafe/jev-1.13\n"
        "output:\n  directory: ./reports\n",
        encoding="utf-8",
    )
    (tmp_path / "data.jsonl").write_text(
        '{"id":"a","question":"Q","answer":"A","contexts":["Evidence"]}\n',
        encoding="utf-8",
    )

    class MockDecisionProvider:
        provider = "openrouter"
        model = "typesafe/jev-test"

        def __init__(self, **_kwargs):
            pass

        async def evaluate(self, state, questions):
            return DecisionResponse.model_validate(
                {
                    "model": self.model,
                    "provider": "TypeSafe",
                    "usage": {"input_tokens": 20, "output_tokens": 8, "cost": 0.001},
                    "answers": {
                        metric: {
                            "type": "choice",
                            "choice": "fully_supported",
                            "confidence": 0.98,
                            "probabilities": {"fully_supported": 0.98, "unsupported": 0.02},
                        }
                        for metric in questions
                    },
                }
            )

    class MockJudgeProvider:
        def __init__(self, **_kwargs):
            pass

    monkeypatch.setattr(cli, "OpenRouterJevProvider", MockDecisionProvider)
    monkeypatch.setattr(cli, "GroqJudgeProvider", MockJudgeProvider)
    monkeypatch.setenv("OPENROUTER_API_KEY", "mock-key")
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")

    result = runner.invoke(app, ["run", str(config_path)])

    assert result.exit_code == 0
    assert "Faithfulness" in result.output
    assert "100.0%" in result.output
    run_directory = next((tmp_path / "reports").glob("run_*"))
    assert (run_directory / "results.csv").is_file()
    assert (run_directory / "summary.json").is_file()
    assert (run_directory / "report.md").is_file()
    assert (run_directory / "failures.csv").is_file()


def test_public_async_sdk_returns_summary_and_report_path(monkeypatch, tmp_path):
    import asyncio

    import rageval

    async def fake_run_config(_config):
        return tmp_path / "run_test", {"samples": 3}

    monkeypatch.setattr("rageval.cli.run_config", fake_run_config)
    result = asyncio.run(rageval.evaluate("custom.yaml"))

    assert result.summary == {"samples": 3}
    assert result.report_directory == tmp_path / "run_test"


def test_run_selects_liquid_default_without_openrouter_or_groq_keys(tmp_path, monkeypatch):
    from rageval import cli
    from rageval.models import DecisionResponse

    config_path = tmp_path / "rageval.yaml"
    config_path.write_text(
        "dataset:\n  path: ./data.jsonl\nmetrics:\n  - faithfulness\n"
        "output:\n  directory: ./reports\n",
        encoding="utf-8",
    )
    (tmp_path / "data.jsonl").write_text(
        '{"id":"a","question":"Q","answer":"A","contexts":["Evidence"]}\n',
        encoding="utf-8",
    )
    selected = []

    class MockLiquidProvider:
        provider = "liquid"
        model = "d1:free"

        def __init__(self, **_kwargs):
            selected.append(self.provider)

        async def evaluate(self, state, questions):
            return DecisionResponse.model_validate(
                {
                    "provider": self.provider,
                    "model": self.model,
                    "usage": {},
                    "answers": {
                        metric: {
                            "type": "choice",
                            "choice": "fully_supported",
                            "confidence": 0.99,
                            "probabilities": {"fully_supported": 0.99, "unsupported": 0.01},
                        }
                        for metric in questions
                    },
                }
            )

    monkeypatch.setattr(cli, "LiquidDecisionProvider", MockLiquidProvider)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("LIQUID_API_KEY", "selected-provider-key")

    result = runner.invoke(app, ["run", str(config_path)])

    assert result.exit_code == 0
    assert selected == ["liquid"]
    assert "Faithfulness" in result.output
