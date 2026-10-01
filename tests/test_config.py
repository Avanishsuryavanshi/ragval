import pytest

from rageval.config import ConfigLoadError, load_config

CONFIG = """dataset:\n  path: ./data/evaluation.jsonl\nmetrics:\n  - faithfulness\n"""


def test_config_defaults_and_resolves_paths_relative_to_config(tmp_path):
    config_path = tmp_path / "rageval.yaml"
    config_path.write_text(CONFIG, encoding="utf-8")

    config = load_config(config_path)

    assert config.dataset.path == (tmp_path / "data" / "evaluation.jsonl").resolve()
    assert config.output.directory == (tmp_path / "reports").resolve()
    assert config.execution.concurrency == 8
    assert config.execution.max_retries == 2
    assert config.models.decision.provider == "liquid"
    assert config.models.decision.model == "d1:free"


@pytest.mark.parametrize(
    "yaml_text, message",
    [
        ("dataset: [broken", "invalid YAML"),
        ("[]", "YAML object"),
        (CONFIG + "api_key: secret\n", "extra_forbidden"),
        (
            "dataset:\n  path: data.jsonl\nmetrics:\n  - faithfulness\n"
            "models:\n  decision:\n    provider: groq\n    model: unexpected\n",
            "models.decision.provider must be 'liquid' or 'openrouter'",
        ),
        ("dataset:\n  path: data.jsonl\nmetrics:\n  - made_up\n", "made_up"),
        ("dataset:\n  path: data.jsonl\nmetrics:\n  - faithfulness\noutput:\n  formats: []\n", "at least 1 item"),
        (
            "dataset:\n  path: data.jsonl\nmetrics:\n  - faithfulness\n"
            "evaluation:\n  escalation:\n    confidence_threshold: .nan\n",
            "less than or equal to 1",
        ),
        (
            "dataset:\n  path: data.jsonl\nmetrics:\n  - faithfulness\n"
            "execution:\n  concurrency: 0\n",
            "greater than or equal to 1",
        ),
        (
            "dataset:\n  path: data.jsonl\nmetrics:\n  - faithfulness\n"
            "execution:\n  concurrency: 1.5\n",
            "valid integer",
        ),
    ],
)
def test_invalid_config_is_rejected(tmp_path, yaml_text, message):
    path = tmp_path / "rageval.yaml"
    path.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ConfigLoadError, match=message):
        load_config(path)