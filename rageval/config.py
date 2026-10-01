"""YAML configuration loading and validation."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from .models import RagevalConfig


class ConfigLoadError(ValueError):
    """Raised when configuration YAML is malformed or invalid."""


def load_config(path: str | Path) -> RagevalConfig:
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise ConfigLoadError(f"configuration file does not exist: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as file:
            raw_config = yaml.safe_load(file)
    except OSError as exc:
        raise ConfigLoadError(
            f"could not read configuration {config_path}: {exc.strerror or type(exc).__name__}"
        ) from exc
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigLoadError(f"{config_path}: invalid YAML: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise ConfigLoadError(f"{config_path}: configuration must be a YAML object")

    try:
        config = RagevalConfig.model_validate(raw_config)
    except ValidationError as exc:
        raise ConfigLoadError(f"{config_path}: invalid configuration:\n{exc}") from exc

    base_directory = config_path.parent
    dataset_path = _resolve_from(base_directory, config.dataset.path)
    output_directory = _resolve_from(base_directory, config.output.directory)
    return config.model_copy(
        update={
            "dataset": config.dataset.model_copy(update={"path": dataset_path}),
            "output": config.output.model_copy(update={"directory": output_directory}),
        }
    )


def _resolve_from(base_directory: Path, path: Path) -> Path:
    return path if path.is_absolute() else (base_directory / path).resolve()