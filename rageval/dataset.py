"""Strict JSONL and CSV dataset loading."""

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .models import EvaluationDataset, EvaluationSample

REQUIRED_FIELDS = {"id", "question", "answer", "contexts"}
OPTIONAL_FIELDS = {"reference_answer", "reference_contexts", "metadata"}
ALLOWED_FIELDS = REQUIRED_FIELDS | OPTIONAL_FIELDS
JSON_FIELDS = {"contexts", "reference_contexts", "metadata"}


class DatasetLoadError(ValueError):
    """Raised when a dataset cannot be parsed or violates the input contract."""


def load_dataset(path: str | Path) -> EvaluationDataset:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetLoadError(f"dataset file does not exist: {dataset_path}")

    suffix = dataset_path.suffix.lower()
    if suffix not in (".jsonl", ".csv"):
        raise DatasetLoadError("dataset format must use a .jsonl or .csv extension")
    try:
        records = _load_jsonl(dataset_path) if suffix == ".jsonl" else _load_csv(dataset_path)
    except OSError as exc:
        raise DatasetLoadError(f"could not read dataset {dataset_path}: {exc.strerror or type(exc).__name__}") from exc

    samples: list[EvaluationSample] = []
    first_record_by_id: dict[str, int] = {}
    for record_number, record in enumerate(records, start=1):
        try:
            sample = EvaluationSample.model_validate(record)
        except ValidationError as exc:
            raise DatasetLoadError(
                f"{dataset_path}: record {record_number} is invalid:\n{exc}"
            ) from exc

        if sample.id in first_record_by_id:
            first_record = first_record_by_id[sample.id]
            raise DatasetLoadError(
                f"{dataset_path}: duplicate id {sample.id!r} in records "
                f"{first_record} and {record_number}"
            )
        first_record_by_id[sample.id] = record_number
        samples.append(sample)

    try:
        return EvaluationDataset(samples=samples)
    except ValidationError as exc:
        raise DatasetLoadError(f"{dataset_path}: invalid dataset:\n{exc}") from exc


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetLoadError(
                        f"{path}: line {line_number} contains invalid JSON: {exc.msg}"
                    ) from exc
                if not isinstance(value, dict):
                    raise DatasetLoadError(
                        f"{path}: line {line_number} must contain a JSON object"
                    )
                records.append(value)
    except UnicodeDecodeError as exc:
        raise DatasetLoadError(f"{path}: file must be UTF-8 encoded") from exc
    return records


def _load_csv(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            headers = reader.fieldnames
            if headers is None:
                raise DatasetLoadError(f"{path}: CSV file is missing a header row")
            if len(headers) != len(set(headers)):
                raise DatasetLoadError(f"{path}: CSV header names must be unique")
            missing_headers = sorted(REQUIRED_FIELDS - set(headers))
            unknown_headers = sorted(set(headers) - ALLOWED_FIELDS)
            if missing_headers:
                raise DatasetLoadError(
                    f"{path}: CSV is missing required column(s): {', '.join(missing_headers)}"
                )
            if unknown_headers:
                raise DatasetLoadError(
                    f"{path}: unsupported CSV column(s): {', '.join(unknown_headers)}"
                )

            for record_number, row in enumerate(reader, start=1):
                if None in row:
                    raise DatasetLoadError(
                        f"{path}: CSV record {record_number} has more values than headers"
                    )
                record: dict[str, Any] = {}
                for field, value in row.items():
                    if field in JSON_FIELDS:
                        if value == "" and field in OPTIONAL_FIELDS:
                            continue
                        try:
                            record[field] = json.loads(value)
                        except (json.JSONDecodeError, TypeError) as exc:
                            raise DatasetLoadError(
                                f"{path}: CSV record {record_number}, column {field!r} "
                                "must contain valid JSON"
                            ) from exc
                    elif field in OPTIONAL_FIELDS and value == "":
                        continue
                    else:
                        record[field] = value
                records.append(record)
    except UnicodeDecodeError as exc:
        raise DatasetLoadError(f"{path}: file must be UTF-8 encoded") from exc
    return records