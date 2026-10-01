import json

import pytest
from pydantic import ValidationError

from rageval.dataset import DatasetLoadError, load_dataset
from rageval.models import EvaluationDataset, EvaluationSample

VALID_RECORD = {
    "id": "001",
    "question": "What is the refund policy?",
    "answer": "Refunds are available within 30 days.",
    "contexts": ["Refunds are available within 30 days of purchase."],
}


def test_load_jsonl_dataset(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(VALID_RECORD) + "\n", encoding="utf-8")

    dataset = load_dataset(path)

    assert len(dataset.samples) == 1
    assert dataset.samples[0].id == "001"
    assert dataset.samples[0].reference_answer is None


def test_load_csv_dataset_parses_json_fields(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text(
        'id,question,answer,contexts,reference_answer,reference_contexts,metadata\n'
        '001,"What is the refund policy?", "Refunds in 30 days.",'
        '"[""Refunds in 30 days of purchase."" ]",,,\n',
        encoding="utf-8",
    )

    sample = load_dataset(path).samples[0]

    assert sample.contexts == ["Refunds in 30 days of purchase."]
    assert sample.metadata is None


@pytest.mark.parametrize(
    "record, message",
    [
        ({"question": "Q", "answer": "A", "contexts": []}, "id"),
        ({**VALID_RECORD, "extra": True}, "extra"),
        ({**VALID_RECORD, "contexts": "not a list"}, "contexts"),
        ({**VALID_RECORD, "metadata": []}, "metadata"),
    ],
)
def test_invalid_jsonl_record_is_rejected(tmp_path, record, message):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(DatasetLoadError, match=message):
        load_dataset(path)


def test_invalid_jsonl_syntax_is_rejected_with_line_number(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"id":\n', encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="line 1 contains invalid JSON"):
        load_dataset(path)


def test_duplicate_ids_are_rejected_with_records(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    path.write_text(
        json.dumps(VALID_RECORD) + "\n" + json.dumps(VALID_RECORD), encoding="utf-8"
    )

    with pytest.raises(DatasetLoadError, match="duplicate id '001'.*records 1 and 2"):
        load_dataset(path)


def test_duplicate_ids_are_also_rejected_by_dataset_model():
    first = EvaluationSample.model_validate(VALID_RECORD)

    with pytest.raises(ValidationError, match="duplicate sample id"):
        EvaluationDataset(samples=[first, first])


def test_csv_requires_json_array_for_contexts(tmp_path):
    path = tmp_path / "invalid.csv"
    path.write_text("id,question,answer,contexts\n001,Q,A,plain text\n", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="column 'contexts'.*valid JSON"):
        load_dataset(path)