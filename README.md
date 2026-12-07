# rageval

A Python CLI and SDK for evaluating the outputs of an existing retrieval-augmented generation (RAG) system with structured model judgments and local reports.

Rageval evaluates data you provide. It does not retrieve documents, generate answers, host a backend, store results in a database, or provide a dashboard. Evaluation orchestration and reports run locally; model inference is performed by the external provider selected in configuration.

## Workflow

```text
Dataset
  -> strict validation
  -> metric-specific state and rubric
  -> Liquid d1.2 (default) or OpenRouter TypeSafe Jev
  -> normalize decision, score, probabilities, and confidence
  -> confidence routing
       confident -> accept decision-provider result
       uncertain -> Groq judge replaces decision-provider result
  -> local CSV, JSON, and Markdown reports
```

All requested metrics for a sample are grouped into one decision-provider request. Dataset samples run with bounded concurrency. Decision-provider and Groq scores are never averaged.

## Supported Metrics

| Metric | Required fields | What it evaluates |
|---|---|---|
| `context_relevance` | `question`, `contexts` | Whether retrieved chunks are useful for answering the question. |
| `context_recall` | `question`, `contexts`, `reference_contexts` | Whether retrieved contexts cover the answer-relevant information in the trusted reference contexts. |
| `contextual_precision` | `question`, `contexts`, `reference_contexts` | Whether relevant retrieved evidence is ranked early rather than after irrelevant chunks. |
| `faithfulness` | `question`, `answer`, `contexts` | Whether factual claims in the generated answer are supported by retrieved evidence. |
| `answer_relevance` | `question`, `answer` | Whether the answer addresses the user's question. |
| `answer_correctness` | `question`, `answer`, `reference_answer` | Whether the generated answer is correct relative to the trusted reference answer. |

Metrics requiring absent optional reference data are skipped per sample with an explanation. No reference data is fabricated.

### Reference contexts and ranking semantics

`reference_contexts` is an ordered array of trusted relevant/answer-bearing evidence. `context_recall` receives both this reference evidence and the retrieved `contexts`, and the rubric asks the model to judge coverage of reference information. It is not a string-overlap calculation.

`contextual_precision` receives the same reference evidence and the retrieved contexts in their original list order. Its structured model decision distinguishes well-ranked, mixed, and poorly ranked evidence. This is a ranking-sensitive model judgment, not deterministic average precision: the schema does not contain per-retrieved-chunk relevance labels, so the framework does not invent them or claim an exact classical IR precision formula. Empty `reference_contexts` are treated as missing ground truth and cause both reference-based context metrics to be skipped.

## Providers and Adaptive Routing

### Decision provider

Liquid is the default:

```yaml
models:
  decision:
    provider: liquid
    model: d1.2
```

OpenRouter with TypeSafe Jev remains supported. Switch by changing the decision section:

```yaml
models:
  decision:
    provider: openrouter
    model: typesafe/jev-1.13
```

Both adapters implement the same `DecisionProvider.evaluate(state, questions) -> DecisionResponse` interface. They return shared typed Choice, Score, and Noul answer models; metric normalization and the engine are provider-agnostic. Liquid's `d1.2` identifier is a model name; check Liquid's current documentation for availability and pricing.

For each metric, Liquid receives one grouped request containing the main metric decision plus structured `reason`, `evidence`, and `failure_type` choices. The reason and evidence fields are mapped from the actual Liquid selections; they are not free-form Liquid explanations. Evidence choices identify an item from that metric's supplied sample fields. Liquid-reported input/output tokens are stored once per sample in the summary and repeated on that sample's metric rows with a shared-per-sample label.

### Groq judge and confidence threshold

Groq is the strong judge, default model `openai/gpt-oss-120b`. The starting threshold is `0.85`, configurable in YAML. Choice routing inspects the selected-label probability and returned confidence; score routing needs confidence; Noul routing measures distance from 0.5. Missing or invalid signals are uncertain. Confidence is a routing signal, not a calibrated accuracy guarantee; calibrate the threshold on representative labeled data.

Groq is called only for uncertain/malformed metric decisions. It receives fields required by that metric and the same metric rubric. A successful Groq result becomes final, while the original decision-model result remains in the result's `decision_model_*` fields. Errors remain errors and do not fall back to a fabricated score.

Groq errors distinguish provider availability from response validation. `GroqTransientError (http_429)` means Groq rate-limited the request; network timeout/error and other HTTP 5xx failures have separate codes. The adapter honors `Retry-After` and applies the configured retries (`max_retries: 2` allows three total attempts). Rate limits are organization/account-specific and may apply to requests or tokens; repeated 429s after retries need provider-side quota review or a lower request rate ([Groq rate limits](https://console.groq.com/docs/rate-limits)). `GroqMalformedResponseError` means an HTTP-success response failed a named validation step such as `missing_choices`, `provider_refusal`, `invalid_judgment_json`, `schema_validation`, `decision_outside_metric_rubric`, or `score_decision_mismatch`. Such results have no score. These errors do not by themselves mean the model is unsupported: Groq currently lists `openai/gpt-oss-120b` as supporting strict JSON Schema outputs ([Groq Structured Outputs](https://console.groq.com/docs/structured-outputs)). A malformed result can still indicate a response or schema compatibility problem and should be inspected by its diagnostic code.

### Environment variables

`.env.example` contains placeholders only:

```env
LIQUID_API_KEY=
OPENROUTER_API_KEY=
GROQ_API_KEY=
```

The CLI and live integration test load `.env` via `python-dotenv`. Only the selected decision provider's key is needed to create that provider. `GROQ_API_KEY` is needed when an evaluation requires escalation. Do not commit `.env` or place keys in YAML. Reports and error messages do not include authorization headers or raw provider error bodies. For request validation, the CLI prints the provider-returned decision payload and usage to stdout before normalization; treat that output as evaluation data.

## Installation

Python 3.10 or newer is required. From PowerShell at the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`pyproject.toml` defines package metadata, runtime dependencies, the console command, and the `dev` extra. `requirements.txt` lists runtime dependencies for simple pip workflows:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Dataset Format

A JSONL dataset contains one object per line. Required fields:

| Field | Type | Meaning |
|---|---|---|
| `id` | string | Unique sample identifier. |
| `question` | string | Original query sent to the RAG system. |
| `answer` | string | Final answer produced by the RAG system. |
| `contexts` | array of strings | Retrieved chunks, in original rank order. |

Optional fields:

| Field | Type | Meaning |
|---|---|---|
| `reference_answer` | string | Trusted answer for answer correctness. |
| `reference_contexts` | array of strings | Trusted relevant evidence for context recall and contextual precision. |
| `metadata` | object | User metadata; retained locally and not sent to models. |

```json
{"id":"refund-001","question":"What is the refund period?","answer":"Eligible customers can request refunds within 30 days.","contexts":["Refunds are available within 30 days for eligible purchases.","A proof of purchase is required."],"reference_answer":"Eligible customers can request refunds within 30 days and must provide proof of purchase.","reference_contexts":["Refunds are available within 30 days for eligible purchases.","A proof of purchase is required."],"metadata":{"category":"policy"}}
```

The ordered `contexts` array is preserved by JSONL/CSV loading, request construction, and JSON serialization. For CSV, `contexts`, `reference_contexts`, and `metadata` cells must contain JSON values, for example `"[\"first ranked chunk\", \"second ranked chunk\"]"`. Unknown fields, malformed records, blank context chunks, and duplicate IDs are rejected. Empty `contexts` is valid input; empty reference contexts make reference-based metrics unavailable.

## Configuration

Complete example (`examples/rageval.yaml`):

```yaml
dataset:
  path: ./evaluation.jsonl

metrics:
  - context_relevance
  - context_recall
  - contextual_precision
  - faithfulness
  - answer_relevance
  - answer_correctness

models:
  decision:
    provider: liquid
    model: d1.2
  judge:
    provider: groq
    model: openai/gpt-oss-120b

evaluation:
  strategy: adaptive
  escalation:
    confidence_threshold: 0.85

execution:
  concurrency: 8
  max_retries: 2

output:
  directory: ./reports
  formats:
    - csv
    - json
    - markdown
```

Dataset and output paths are resolved relative to the YAML file. Supported decision provider values are `liquid` and `openrouter`; the judge provider is `groq`. Configuration rejects unknown fields, unsupported providers/metrics, duplicate metrics, invalid thresholds, and invalid concurrency/retry values.

Reports preserve provider-returned token usage. They do not calculate or display USD estimates from static price tables; consult the provider dashboard for current billing.

## CLI

The implemented commands are:

```powershell
rageval init
rageval validate examples/evaluation.jsonl
rageval run examples/rageval.yaml
rageval metrics
rageval --version
```

`validate` performs no model calls. `run` loads config and dataset, validates metric requirements, selects the configured provider, evaluates, and writes reports. If every requested metric is skipped, it writes skip-only reports without requiring model keys. A run that has metric errors exits nonzero after writing the reports.

## Python SDK

The supported public SDK entry point is asynchronous `rageval.evaluate(config=...)`:

```python
import asyncio
from rageval import evaluate

async def main():
    run = await evaluate(config="examples/rageval.yaml")
    print(run.summary)
    print(run.report_directory)

asyncio.run(main())
```

Inside an existing event loop, use `await evaluate(...)` directly. This entry point uses the same config-driven dataset/provider/evaluation/report flow as the CLI. Lower-level internal functions and provider classes are not the primary stable SDK contract.

## Reports and Result Semantics

Each run writes a unique directory under `output.directory`:

- `results.csv`: one row per sample and requested/evaluable metric, including errors and a safe `error` diagnostic; stores the accepted result and prior decision-model fields when escalated.
- `failures.csv`: successful metrics whose decision is the rubric's explicitly worst category (for example, `unsupported`, `incorrect`, or `poorly_ranked`). Partial and near-perfect results remain in `results.csv` and Markdown but are not labeled failures.
- `summary.json`: averages, evaluated/skipped/error counts, evaluator/provider/model counts, escalation attempts, and usage.
- `report.md`: readable metric table, evaluation path, non-perfect quality outcomes, errors, skips, and config summary.

A successful score below 1.0 is a valid evaluated outcome, not an execution error. Provider/evaluation errors have `status=error` and no score. Skips have a reason and no metric result row. Metric averages include only successful numeric scores. Cost and token totals remain unavailable if provider usage is missing or incomplete; no prices are invented. Summary count fields expose requested, evaluated, skipped, error, and accounted counts so inconsistencies can be noticed.

## Testing

Ordinary tests use mocked HTTP or stub providers and require no live provider calls:

```powershell
pytest -q
```

The real Liquid-to-Groq smoke test is opt-in and may incur provider charges. It loads `.env` and requires `RAGVAL_LIVE_TEST=1` plus `LIQUID_API_KEY` and `GROQ_API_KEY`:

```powershell
$env:RAGVAL_LIVE_TEST = "1"
pytest tests/test_live_workflow.py -m live_provider -s
```

It uses synthetic data and writes under `reports/live-smoke/` unless `RAGVAL_LIVE_OUTPUT` is set. Normal pytest skips this test. OpenRouter Jev's request/response contract is tested with mocked HTTP; no live provider test is needed for routine CI.

## Project Structure

```text
rageval/
  cli.py                 CLI and shared run orchestration
  config.py              YAML/Pydantic configuration loading
  dataset.py             Strict JSONL/CSV loading and validation
  engine.py              Per-sample routing and bounded dataset execution
  metrics.py             Metric requirements, prompts/rubrics, normalization
  models.py              Dataset, provider, and result schemas
  reports.py             Aggregation and CSV/JSON/Markdown reports
  router.py              Confidence-based escalation decision
  providers/
    base.py              Shared provider protocols/response normalization
    liquid.py            Liquid decision adapter
    openrouter_jev.py    OpenRouter Jev decision adapter
    groq_judge.py        Groq structured-output judge
examples/                 Example dataset/config
 tests/                   Offline unit/provider/CLI tests
```

## Privacy, Cost, and Limitations

Evaluation orchestration and report writing run locally. The sample fields required by a metric are sent to its selected external model provider, and are handled according to that provider's API terms and data policies. The tool is not fully offline and does not run model inference locally. Metadata is not sent as part of the sample state. API keys, authorization headers, and raw response bodies are not written to reports.

Provider calls can incur costs and depend on provider account access/model availability. Review current billing in each provider dashboard; the framework does not estimate USD from stale local prices. Token counts omitted by a provider remain unavailable, while an explicit zero remains zero. Contextual precision is a reference-guided model judgment over ordered contexts, not exact deterministic average precision because the dataset has no per-context relevance labels. No retrieval implementation, training, cache, provider batch jobs, database, dashboard, server, or telemetry is included.

## Development and Contributions

Install with the `dev` extra, add or update mocked tests for behavior changes, and run `pytest -q`. Keep metric criteria aligned between decision provider and Groq; retain raw provider data; never convert provider failures into scores. Do not include API credentials or generated report outputs in commits. Contributions should stay focused on evaluation correctness, efficiency, usability, or report quality.

## License

MIT. See [LICENSE](LICENSE).
