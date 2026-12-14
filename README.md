# evalprobe

Statistical LLM evaluation and regression gating engine with content-addressed caching and CI reporting.

## Problem Statement

Ad-hoc LLM evaluation scripts compare raw average accuracy across runs, leading to noisy CI failures on small datasets and redundant model API calls for unchanged prompts.

## Why This Project Exists

`evalprobe` brings statistical rigor and deterministic caching to prompt/model evaluation: paired bootstrap confidence intervals, McNemar's test, multi-objective Pareto frontier analysis, and a SQLite SHA-256 cache.

## Key Features

- **Pluggable Evaluators**: `ExactMatchEvaluator`, `TokenF1Evaluator`, `JSONKeysEvaluator`, `PythonASTEvaluator`, plus custom `Evaluator` protocol.
- **Statistical Significance**: `paired_bootstrap_ci()` and `mcnemar_test()` distinguish real regressions from sampling noise.
- **Pareto Frontier**: `pareto_frontier()` identifies non-dominated models across quality, cost, and latency.
- **Content-Addressed Cache**: SQLite cache keyed by `SHA256(model_id, case_id, prompt)`.

## Architecture Diagram

```mermaid
flowchart LR
    Cases[EvalCase Suite] --> Runner[Async EvalRunner]
    Runner --> Cache[(SQLite Content-Addressed Cache)]
    Runner --> Provider[Model Provider]
    Runner --> Metrics[Evaluator Plugins]
    Metrics --> Stats[Paired Bootstrap + McNemar]
    Stats --> Gate[CI Regression Gate]
```

## How It Works Internally

`EvalRunner.evaluate()` hashes `(model_id, case_id, prompt)` against `EvalCache` before invoking the bounded-concurrency async provider. Results are scored by the configured `Evaluator` and compared via `check_regression_gate()`.

## Technology Stack

- Python 3.12+ (zero external runtime dependencies)

## Quick Start

```bash
PYTHONPATH=src python -m evalprobe.cli demo
```

## Installation

```bash
pip install -e .
```

## Configuration

See [`.env.example`](.env.example).

## Usage Examples

```python
import asyncio
from evalprobe import EvalCase, EvalRunner, TokenF1Evaluator, check_regression_gate

async def main():
    cases = [EvalCase("c1", "explain raft", "raft consensus leader election")]
    runner = EvalRunner()
    base = await runner.evaluate("v1", cases, lambda p: ("raft", 0.001), TokenF1Evaluator())
    cand = await runner.evaluate("v2", cases, lambda p: ("raft consensus leader", 0.001), TokenF1Evaluator())
    verdict = check_regression_gate(base, cand, min_pass_rate=0.8)
    print(verdict.passed, verdict.reason)

asyncio.run(main())
```

## API Reference

- `EvalRunner(cache=None, max_concurrency=8).evaluate(model_id, cases, provider_fn, evaluator)`
- `check_regression_gate(baseline, candidate, min_pass_rate=0.8, max_cost_usd=None)`
- `paired_bootstrap_ci(baseline_scores, candidate_scores, n_resamples=1000, alpha=0.05)`
- `mcnemar_test(baseline_pass, candidate_pass)`
- `pareto_frontier(points)`

## Testing Instructions

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Performance Benchmarks

Measured locally on Python 3.12 (`benchmarks/bench_evalprobe.py`, 500 cases, `max_concurrency=16`, in-memory SQLite cache):

- **Cold evaluation**: `18.67 ms` (`26,786 cases/s`)
- **Cached evaluation**: `9.82 ms` (`50,938 cases/s`)

## Design Decisions & Engineering Trade-offs

- **Paired statistical tests** ([ADR 0001](docs/adr/0001-paired-statistics.md)): Prevents flaky CI failures while catching genuine regressions.

## Known Limitations

- Built-in evaluators are deterministic/lexical; semantic embedding or LLM-as-judge evaluators require plugging in an external provider.

## Roadmap

- Markdown/HTML PR diff report formatter
- Built-in OpenAI/Anthropic/Ollama HTTP adapters

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
