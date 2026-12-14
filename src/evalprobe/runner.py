"""Async bounded-concurrency evaluation runner and CI regression gate."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .cache import EvalCache
from .metrics import Evaluator
from .stats import BootstrapResult, McNemarResult, mcnemar_test, paired_bootstrap_ci


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    prompt: str
    expected: Any


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    output: str
    score: float
    passed: bool
    latency_ms: float
    cost_usd: float
    cache_hit: bool


@dataclass(frozen=True)
class EvalReport:
    model_id: str
    results: list[CaseResult]
    mean_score: float
    pass_rate: float
    total_cost_usd: float
    mean_latency_ms: float
    cache_hits: int


@dataclass(frozen=True)
class GateVerdict:
    passed: bool
    reason: str
    bootstrap: BootstrapResult
    mcnemar: McNemarResult


class EvalRunner:
    """Executes EvalCase suites with bounded concurrency and content-addressed caching."""

    def __init__(self, cache: EvalCache | None = None, *, max_concurrency: int = 8) -> None:
        self.cache = cache or EvalCache(":memory:")
        self.max_concurrency = max(1, max_concurrency)

    async def evaluate(
        self,
        model_id: str,
        cases: list[EvalCase],
        provider_fn: Callable[[str], Awaitable[tuple[str, float]] | tuple[str, float]],
        evaluator: Evaluator,
    ) -> EvalReport:
        sem = asyncio.Semaphore(self.max_concurrency)

        async def run_case(case: EvalCase) -> CaseResult:
            key = EvalCache.make_key(model_id, case.case_id, case.prompt)
            cached = self.cache.get(key)
            if cached is not None:
                output, latency_ms, cost_usd = cached
                sc, ok = evaluator.score(output, case.expected)
                return CaseResult(case.case_id, output, sc, ok, latency_ms, cost_usd, True)

            async with sem:
                t0 = time.perf_counter()
                res = provider_fn(case.prompt)
                if asyncio.iscoroutine(res):
                    output, cost_usd = await res
                else:
                    output, cost_usd = res
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self.cache.put(key, output, latency_ms, cost_usd)
                sc, ok = evaluator.score(output, case.expected)
                return CaseResult(case.case_id, output, sc, ok, latency_ms, cost_usd, False)

        results = await asyncio.gather(*(run_case(c) for c in cases))
        n = max(1, len(results))
        return EvalReport(
            model_id=model_id,
            results=list(results),
            mean_score=sum(r.score for r in results) / n,
            pass_rate=sum(1 for r in results if r.passed) / n,
            total_cost_usd=sum(r.cost_usd for r in results),
            mean_latency_ms=sum(r.latency_ms for r in results) / n,
            cache_hits=sum(1 for r in results if r.cache_hit),
        )


def check_regression_gate(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    min_pass_rate: float = 0.8,
    max_cost_usd: float | None = None,
) -> GateVerdict:
    b_scores = [r.score for r in baseline.results]
    c_scores = [r.score for r in candidate.results]
    b_pass = [r.passed for r in baseline.results]
    c_pass = [r.passed for r in candidate.results]

    boot = paired_bootstrap_ci(b_scores, c_scores)
    mcn = mcnemar_test(b_pass, c_pass)

    if candidate.pass_rate < min_pass_rate:
        return GateVerdict(False, f"pass_rate {candidate.pass_rate:.2f} < {min_pass_rate:.2f}", boot, mcn)
    if max_cost_usd is not None and candidate.total_cost_usd > max_cost_usd:
        return GateVerdict(False, f"cost {candidate.total_cost_usd:.4f} > {max_cost_usd:.4f}", boot, mcn)
    if boot.significant_regression:
        return GateVerdict(False, f"statistically significant regression (CI={boot.ci_low:.3f}..{boot.ci_high:.3f})", boot, mcn)
    return GateVerdict(True, "gate passed", boot, mcn)
