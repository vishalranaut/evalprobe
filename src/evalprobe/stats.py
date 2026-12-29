"""Statistical significance testing and Pareto frontier analysis."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class BootstrapResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    significant_improvement: bool
    significant_regression: bool


@dataclass(frozen=True)
class McNemarResult:
    b_only_baseline_pass: int
    c_only_candidate_pass: int
    chi2: float
    p_value: float


def paired_bootstrap_ci(
    baseline_scores: list[float],
    candidate_scores: list[float],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    if len(baseline_scores) != len(candidate_scores) or not baseline_scores:
        raise ValueError("Score lists must be non-empty and equal length")
    if not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one, exclusive")
    n = len(baseline_scores)
    diffs = [c - b for b, c in zip(baseline_scores, candidate_scores)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot_means.append(sample_sum / n)
    boot_means.sort()
    lo_idx = max(0, int((alpha / 2.0) * n_resamples))
    hi_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]
    return BootstrapResult(
        mean_diff=mean_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        significant_improvement=ci_low > 0.0,
        significant_regression=ci_high < 0.0,
    )


def mcnemar_test(baseline_pass: list[bool], candidate_pass: list[bool]) -> McNemarResult:
    if len(baseline_pass) != len(candidate_pass):
        raise ValueError("Pass lists must have equal length")
    b_only = 0
    c_only = 0
    for b, c in zip(baseline_pass, candidate_pass):
        if b and not c:
            b_only += 1
        elif c and not b:
            c_only += 1
    total_discordant = b_only + c_only
    if total_discordant == 0:
        return McNemarResult(b_only, c_only, 0.0, 1.0)
    # Continuity-corrected chi-square (df=1), p = erfc(sqrt(chi2 / 2))
    chi2 = ((abs(b_only - c_only) - 1.0) ** 2) / total_discordant if abs(b_only - c_only) >= 1 else 0.0
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return McNemarResult(b_only, c_only, chi2, p_value)


@dataclass(frozen=True)
class ModelPoint:
    name: str
    quality: float
    cost_usd: float
    latency_ms: float


def pareto_frontier(points: list[ModelPoint]) -> list[ModelPoint]:
    """Return non-dominated points maximizing quality while minimizing cost and latency."""
    frontier: list[ModelPoint] = []
    for p in points:
        dominated = any(
            (q.quality >= p.quality and q.cost_usd <= p.cost_usd and q.latency_ms <= p.latency_ms)
            and (q.quality > p.quality or q.cost_usd < p.cost_usd or q.latency_ms < p.latency_ms)
            for q in points
            if q is not p
        )
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=lambda x: x.quality, reverse=True)
