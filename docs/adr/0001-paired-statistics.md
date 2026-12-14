# ADR 0001: Paired Statistical Tests Over Mean-Score Thresholds

## Status
Accepted

## Context
Comparing mean accuracy across two model runs without variance accounting causes flaky CI gates on small evaluation suites.

## Decision
Gate releases using paired bootstrap confidence intervals on continuous scores and continuity-corrected McNemar tests on binary pass/fail outcomes.

## Consequences
CI fails only when regressions are statistically significant or violate hard pass-rate/cost floors.
