"""CLI for EvalProbe."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .metrics import TokenF1Evaluator
from .runner import EvalCase, EvalRunner, check_regression_gate


async def _demo() -> dict:
    cases = [
        EvalCase(f"c{i}", f"explain raft term {i}", "raft consensus term leader election")
        for i in range(10)
    ]
    runner = EvalRunner()
    base = await runner.evaluate("model-v1", cases, lambda p: ("raft leader", 0.001), TokenF1Evaluator())
    cand = await runner.evaluate("model-v2", cases, lambda p: ("raft consensus leader election", 0.0015), TokenF1Evaluator())
    verdict = check_regression_gate(base, cand, min_pass_rate=0.8)
    return {
        "baseline_score": round(base.mean_score, 3),
        "candidate_score": round(cand.mean_score, 3),
        "gate_passed": verdict.passed,
        "reason": verdict.reason,
        "ci": [round(verdict.bootstrap.ci_low, 3), round(verdict.bootstrap.ci_high, 3)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalprobe")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    sub.add_parser("demo")
    args = parser.parse_args(argv)
    if args.cmd == "health":
        print(json.dumps({"status": "ok", "service": "evalprobe"}))
        return 0
    if args.cmd == "demo":
        print(json.dumps(asyncio.run(_demo()), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
