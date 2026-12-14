"""Benchmark EvalProbe runner throughput and cache speedup."""
import asyncio
import time

from evalprobe import EvalCache, EvalCase, EvalRunner, TokenF1Evaluator


async def main() -> None:
    n = 500
    cases = [EvalCase(f"c{i}", f"prompt {i}", f"expected answer {i}") for i in range(n)]
    runner = EvalRunner(cache=EvalCache(), max_concurrency=16)

    t0 = time.perf_counter()
    await runner.evaluate("m", cases, lambda p: (f"expected answer {p.split()[-1]}", 0.001), TokenF1Evaluator())
    t1 = time.perf_counter()
    await runner.evaluate("m", cases, lambda p: ("unused", 0.001), TokenF1Evaluator())
    t2 = time.perf_counter()

    print(f"500 cases cold: {(t1-t0)*1000:.2f} ms ({n/(t1-t0):.0f} cases/s) | cached: {(t2-t1)*1000:.2f} ms ({n/(t2-t1):.0f} cases/s)")


if __name__ == "__main__":
    asyncio.run(main())
