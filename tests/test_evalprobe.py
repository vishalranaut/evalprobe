"""Tests for EvalProbe statistical gates, caching, evaluators, and Pareto frontier."""
import unittest

from evalprobe import (
    EvalCache,
    EvalCase,
    EvalRunner,
    ExactMatchEvaluator,
    JSONKeysEvaluator,
    ModelPoint,
    PythonASTEvaluator,
    TokenF1Evaluator,
    check_regression_gate,
    mcnemar_test,
    paired_bootstrap_ci,
    pareto_frontier,
)


class TestEvalProbeStats(unittest.TestCase):
    def test_evaluators(self) -> None:
        self.assertEqual(ExactMatchEvaluator().score(" ok ", "ok"), (1.0, True))
        self.assertTrue(JSONKeysEvaluator().score('{"a": 1, "b": 2}', ["a", "b"])[1])
        self.assertFalse(PythonASTEvaluator().score("def bad(:", None)[1])
        self.assertGreater(TokenF1Evaluator().score("raft consensus", "raft protocol")[0], 0.4)

    def test_bootstrap_and_mcnemar_detect_regression(self) -> None:
        base = [1.0] * 20
        cand = [0.2] * 20
        boot = paired_bootstrap_ci(base, cand)
        self.assertTrue(boot.significant_regression)
        mcn = mcnemar_test([True] * 20, [False] * 20)
        self.assertLess(mcn.p_value, 0.001)

    def test_pareto_frontier(self) -> None:
        pts = [
            ModelPoint("fast-cheap", 0.75, 0.01, 50),
            ModelPoint("dominated", 0.70, 0.05, 100),
            ModelPoint("accurate-expensive", 0.95, 0.10, 200),
        ]
        front = pareto_frontier(pts)
        names = {p.name for p in front}
        self.assertEqual(names, {"fast-cheap", "accurate-expensive"})


class TestEvalRunner(unittest.IsolatedAsyncioTestCase):
    async def test_caching_and_regression_gate(self) -> None:
        calls = {"n": 0}
        def provider(prompt: str):
            calls["n"] += 1
            return "42", 0.001

        cases = [EvalCase(f"c{i}", f"q{i}", "42") for i in range(15)]
        cache = EvalCache()
        runner = EvalRunner(cache=cache, max_concurrency=4)
        rep1 = await runner.evaluate("m1", cases, provider, ExactMatchEvaluator())
        self.assertEqual(calls["n"], 15)
        self.assertEqual(rep1.cache_hits, 0)

        rep2 = await runner.evaluate("m1", cases, provider, ExactMatchEvaluator())
        self.assertEqual(calls["n"], 15)  # 100% cache hit
        self.assertEqual(rep2.cache_hits, 15)

        bad_rep = await runner.evaluate("m2", cases, lambda p: ("wrong", 0.001), ExactMatchEvaluator())
        verdict = check_regression_gate(rep1, bad_rep, min_pass_rate=0.8)
        self.assertFalse(verdict.passed)


if __name__ == "__main__":
    unittest.main()
