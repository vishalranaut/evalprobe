"""Pluggable evaluation metrics for LLM outputs."""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


class Evaluator(Protocol):
    name: str

    def score(self, output: str, expected: Any) -> tuple[float, bool]:
        """Return (numeric_score in [0, 1], passed_bool)."""


@dataclass
class ExactMatchEvaluator:
    name: str = "exact_match"
    strip: bool = True

    def score(self, output: str, expected: Any) -> tuple[float, bool]:
        a = output.strip() if self.strip else output
        b = str(expected).strip() if self.strip else str(expected)
        ok = a == b
        return (1.0 if ok else 0.0), ok


@dataclass
class TokenF1Evaluator:
    name: str = "token_f1"
    threshold: float = 0.5

    def score(self, output: str, expected: Any) -> tuple[float, bool]:
        a = re.findall(r"[a-z0-9]+", output.lower())
        b = re.findall(r"[a-z0-9]+", str(expected).lower())
        if not a and not b:
            return 1.0, True
        if not a or not b:
            return 0.0, False
        common = set(a) & set(b)
        if not common:
            return 0.0, False
        prec = sum(min(a.count(t), b.count(t)) for t in common) / len(a)
        rec = sum(min(a.count(t), b.count(t)) for t in common) / len(b)
        f1 = (2 * prec * rec) / (prec + rec)
        return f1, f1 >= self.threshold


@dataclass
class JSONKeysEvaluator:
    name: str = "json_keys"

    def score(self, output: str, expected: Any) -> tuple[float, bool]:
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            return 0.0, False
        if not isinstance(parsed, dict):
            return 0.0, False
        required = list(expected) if isinstance(expected, (list, tuple, set)) else []
        if not required:
            return 1.0, True
        present = sum(1 for k in required if k in parsed)
        ratio = present / len(required)
        return ratio, present == len(required)


@dataclass
class PythonASTEvaluator:
    name: str = "python_ast"

    def score(self, output: str, expected: Any) -> tuple[float, bool]:
        try:
            ast.parse(output)
            return 1.0, True
        except SyntaxError:
            return 0.0, False
