"""Content-addressed SQLite cache for LLM evaluation results."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class EvalCache:
    """Caches model outputs and scores by SHA-256 content key."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eval_cache (
                cache_key TEXT PRIMARY KEY,
                output TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                cost_usd REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def make_key(model_id: str, case_id: str, prompt: str) -> str:
        raw = json.dumps({"model": model_id, "case": case_id, "prompt": prompt}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> tuple[str, float, float] | None:
        row = self._conn.execute(
            "SELECT output, latency_ms, cost_usd FROM eval_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        return (row[0], row[1], row[2]) if row else None

    def put(self, key: str, output: str, latency_ms: float, cost_usd: float) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO eval_cache (cache_key, output, latency_ms, cost_usd) VALUES (?, ?, ?, ?)",
            (key, output, latency_ms, cost_usd),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
