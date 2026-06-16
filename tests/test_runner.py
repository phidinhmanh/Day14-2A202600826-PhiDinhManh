"""
Unit tests for engine/runner.py and engine/retrieval_eval.py.

These tests intentionally avoid hitting the real LLM. They cover:
  - RetrievalEvaluator edge cases (empty lists, no match, position math)
  - Cost aggregation math (gpt-4o-mini reference rates)
  - RateLimitError retry path on the runner
  - Batch size enforcement

pytest_asyncio is imported lazily so the file is a no-op when pytest
is not installed.
"""

import asyncio
import sys
import time

# Make the project root importable when running pytest from /tests
import os
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

pytest = __import__("pytest")


# ---------- RetrievalEvaluator ----------

def test_hit_rate_empty_lists_returns_zero():
    from engine.retrieval_eval import RetrievalEvaluator
    ev = RetrievalEvaluator()
    assert ev.calculate_hit_rate([], []) == 0.0
    assert ev.calculate_hit_rate(["a"], []) == 0.0
    assert ev.calculate_hit_rate([], ["a"]) == 0.0


def test_hit_rate_match_in_top_k():
    from engine.retrieval_eval import RetrievalEvaluator
    ev = RetrievalEvaluator()
    assert ev.calculate_hit_rate(["a", "b"], ["a", "x", "y", "z"], top_k=3) == 1.0
    assert ev.calculate_hit_rate(["z"], ["a", "x", "y", "z"], top_k=3) == 0.0
    assert ev.calculate_hit_rate(["z"], ["a", "x", "y", "z"], top_k=5) == 1.0


def test_mrr_first_position():
    from engine.retrieval_eval import RetrievalEvaluator
    assert RetrievalEvaluator().calculate_mrr(["a"], ["a", "b"]) == 1.0


def test_mrr_second_position():
    from engine.retrieval_eval import RetrievalEvaluator
    assert RetrievalEvaluator().calculate_mrr(["a"], ["x", "a"]) == 0.5


def test_mrr_no_match_returns_zero():
    from engine.retrieval_eval import RetrievalEvaluator
    assert RetrievalEvaluator().calculate_mrr(["a"], ["x", "y"]) == 0.0


def test_mrr_empty_lists():
    from engine.retrieval_eval import RetrievalEvaluator
    assert RetrievalEvaluator().calculate_mrr([], []) == 0.0
    assert RetrievalEvaluator().calculate_mrr(["a"], []) == 0.0


# ---------- Cost aggregation ----------

def test_cost_aggregation_known_input(monkeypatch):
    """50 prompt + 100 completion at gpt-4o-mini rates = 0.15e-6 * 50 + 0.60e-6 * 100 = 6.75e-5 USD."""
    from engine import runner
    # Build a runner with stub objects (we never call .agent/.evaluator/.judge)
    r = runner.BenchmarkRunner.__new__(runner.BenchmarkRunner)
    r.version = "test"
    r.agent = type("A", (), {"name": "stub"})
    r.evaluator = None
    r.judge = None
    results = [
        {"status": "pass", "latency": 1.0, "retrieval": {"hit_rate": 1.0, "mrr": 1.0},
         "judge": {"final_score": 4.0, "agreement_rate": 1.0, "sub_scores": {"accuracy": 4.0, "tone": 4.0, "completeness": 4.0}},
         "metadata": {"model": "gpt-4o-mini", "prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150, "usage_estimated": False}}
        for _ in range(10)
    ]
    overall = r._aggregate(results, dataset=results)
    assert overall["tokens"]["prompt"] == 500
    assert overall["tokens"]["completion"] == 1000
    assert overall["tokens"]["total"] == 1500
    # 500 * 0.15e-6 + 1000 * 0.60e-6 = 7.5e-5 + 6e-4 = 0.000675
    assert abs(overall["cost_usd"] - 0.000675) < 1e-9
    assert overall["model"] == "gpt-4o-mini"


def test_cost_unknown_model_uses_default_rates():
    from engine import runner
    r = runner.BenchmarkRunner.__new__(runner.BenchmarkRunner)
    r.version = "test"
    r.agent = type("A", (), {"name": "stub"})
    r.evaluator = None
    r.judge = None
    results = [
        {"status": "pass", "latency": 0.0, "retrieval": {"hit_rate": 0.0, "mrr": 0.0},
         "judge": {"final_score": 3.0, "agreement_rate": 0.0, "sub_scores": {"accuracy": 3.0, "tone": 3.0, "completeness": 3.0}},
         "metadata": {"model": "unknown-llm-9000", "prompt_tokens": 1_000_000, "completion_tokens": 1_000_000, "total_tokens": 2_000_000, "usage_estimated": False}}
    ]
    overall = r._aggregate(results, dataset=results)
    # Default rates = gpt-4o-mini = 0.15 + 0.60 = 0.75 USD
    assert abs(overall["cost_usd"] - 0.75) < 1e-9


# ---------- Async: RateLimitError retry + batch size enforcement ----------

def test_rate_limit_retry_then_success(monkeypatch):
    """First attempt raises RateLimitError, second succeeds. Runner should return the success results."""
    pytest_asyncio = pytest.importorskip("pytest_asyncio")
    from openai import RateLimitError
    from engine import runner
    from unittest.mock import MagicMock

    class StubJudge:
        async def evaluate_multi_judge(self, q, a, gt):
            return {"final_score": 4.0, "agreement_rate": 1.0,
                    "sub_scores": {"accuracy": 4.0, "tone": 4.0, "completeness": 4.0},
                    "score_diff": 0, "reasoning": "", "same_model": True, "models": {}}
        async def check_position_bias(self, a, b):
            return {"has_position_bias": False, "preference_order_1": "A", "preference_order_2": "A", "verdict": "no bias"}

    class StubAgent:
        name = "stub"
        def __init__(self):
            self.attempts = 0
        async def query(self, q):
            self.attempts += 1
            if self.attempts == 1:
                raise RateLimitError("rate limited (stub)", response=MagicMock(status_code=429, headers={}), body=None)
            return {"answer": "ok", "contexts": [], "retrieved_ids": [],
                    "metadata": {"model": "x", "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "usage_estimated": False}}

    r = runner.BenchmarkRunner(
        agent=StubAgent(),
        evaluator=type("E", (), {"calculate_hit_rate": lambda *a, **k: 0.0, "calculate_mrr": lambda *a, **k: 0.0})(),
        judge=StubJudge(),
        version="test",
    )

    async def go():
        return await r.run_all([{"question": "q1", "expected_retrieval_ids": [], "expected_answer": ""}], batch_size=1)

    loop = asyncio.new_event_loop()
    try:
        results, overall, _ = loop.run_until_complete(go())
    finally:
        loop.close()

    assert results[0]["status"] == "pass"
    assert overall["total"] == 1


def test_batch_size_enforced(monkeypatch):
    """At no point should more than `batch_size` tests be in-flight."""
    pytest_asyncio = pytest.importorskip("pytest_asyncio")
    from engine import runner

    in_flight = 0
    max_seen = 0

    class ProbeAgent:
        name = "probe"
        async def query(self, q):
            nonlocal in_flight, max_seen
            in_flight += 1
            max_seen = max(max_seen, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return {"answer": "x", "contexts": [], "retrieved_ids": [],
                    "metadata": {"model": "x", "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_estimated": True}}

    class StubJudge:
        async def evaluate_multi_judge(self, q, a, gt):
            return {"final_score": 4.0, "agreement_rate": 1.0,
                    "sub_scores": {"accuracy": 4.0, "tone": 4.0, "completeness": 4.0},
                    "score_diff": 0, "reasoning": "", "same_model": True, "models": {}}
        async def check_position_bias(self, a, b):
            return {"has_position_bias": False, "preference_order_1": "A", "preference_order_2": "A", "verdict": "no bias"}

    r = runner.BenchmarkRunner(
        agent=ProbeAgent(),
        evaluator=type("E", (), {"calculate_hit_rate": lambda *a, **k: 0.0, "calculate_mrr": lambda *a, **k: 0.0})(),
        judge=StubJudge(),
        version="test",
    )

    async def go():
        ds = [{"question": f"q{i}", "expected_retrieval_ids": [], "expected_answer": ""} for i in range(10)]
        return await r.run_all(ds, batch_size=3)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(go())
    finally:
        loop.close()
    assert max_seen <= 3, f"max in-flight was {max_seen}, expected <= 3"
