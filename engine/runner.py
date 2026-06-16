import asyncio
import json
import os
import statistics
import time
from typing import List, Dict, Any, Tuple

from tqdm import tqdm
from openai import RateLimitError

from agent.main_agent import SupportAgent
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge
from agent.chromdb_store import ChromaDBStore


# Reference rates (USD per token). Update when the deployment model changes.
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini":  {"prompt": 0.15 / 1_000_000, "completion": 0.60 / 1_000_000},
    "gpt-4o":       {"prompt": 2.50 / 1_000_000, "completion": 10.00 / 1_000_000},
    "default":      {"prompt": 0.15 / 1_000_000, "completion": 0.60 / 1_000_000},
}


def _price_for(model: str) -> Dict[str, float]:
    return MODEL_PRICING.get(model or "", MODEL_PRICING["default"])


class BenchmarkRunner:
    """
    Async benchmark runner that:
    1. Calls the agent for each test case
    2. Runs retrieval evaluation (Hit Rate, MRR)
    3. Runs multi-judge evaluation (accuracy, tone, completeness)
    4. Collects cost / latency metrics
    5. Persists a per-run cost report to reports/cost_report.json
    """

    def __init__(self, agent, evaluator, judge, version: str = "unknown"):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge
        self.version = version

    async def run_single_test(self, test_case: Dict) -> Dict:
        """Run a single test case through the full pipeline with latency checkpoints."""
        t0 = time.perf_counter()

        # 1. Agent call (includes retrieval + 1-2 LLM calls)
        response = await self.agent.query(test_case["question"])
        t_after_agent = time.perf_counter()

        # 2. Retrieval eval (sync, in-process)
        expected_ids = test_case.get("expected_retrieval_ids", [])
        retrieved_ids = response.get("retrieved_ids", [])
        hit_rate = self.evaluator.calculate_hit_rate(expected_ids, retrieved_ids)
        mrr = self.evaluator.calculate_mrr(expected_ids, retrieved_ids)
        t_after_retrieval = time.perf_counter()

        # 3. Multi-judge eval (2 LLM calls)
        judge_result = await self.judge.evaluate_multi_judge(
            test_case["question"],
            response["answer"],
            test_case.get("expected_answer", ""),
        )
        t_after_judge = time.perf_counter()

        total_latency = t_after_judge - t0
        status = "pass" if judge_result["final_score"] >= 3.5 else "fail"

        return {
            "test_case": test_case["question"],
            "expected_answer": test_case.get("expected_answer", ""),
            "agent_response": response["answer"],
            "contexts_used": response.get("contexts", []),
            "latency": round(total_latency, 3),
            "latency_breakdown": {
                "retrieval_plus_agent_ms": round((t_after_agent - t0) * 1000, 1),
                "retrieval_eval_ms": round((t_after_retrieval - t_after_agent) * 1000, 1),
                "judge_ms": round((t_after_judge - t_after_retrieval) * 1000, 1),
            },
            "retrieval": {
                "hit_rate": hit_rate,
                "mrr": mrr,
                "expected_ids": expected_ids,
                "retrieved_ids": retrieved_ids,
            },
            "judge": judge_result,
            "metadata": response.get("metadata", {}),
            "status": status,
        }

    async def _run_batch_with_retry(
        self, batch: List[Dict], batch_size: int, max_retries: int = 3
    ) -> List[Dict]:
        """
        Run a batch with exponential backoff on RateLimitError.
        Returns one result dict per input case (status='error' on permanent failure).
        """
        for attempt in range(max_retries + 1):
            try:
                tasks = [self.run_single_test(case) for case in batch]
                return await asyncio.gather(*tasks)
            except RateLimitError as e:
                if attempt == max_retries:
                    return [
                        {
                            "test_case": c.get("question", ""),
                            "status": "error",
                            "error": f"RateLimitError after {max_retries} retries: {e}",
                            "latency": 0.0,
                            "latency_breakdown": {},
                            "retrieval": {"hit_rate": 0.0, "mrr": 0.0, "expected_ids": [], "retrieved_ids": []},
                            "judge": {"final_score": 0.0, "agreement_rate": 0.0, "sub_scores": {"accuracy": 0.0, "tone": 0.0, "completeness": 0.0}, "score_diff": 0, "reasoning": "", "same_model": True, "models": {}},
                            "metadata": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_estimated": True},
                        }
                        for c in batch
                    ]
                backoff = 2 ** attempt  # 1s, 2s, 4s
                print(f"⚠️ RateLimitError on batch (attempt {attempt+1}/{max_retries}). Sleeping {backoff}s.")
                await asyncio.sleep(backoff)
        return []  # unreachable

    async def run_all(
        self,
        dataset: List[Dict],
        batch_size: int | None = None,
        batch_delay_s: float | None = None,
    ) -> Tuple[List[Dict], Dict, List[Dict]]:
        """
        Run all test cases in parallel batches with asyncio.gather.
        batch_size / batch_delay_s can be overridden; otherwise read from env.
        """
        env_batch = int(os.getenv("BATCH_SIZE", "5"))
        env_delay = float(os.getenv("BATCH_DELAY_S", "0.0"))
        batch_size = batch_size if batch_size is not None else env_batch
        batch_delay_s = batch_delay_s if batch_delay_s is not None else env_delay

        results: List[Dict] = []
        position_bias_checks: List[Dict] = []

        pbar = tqdm(total=len(dataset), desc=f"🏃 {self.version}", unit="case")
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]
            batch_results = await self._run_batch_with_retry(batch, batch_size)
            results.extend(batch_results)
            pbar.update(len(batch))
            if batch_delay_s > 0 and (i + batch_size) < len(dataset):
                await asyncio.sleep(batch_delay_s)
        pbar.close()

        # Position bias probe on first 2 results
        if len(results) >= 2:
            pos_bias = await self.judge.check_position_bias(
                results[0].get("agent_response", ""),
                results[1].get("agent_response", ""),
            )
            position_bias_checks.append(pos_bias)

        overall = self._aggregate(results, dataset)
        self._write_cost_report(results, overall)
        return results, overall, position_bias_checks

    # ---------- aggregation ----------

    def _aggregate(self, results: List[Dict], dataset: List[Dict]) -> Dict:
        total = len(results)
        if total == 0:
            return self._empty_overall()

        pass_count = sum(1 for r in results if r.get("status") == "pass")
        error_count = sum(1 for r in results if r.get("status") == "error")

        valid_results = [r for r in results if r.get("status") != "error"]
        valid_n = len(valid_results) or 1

        def avg(field_path: str) -> float:
            vals: List[float] = []
            for r in valid_results:
                cur: Any = r
                for p in field_path.split("."):
                    if not isinstance(cur, dict):
                        cur = 0
                        break
                    cur = cur.get(p)
                if isinstance(cur, (int, float)):
                    vals.append(float(cur))
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        latencies = [r.get("latency", 0.0) for r in valid_results if r.get("latency") is not None]
        # Latency percentiles (p50/p95/p99)
        p50, p95, p99 = 0.0, 0.0, 0.0
        if latencies:
            sorted_lat = sorted(latencies)
            def pct(p: float) -> float:
                if not sorted_lat:
                    return 0.0
                k = max(0, min(len(sorted_lat) - 1, int(round(p * (len(sorted_lat) - 1)))))
                return round(sorted_lat[k], 3)
            p50, p95, p99 = pct(0.50), pct(0.95), pct(0.99)

        # Token + cost aggregation
        total_prompt = sum(r.get("metadata", {}).get("prompt_tokens", 0) for r in results)
        total_completion = sum(r.get("metadata", {}).get("completion_tokens", 0) for r in results)
        total_tokens = sum(r.get("metadata", {}).get("total_tokens", 0) for r in results)
        usage_estimated = any(r.get("metadata", {}).get("usage_estimated", False) for r in results)

        # Use the agent's model name for pricing
        model_name = ""
        for r in results:
            model_name = r.get("metadata", {}).get("model", "") or model_name
            if model_name:
                break
        price = _price_for(model_name)
        total_cost = round(total_prompt * price["prompt"] + total_completion * price["completion"], 6)

        overall = {
            "total": total,
            "passed": pass_count,
            "failed": total - pass_count - error_count,
            "errors": error_count,
            "pass_rate": round(pass_count / total, 4) if total else 0.0,
            "avg_latency": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "p50_latency": p50,
            "p95_latency": p95,
            "p99_latency": p99,
            "avg_judge_score": avg("judge.final_score"),
            "avg_hit_rate": avg("retrieval.hit_rate"),
            "avg_mrr": avg("retrieval.mrr"),
            "avg_agreement": avg("judge.agreement_rate"),
            "avg_accuracy": avg("judge.sub_scores.accuracy"),
            "avg_tone": avg("judge.sub_scores.tone"),
            "avg_completeness": avg("judge.sub_scores.completeness"),
            "tokens": {
                "prompt": total_prompt,
                "completion": total_completion,
                "total": total_tokens,
                "estimated": usage_estimated,
            },
            "cost_usd": total_cost,
            "model": model_name,
            "pricing_per_1m": {
                "prompt": round(price["prompt"] * 1_000_000, 4),
                "completion": round(price["completion"] * 1_000_000, 4),
            },
            "version": self.version,
        }
        return overall

    def _empty_overall(self) -> Dict:
        return {
            "total": 0, "passed": 0, "failed": 0, "errors": 0, "pass_rate": 0.0,
            "avg_latency": 0.0, "p50_latency": 0.0, "p95_latency": 0.0, "p99_latency": 0.0,
            "avg_judge_score": 0.0, "avg_hit_rate": 0.0, "avg_mrr": 0.0, "avg_agreement": 0.0,
            "avg_accuracy": 0.0, "avg_tone": 0.0, "avg_completeness": 0.0,
            "tokens": {"prompt": 0, "completion": 0, "total": 0, "estimated": False},
            "cost_usd": 0.0, "model": "", "pricing_per_1m": {"prompt": 0.0, "completion": 0.0},
            "version": self.version,
        }

    def _write_cost_report(self, results: List[Dict], overall: Dict) -> None:
        """Persist a per-run cost / latency summary to reports/cost_report.json."""
        try:
            os.makedirs("reports", exist_ok=True)
            report_path = "reports/cost_report.json"
            payload = {
                "version": self.version,
                "agent": getattr(self.agent, "name", "unknown"),
                "model": overall.get("model", ""),
                "totals": {
                    "cases": overall["total"],
                    "passed": overall["passed"],
                    "failed": overall["failed"],
                    "errors": overall["errors"],
                    "pass_rate": overall["pass_rate"],
                },
                "latency": {
                    "avg": overall["avg_latency"],
                    "p50": overall["p50_latency"],
                    "p95": overall["p95_latency"],
                    "p99": overall["p99_latency"],
                },
                "judge": {
                    "avg_score": overall["avg_judge_score"],
                    "avg_agreement": overall["avg_agreement"],
                    "avg_accuracy": overall["avg_accuracy"],
                    "avg_tone": overall["avg_tone"],
                    "avg_completeness": overall["avg_completeness"],
                },
                "retrieval": {
                    "avg_hit_rate": overall["avg_hit_rate"],
                    "avg_mrr": overall["avg_mrr"],
                },
                "tokens": overall["tokens"],
                "cost_usd": overall["cost_usd"],
                "pricing_per_1m_tokens": overall["pricing_per_1m"],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            # Cost report is observability, not blocking
            print(f"⚠️ Failed to write cost_report.json: {e}")
