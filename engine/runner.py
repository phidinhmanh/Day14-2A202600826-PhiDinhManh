import asyncio
import time
from typing import List, Dict, Any
from agent.main_agent import SupportAgent
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge
from agent.chromdb_store import ChromaDBStore


class BenchmarkRunner:
    """
    Async benchmark runner that:
    1. Calls the agent for each test case
    2. Runs retrieval evaluation (Hit Rate, MRR)
    3. Runs multi-judge evaluation (accuracy, tone, completeness)
    4. Collects cost/latency metrics
    """
    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge

    async def run_single_test(self, test_case: Dict) -> Dict:
        """Run a single test case through the full pipeline."""
        start_time = time.perf_counter()
        
        # 1. Call Agent
        response = await self.agent.query(test_case["question"])
        latency = time.perf_counter() - start_time
        
        # 2. Run retrieval evaluation
        expected_ids = test_case.get("expected_retrieval_ids", [])
        retrieved_ids = response.get("retrieved_ids", [])
        hit_rate = self.evaluator.calculate_hit_rate(expected_ids, retrieved_ids)
        mrr = self.evaluator.calculate_mrr(expected_ids, retrieved_ids)
        
        # 3. Run Multi-Judge evaluation
        judge_result = await self.judge.evaluate_multi_judge(
            test_case["question"],
            response["answer"],
            test_case.get("expected_answer", "")
        )
        
        # Determine pass/fail based on judge score
        status = "pass" if judge_result["final_score"] >= 3.5 else "fail"
        
        return {
            "test_case": test_case["question"],
            "expected_answer": test_case.get("expected_answer", ""),
            "agent_response": response["answer"],
            "contexts_used": response.get("contexts", []),
            "latency": round(latency, 3),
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

    async def run_all(self, dataset: List[Dict], batch_size: int = 5) -> List[Dict]:
        """
        Run all test cases in parallel batches with asyncio.gather.
        Limited by batch_size to avoid rate limiting.
        
        Also runs position bias check on a sample of responses.
        """
        results = []
        position_bias_checks = []
        
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i + batch_size]
            tasks = [self.run_single_test(case) for case in batch]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)
        
        # Run position bias check on first 2 results (if available)
        if len(results) >= 2:
            pos_bias = await self.judge.check_position_bias(
                results[0]["agent_response"],
                results[1]["agent_response"]
            )
            position_bias_checks.append(pos_bias)
        
        # Compute overall metrics
        pass_count = sum(1 for r in results if r["status"] == "pass")
        total = len(results)
        
        overall = {
            "total": total,
            "passed": pass_count,
            "failed": total - pass_count,
            "pass_rate": round(pass_count / total, 4) if total > 0 else 0.0,
            "avg_latency": round(sum(r["latency"] for r in results) / total, 3) if total > 0 else 0.0,
            "avg_judge_score": round(sum(r["judge"]["final_score"] for r in results) / total, 4) if total > 0 else 0.0,
            "avg_hit_rate": round(sum(r["retrieval"]["hit_rate"] for r in results) / total, 4) if total > 0 else 0.0,
            "avg_mrr": round(sum(r["retrieval"]["mrr"] for r in results) / total, 4) if total > 0 else 0.0,
            "avg_agreement": round(sum(r["judge"]["agreement_rate"] for r in results) / total, 4) if total > 0 else 0.0,
            "avg_accuracy": round(sum(r["judge"]["sub_scores"]["accuracy"] for r in results) / total, 4) if total > 0 else 0.0,
            "avg_tone": round(sum(r["judge"]["sub_scores"]["tone"] for r in results) / total, 4) if total > 0 else 0.0,
            "avg_completeness": round(sum(r["judge"]["sub_scores"]["completeness"] for r in results) / total, 4) if total > 0 else 0.0,
        }
        
        return results, overall, position_bias_checks