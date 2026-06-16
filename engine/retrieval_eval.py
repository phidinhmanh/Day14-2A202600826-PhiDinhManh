from typing import List, Dict
import statistics


class RetrievalEvaluator:
    """
    Evaluates retrieval quality using Hit Rate and MRR.
    Compares expected document IDs against retrieved IDs.
    """
    def __init__(self):
        self.hit_rates = []
        self.mrrs = []

    def calculate_hit_rate(self, expected_ids: List[str], retrieved_ids: List[str], top_k: int = 5) -> float:
        """
        Calculate Hit Rate: whether at least 1 expected ID is in top_k retrieved IDs.
        Default top_k=5 to match typical RAG retrieval depth.
        """
        top_retrieved = retrieved_ids[:top_k]
        hit = any(doc_id in top_retrieved for doc_id in expected_ids)
        return 1.0 if hit else 0.0

    def calculate_mrr(self, expected_ids: List[str], retrieved_ids: List[str]) -> float:
        """
        Calculate Mean Reciprocal Rank.
        MRR = 1 / position of first matching expected_id in retrieved_ids (1-indexed).
        Returns 0 if no match found.
        """
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in expected_ids:
                return 1.0 / (i + 1)
        return 0.0

    async def evaluate_batch(self, dataset: List[Dict]) -> Dict:
        """
        Evaluate retrieval for the entire batch of test cases.
        Each test case must have 'expected_retrieval_ids' and agent result must have 'retrieved_ids'.
        
        Returns aggregated metrics: avg_hit_rate, avg_mrr, per-case breakdown.
        """
        if not dataset:
            return {"avg_hit_rate": 0.0, "avg_mrr": 0.0, "per_case": []}
        
        per_case = []
        for case in dataset:
            expected_ids = case.get("expected_retrieval_ids", [])
            retrieved_ids = case.get("retrieved_ids", [])
            
            hit_rate = self.calculate_hit_rate(expected_ids, retrieved_ids)
            mrr = self.calculate_mrr(expected_ids, retrieved_ids)
            
            self.hit_rates.append(hit_rate)
            self.mrrs.append(mrr)
            
            per_case.append({
                "question": case.get("question", ""),
                "hit_rate": hit_rate,
                "mrr": mrr,
                "expected_ids": expected_ids,
                "retrieved_ids": retrieved_ids,
            })
        
        avg_hit_rate = statistics.mean(self.hit_rates) if self.hit_rates else 0.0
        avg_mrr = statistics.mean(self.mrrs) if self.mrrs else 0.0
        
        return {
            "avg_hit_rate": round(avg_hit_rate, 4),
            "avg_mrr": round(avg_mrr, 4),
            "per_case": per_case,
        }
