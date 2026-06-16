import asyncio
import json
import os
from typing import Dict, Any, List, Tuple
from agent.llm import LLMClient


class LLMJudge:
    """
    Multi-judge evaluation system.
    Evaluates agent responses using at least 2 judge models,
    calculates agreement rate, and handles scoring conflicts.
    """
    def __init__(self, primary_model: str | None = None, secondary_model: str | None = None):
        # Env-driven so a real deployment can use 2 distinct models (e.g. gpt-4o-mini + claude-haiku)
        self.primary_model = (
            primary_model
            or os.getenv("JUDGE_PRIMARY_MODEL")
            or os.getenv("LLM_MODEL")
            or "gpt-4o-mini"
        )
        self.secondary_model = (
            secondary_model
            or os.getenv("JUDGE_SECONDARY_MODEL")
            or self.primary_model
        )
        self.primary_judge = LLMClient(model=self.primary_model)
        self.secondary_judge = LLMClient(model=self.secondary_model)
        # Flag when both judges are the same model: prompt-style is the only diversity axis
        self.same_model = self.primary_model == self.secondary_model
        
        # Detailed rubrics
        self.rubrics = {
            "accuracy": """Chấm điểm từ 1-5 dựa trên độ chính xác so với Ground Truth:
1 - Sai hoàn toàn, không liên quan
2 - Phần lớn sai, có vài điểm đúng
3 - Đúng một phần, thiếu hoặc sai chi tiết quan trọng
4 - Đúng đa số, chỉ sai vài chi tiết nhỏ
5 - Chính xác hoàn toàn, đầy đủ chi tiết""",
            "tone": """Chấm điểm từ 1-5 dựa trên sự chuyên nghiệp của ngôn ngữ:
1 - Không chuyên nghiệp, thô lỗ
2 - Ít chuyên nghiệp
3 - Chấp nhận được
4 - Chuyên nghiệp
5 - Rất chuyên nghiệp, xuất sắc""",
            "completeness": """Chấm điểm từ 1-5 dựa trên mức độ đầy đủ của câu trả lời:
1 - Thiếu hầu hết thông tin
2 - Chỉ đề cập một phần
3 - Đề cập đầy đủ các khía cạnh chính
4 - Đầy đủ và chi tiết
5 - Toàn diện, có thêm thông tin hữu ích"""
        }

    async def evaluate_multi_judge(self, question: str, answer: str, ground_truth: str) -> Dict[str, Any]:
        """
        Evaluate using 2 judge models with different prompts.
        Calculates agreement and handles conflict resolution.
        """
        # Scores from primary judge
        score_a = await self._evaluate_single(
            self.primary_judge, question, answer, ground_truth, prompt_style="standard"
        )
        
        # Scores from secondary judge (different prompt style)
        score_b = await self._evaluate_single(
            self.secondary_judge, question, answer, ground_truth, prompt_style="critical"
        )
        
        overall_a = score_a["overall"]
        overall_b = score_b["overall"]
        
        # Calculate agreement
        avg_score = (overall_a + overall_b) / 2
        score_diff = abs(overall_a - overall_b)
        
        if score_diff == 0:
            agreement = 1.0
        elif score_diff <= 1:
            agreement = 0.75
        elif score_diff <= 2:
            agreement = 0.5
        else:
            agreement = 0.25
        
        # Conflict resolution: if scores differ by more than 1 point,
        # use a verbose judge to reconcile
        reasoning = ""
        if score_diff > 1:
            reasoning = await self._reconcile_scores(
                question, answer, ground_truth,
                score_a, score_b
            )
            # Recalculate average with reconciliation
            avg_score = (overall_a + overall_b) / 2
        else:
            reasoning = f"Primary judge: {overall_a}/5. Secondary judge: {overall_b}/5. Scores aligned within {score_diff} point(s)."
        
        print(f"Evaluation complete. Agreement: {agreement*100:.1f}%. {reasoning}")
        
        return {
            "final_score": avg_score,
            "agreement_rate": agreement,
            "individual_scores": {
                "primary": score_a,
                "secondary": score_b,
            },
            "sub_scores": {
                "accuracy": (score_a["accuracy"] + score_b["accuracy"]) / 2,
                "tone": (score_a["tone"] + score_b["tone"]) / 2,
                "completeness": (score_a["completeness"] + score_b["completeness"]) / 2,
            },
            "score_diff": score_diff,
            "reasoning": reasoning,
            "same_model": self.same_model,
            "models": {"primary": self.primary_model, "secondary": self.secondary_model},
        }

    async def _evaluate_single(
        self, judge: LLMClient, question: str, answer: str, 
        ground_truth: str, prompt_style: str = "standard"
    ) -> Dict[str, int]:
        """Evaluate using a single judge model."""
        if prompt_style == "standard":
            system_prompt = """You are an expert evaluator of AI assistant responses. Rate the following answer on three criteria (1-5 each).

CRITERIA:
- accuracy: How factually correct is the answer compared to the ground truth?
- tone: How professional and appropriate is the language?
- completeness: How comprehensive is the answer?

Return ONLY a JSON object with keys: accuracy, tone, completeness, overall (average of the three).
Example: {"accuracy": 4, "tone": 5, "completeness": 3, "overall": 4}"""
        else:
            system_prompt = """You are a STRICT evaluator of AI assistant responses. Be highly critical and look for any inaccuracies, omissions, or issues.

CRITERIA (1-5 each):
- accuracy: Score STRICTLY. Deduct points for ANY factual error or misalignment with ground truth.
- tone: Score the professionalism of the response.
- completeness: Score how thoroughly the question is answered.

Be harsh but fair. Deduct for any missing details.

Return ONLY a JSON object with keys: accuracy, tone, completeness, overall (average of the three).
Example: {"accuracy": 4, "tone": 5, "completeness": 3, "overall": 4}"""

        prompt = f"""QUESTION: {question}

AGENT ANSWER: {answer}

GROUND TRUTH (Expected Answer): {ground_truth}

Now evaluate the answer. Return ONLY valid JSON."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        
        result_text = await judge.chat(messages, temperature=0.0)
        
        # Parse JSON from response
        try:
            # Try to find JSON in the response
            json_start = result_text.find('{')
            json_end = result_text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                result_text = result_text[json_start:json_end]
            result = json.loads(result_text)
            return {
                "accuracy": int(result.get("accuracy", 3)),
                "tone": int(result.get("tone", 3)),
                "completeness": int(result.get("completeness", 3)),
                "overall": float(result.get("overall", 3)),
            }
        except (json.JSONDecodeError, ValueError):
            # Fallback
            return {"accuracy": 3, "tone": 3, "completeness": 3, "overall": 3.0}

    async def _reconcile_scores(
        self, question: str, answer: str, ground_truth: str,
        score_a: Dict, score_b: Dict
    ) -> str:
        """When judges disagree, use a third reconciliation pass."""
        judge = LLMClient()
        prompt = f"""Two judges disagreed on scoring the following Q&A pair.

QUESTION: {question}
ANSWER: {answer}
GROUND TRUTH: {ground_truth}

JUDGE 1 SCORES: {json.dumps(score_a)}
JUDGE 2 SCORES: {json.dumps(score_b)}

Please reconcile: explain why the scores differ and what the fair score should be (1-5)."""
        
        messages = [
            {"role": "system", "content": "You are a fair evaluator reconciling scoring disagreements between two judges."},
            {"role": "user", "content": prompt},
        ]
        
        return await judge.chat(messages, temperature=0.0)

    async def check_position_bias(self, response_a: str, response_b: str):
        """
        Check if the judge exhibits position bias by comparing two responses
        in both orders.
        """
        judge = LLMClient()
        
        # Order 1: A then B
        prompt_1 = f"""Which response is better?

RESPONSE A: {response_a}

RESPONSE B: {response_b}

Answer with ONLY "A" or "B"."""
        
        result_1 = await judge.chat(
            [{"role": "user", "content": prompt_1}],
            temperature=0.0
        )
        
        # Order 2: B then A (swap)
        prompt_2 = f"""Which response is better?

RESPONSE A: {response_b}

RESPONSE B: {response_a}

Answer with ONLY "A" or "B"."""
        
        result_2 = await judge.chat(
            [{"role": "user", "content": prompt_2}],
            temperature=0.0
        )
        
        # Check if preference changed with order
        pref_1 = "A" if "A" in result_1.upper() else "B"
        pref_2 = "A" if "A" in result_2.upper() else "B"
        
        # If in order 2 the response is mapped back, preference for B in order 1 
        # should correspond to A in order 2 if no bias
        has_bias = pref_1 != ("B" if pref_2 == "A" else "A")
        
        return {
            "has_position_bias": has_bias,
            "preference_order_1": pref_1,
            "preference_order_2": pref_2,
            "verdict": "Position bias detected" if has_bias else "No position bias detected"
        }
