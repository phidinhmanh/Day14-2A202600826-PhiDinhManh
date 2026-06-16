import asyncio
import json
import os
import time

from engine.runner import BenchmarkRunner
from agent.main_agent import SupportAgent
from agent.chromdb_store import ChromaDBStore
from agent.chunker import StructureChunker
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge


DATASET_PATH = "data/golden_set.jsonl"
HANDBOOK_PATH = "data/Employee Handbook.md"
# Cap the dataset for fast dev runs. Override via env: MAX_CASES=50 python main.py
MAX_CASES = int(os.getenv("MAX_CASES", "10"))


async def index_handbook(vector_store: ChromaDBStore) -> bool:
    """Index the Employee Handbook into ChromaDB (uses the store's own chunker)."""
    if not os.path.exists(HANDBOOK_PATH):
        print(f"❌ Handbook not found at {HANDBOOK_PATH}")
        return False

    if vector_store.count() > 0:
        print(f"📚 Handbook already indexed ({vector_store.count()} chunks) for collection '{vector_store.collection_name}'")
        return True

    with open(HANDBOOK_PATH, "r", encoding="utf-8") as f:
        handbook_text = f.read()

    print(f"📚 Indexing handbook ({len(handbook_text)} chars) into '{vector_store.collection_name}'...")
    count = vector_store.index_document(handbook_text)
    print(f"✅ Indexed {count} chunks")
    return True


async def run_benchmark_with_results(agent_version: str, agent_class=SupportAgent, vector_store: ChromaDBStore | None = None):
    """Run the full benchmark pipeline for one agent variant and return (results, summary, overall)."""
    print(f"\n{'='*60}")
    print(f"🚀 Khởi động Benchmark cho {agent_version} ({agent_class.__name__})")
    print(f"{'='*60}")

    # Check dataset
    if not os.path.exists(DATASET_PATH):
        print(f"❌ Thiếu {DATASET_PATH}. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return None, None, None

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if not dataset:
        print(f"❌ File {DATASET_PATH} rỗng. Hãy tạo ít nhất 1 test case.")
        return None, None, None

    if MAX_CASES > 0 and len(dataset) > MAX_CASES:
        print(f"⚡ Capping dataset: {len(dataset)} → {MAX_CASES} (set MAX_CASES=0 to disable)")
        dataset = dataset[:MAX_CASES]

    print(f"📊 Dataset: {len(dataset)} test cases loaded")

    # Initialize components — caller may pass a pre-built store
    # (V2 needs its own collection + chunker; V1 uses the default).
    if vector_store is None:
        vector_store = ChromaDBStore()
    if not await index_handbook(vector_store):
        return None, None, None

    # Build agent (V1 / V2) with its own collection
    agent = agent_class(vector_store)
    evaluator = RetrievalEvaluator()
    judge = LLMJudge(primary_model=os.getenv("JUDGE_MODEL", "gemini/gemma-4-31b-it"))

    # Run benchmark
    runner = BenchmarkRunner(agent, evaluator, judge, version=agent_version)
    results, overall, position_bias_checks = await runner.run_all(dataset)

    # Build summary
    summary = {
        "metadata": {
            "version": agent_version,
            "agent_class": agent_class.__name__,
            "agent_name": agent.name,
            "total": overall["total"],
            "passed": overall["passed"],
            "failed": overall["failed"],
            "errors": overall["errors"],
            "pass_rate": overall["pass_rate"],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": overall.get("model") or agent.llm.model,
        },
        "metrics": {
            "avg_score": overall["avg_judge_score"],
            "hit_rate": overall["avg_hit_rate"],
            "mrr": overall["avg_mrr"],
            "agreement_rate": overall["avg_agreement"],
            "avg_latency": overall["avg_latency"],
            "p50_latency": overall["p50_latency"],
            "p95_latency": overall["p95_latency"],
            "p99_latency": overall["p99_latency"],
            "cost_usd": overall["cost_usd"],
            "total_tokens": overall["tokens"]["total"],
            "sub_scores": {
                "accuracy": overall["avg_accuracy"],
                "tone": overall["avg_tone"],
                "completeness": overall["avg_completeness"],
            },
        },
        "position_bias": position_bias_checks,
    }

    return results, summary, overall


async def run_benchmark(version, agent_class=SupportAgent, vector_store: ChromaDBStore | None = None):
    """Run benchmark and return summary only."""
    _, summary, _ = await run_benchmark_with_results(version, agent_class, vector_store)
    return summary


def _release_gate(v1: dict, v2: dict) -> tuple[str, str]:
    """Return (verdict, reason) based on V2 vs V1 metric deltas."""
    score_delta = v2["metrics"]["avg_score"] - v1["metrics"]["avg_score"]
    hit_rate_delta = v2["metrics"]["hit_rate"] - v1["metrics"]["hit_rate"]
    cost_delta = v2["metrics"]["cost_usd"] - v1["metrics"]["cost_usd"]

    if score_delta >= 0 and hit_rate_delta >= 0 and cost_delta <= 0:
        return "APPROVE", (
            f"V2 ≥ V1 về score ({score_delta:+.4f}) và hit_rate ({hit_rate_delta:+.4f}) "
            f"đồng thời rẻ hơn ({cost_delta:+.6f} USD)."
        )
    if score_delta >= 0 and hit_rate_delta >= 0 and cost_delta > 0:
        return "APPROVE_WITH_COST_WARN", (
            f"V2 ≥ V1 về chất lượng nhưng đắt hơn {cost_delta:+.6f} USD. "
            "Đề xuất review cost ceiling trước khi merge."
        )
    if score_delta < -0.5:
        return "BLOCK_RELEASE", (
            f"V2 giảm chất lượng quá nhiều ({score_delta:+.4f}). Không merge."
        )
    if hit_rate_delta < -0.1:
        return "ROLLBACK", (
            f"V2 giảm hit_rate ({hit_rate_delta:+.4f}) — retrieval kém hơn. Rollback V1."
        )
    return "MANUAL_REVIEW", (
        f"V2 thay đổi nhỏ: score {score_delta:+.4f}, hit_rate {hit_rate_delta:+.4f}. "
        "Cần human review."
    )


async def main():
    print("🏭 AI EVALUATION FACTORY - BENCHMARK PIPELINE")
    print("=" * 60)

    # Import AgentV2 lazily so V1 path still works if V2 import errors
    try:
        from agent.agent_v2 import AgentV2
        v2_class = AgentV2
        print("✅ AgentV2 imported")
    except Exception as e:
        print(f"⚠️ AgentV2 import failed: {e}. Falling back to SupportAgent for V2.")
        v2_class = SupportAgent

    # Build per-version stores so V1 and V2 each get their own
    # collection + chunker (A/B must compare apples to apples).
    v1_store = ChromaDBStore()
    v2_chunker = StructureChunker(chunk_size=350, chunk_overlap=50)
    v2_store = ChromaDBStore(
        collection_name=os.getenv("AGENT_V2_COLLECTION", "handbook_v2"),
        chunker=v2_chunker,
    )

    # Run V1
    v1_summary = await run_benchmark("Agent_V1_Base", SupportAgent, v1_store)

    # Run V2
    v2_results, v2_summary, v2_overall = await run_benchmark_with_results(
        "Agent_V2_Optimized", v2_class, v2_store,
    )

    if not v1_summary or not v2_summary:
        print("❌ Không thể chạy Benchmark. Kiểm tra lại data/golden_set.jsonl và LLM endpoint.")
        return

    # Print regression comparison
    print("\n" + "=" * 60)
    print("📊 --- KẾT QUẢ SO SÁNH (REGRESSION) ---")
    print("=" * 60)

    metrics_list = [
        ("Điểm trung bình (judge)", "avg_score"),
        ("Hit Rate (retrieval)", "hit_rate"),
        ("MRR (retrieval)", "mrr"),
        ("Agreement Rate (judges)", "agreement_rate"),
        ("Avg Latency (s)", "avg_latency"),
        ("p95 Latency (s)", "p95_latency"),
        ("Cost (USD)", "cost_usd"),
        ("Total Tokens", "total_tokens"),
    ]
    for label, key in metrics_list:
        v1_val = v1_summary["metrics"].get(key, 0)
        v2_val = v2_summary["metrics"].get(key, 0)
        delta = v2_val - v1_val
        if key == "total_tokens":
            delta_str = f"{int(delta):+d}"
        else:
            delta_str = f"{delta:+.4f}" if key != "cost_usd" else f"{delta:+.6f}"
        print(f"  {label:<26} V1={v1_val:<12.4f} V2={v2_val:<12.4f} Δ={delta_str}")

    # Per-case results
    print(f"\n{'='*60}")
    print("📋 PER-CASE RESULTS (V2):")
    print(f"{'='*60}")
    for i, r in enumerate(v2_results):
        status_icon = {"pass": "✅", "fail": "❌", "error": "⚠️"}.get(r["status"], "?")
        score = r.get("judge", {}).get("final_score", 0.0)
        hr = r.get("retrieval", {}).get("hit_rate", 0.0)
        mrr = r.get("retrieval", {}).get("mrr", 0.0)
        lat = r.get("latency", 0.0)
        print(f"  {status_icon} Case {i+1}: {r['test_case'][:80]}...")
        print(f"     Score={score:.2f}/5  Hit={hr}  MRR={mrr:.3f}  Lat={lat:.2f}s")

    # Save reports
    os.makedirs("reports", exist_ok=True)
    os.makedirs("analysis", exist_ok=True)

    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)
    print(f"\n📁 Saved: reports/summary.json")

    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)
    print(f"📁 Saved: reports/benchmark_results.json")

    with open("reports/v1_summary.json", "w", encoding="utf-8") as f:
        json.dump(v1_summary, f, ensure_ascii=False, indent=2)
    print(f"📁 Saved: reports/v1_summary.json")

    # Release gate
    verdict, reason = _release_gate(v1_summary, v2_summary)
    gate_payload = {
        "verdict": verdict,
        "reason": reason,
        "v1_summary": v1_summary,
        "v2_summary": v2_summary,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open("reports/release_gate.json", "w", encoding="utf-8") as f:
        json.dump(gate_payload, f, ensure_ascii=False, indent=2)
    print(f"📁 Saved: reports/release_gate.json")

    print(f"\n{'='*60}")
    print("🔍 REGRESSION GATE ANALYSIS")
    print("=" * 60)
    print(f"Quyết định: {verdict}")
    print(f"Lý do: {reason}")


if __name__ == "__main__":
    asyncio.run(main())
