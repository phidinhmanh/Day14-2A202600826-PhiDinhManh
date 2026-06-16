import asyncio
import json
import os
import time
from engine.runner import BenchmarkRunner
from agent.main_agent import SupportAgent
from agent.chromdb_store import ChromaDBStore
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge


async def index_handbook(vector_store: ChromaDBStore) -> bool:
    """Index the Employee Handbook into ChromaDB."""
    handbook_path = "data/Employee Handbook.md"
    if not os.path.exists(handbook_path):
        print(f"❌ Handbook not found at {handbook_path}")
        return False
    
    if vector_store.count() > 0:
        print(f"📚 Handbook already indexed ({vector_store.count()} chunks)")
        return True
    
    with open(handbook_path, "r", encoding="utf-8") as f:
        handbook_text = f.read()
    
    print(f"📚 Indexing handbook ({len(handbook_text)} chars)...")
    count = vector_store.index_document(handbook_text)
    print(f"✅ Indexed {count} chunks into ChromaDB")
    return True


async def run_benchmark_with_results(agent_version: str):
    """Run the full benchmark pipeline and return results and summary."""
    print(f"\n{'='*60}")
    print(f"🚀 Khởi động Benchmark cho {agent_version}...")
    print(f"{'='*60}")
    
    # Check dataset
    if not os.path.exists("data/golden_set.jsonl"):
        print("❌ Thiếu data/golden_set.jsonl. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return None, None, None
    
    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    
    if not dataset:
        print("❌ File data/golden_set.jsonl rỗng. Hãy tạo ít nhất 1 test case.")
        return None, None, None
    
    print(f"📊 Dataset: {len(dataset)} test cases loaded")
    
    # Initialize components
    vector_store = ChromaDBStore()
    
    # Index handbook if not already
    if not await index_handbook(vector_store):
        return None, None, None
    
    # Create agent with tool calling
    agent = SupportAgent(vector_store)
    evaluator = RetrievalEvaluator()
    judge = LLMJudge()
    
    # Run benchmark
    runner = BenchmarkRunner(agent, evaluator, judge)
    results, overall, position_bias_checks = await runner.run_all(dataset)
    
    # Build summary
    summary = {
        "metadata": {
            "version": agent_version,
            "total": overall["total"],
            "passed": overall["passed"],
            "failed": overall["failed"],
            "pass_rate": overall["pass_rate"],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": agent.llm.model,
        },
        "metrics": {
            "avg_score": overall["avg_judge_score"],
            "hit_rate": overall["avg_hit_rate"],
            "mrr": overall["avg_mrr"],
            "agreement_rate": overall["avg_agreement"],
            "avg_latency": overall["avg_latency"],
            "sub_scores": {
                "accuracy": overall["avg_accuracy"],
                "tone": overall["avg_tone"],
                "completeness": overall["avg_completeness"],
            },
        },
        "position_bias": position_bias_checks,
    }
    
    return results, summary, overall


async def run_benchmark(version):
    """Run benchmark and return summary only."""
    _, summary, _ = await run_benchmark_with_results(version)
    return summary


async def main():
    print("🏭 AI EVALUATION FACTORY - BENCHMARK PIPELINE")
    print("="*60)
    
    # Run V1 benchmark
    v1_summary = await run_benchmark("Agent_V1_Base")
    
    # Run V2 benchmark (same agent but we can modify for regression testing)
    v2_results, v2_summary, v2_overall = await run_benchmark_with_results("Agent_V2_Optimized")
    
    if not v1_summary or not v2_summary:
        print("❌ Không thể chạy Benchmark. Kiểm tra lại data/golden_set.jsonl và LLM endpoint.")
        return
    
    # Print comparison results
    print("\n" + "="*60)
    print("📊 --- KẾT QUẢ SO SÁNH (REGRESSION) ---")
    print("="*60)
    
    metrics_list = [
        ("Điểm trung bình", "avg_score"),
        ("Hit Rate", "hit_rate"),
        ("MRR", "mrr"),
        ("Agreement Rate", "agreement_rate"),
    ]
    
    for label, key in metrics_list:
        v1_val = v1_summary["metrics"].get(key, 0)
        v2_val = v2_summary["metrics"].get(key, 0)
        delta = v2_val - v1_val
        delta_str = f"+{delta:.4f}" if delta >= 0 else f"{delta:.4f}"
        print(f"  {label}: V1={v1_val:.4f} | V2={v2_val:.4f} | Delta={delta_str}")
    
    # Latency comparison
    v1_lat = v1_summary["metrics"].get("avg_latency", 0)
    v2_lat = v2_summary["metrics"].get("avg_latency", 0)
    lat_delta = v2_lat - v1_lat
    print(f"  Latency: V1={v1_lat:.3f}s | V2={v2_lat:.3f}s | {'+' if lat_delta >= 0 else ''}{lat_delta:.3f}s")
    
    # Print per-case results
    print(f"\n{'='*60}")
    print(f"📋 PER-CASE RESULTS:")
    print(f"{'='*60}")
    for i, r in enumerate(v2_results):
        status_icon = "✅" if r["status"] == "pass" else "❌"
        print(f"  {status_icon} Case {i+1}: {r['test_case'][:80]}...")
        print(f"     Score: {r['judge']['final_score']:.2f}/5 | Hit Rate: {r['retrieval']['hit_rate']} | MRR: {r['retrieval']['mrr']:.3f}")
    
    # Save reports
    os.makedirs("reports", exist_ok=True)
    os.makedirs("analysis", exist_ok=True)
    
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)
    print(f"\n📁 Saved: reports/summary.json")
    
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)
    print(f"📁 Saved: reports/benchmark_results.json")
    
    # Regression gate decision
    delta_score = v2_summary["metrics"]["avg_score"] - v1_summary["metrics"]["avg_score"]
    delta_hit_rate = v2_summary["metrics"]["hit_rate"] - v1_summary["metrics"]["hit_rate"]
    
    print(f"\n{'='*60}")
    print("🔍 REGRESSION GATE ANALYSIS")
    print(f"{'='*60}")
    print(f"Score Delta: {delta_score:+.4f}")
    print(f"Hit Rate Delta: {delta_hit_rate:+.4f}")
    
    if delta_score >= 0 and delta_hit_rate >= 0:
        print("✅ QUYẾT ĐỊNH: CHẤP NHẬN BẢN CẬP NHẬT (APPROVE)")
        print("   Chất lượng cải thiện hoặc không thay đổi so với V1")
    elif delta_score < -0.5:
        print("❌ QUYẾT ĐỊNH: TỪ CHỐI (BLOCK RELEASE)")
        print(f"   Chất lượng giảm quá nhiều ({delta_score:.2f} điểm)")
    elif delta_hit_rate < -0.1:
        print("❌ QUYẾT ĐỊNH: ROLLBACK DO RETRIEVAL GIẢM")
        print(f"   Hit Rate giảm ({delta_hit_rate:.2f}) - Chất lượng trích xuất kém hơn")
    else:
        print("⚠️ QUYẾT ĐỊNH: CẦN ĐÁNH GIÁ THÊM (MANUAL REVIEW)")
        print("   Thay đổi không rõ ràng, cần kiểm tra thủ công")


if __name__ == "__main__":
    asyncio.run(main())