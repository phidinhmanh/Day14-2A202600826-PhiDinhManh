# Báo cáo Phân tích Thất bại (Failure Analysis Report)

> Tài liệu này được tạo sau khi `python main.py` chạy xong. Số liệu bên dưới
> sẽ được fill từ `reports/benchmark_results.json` + `reports/release_gate.json`.

## 1. Tổng quan Benchmark

### V1 (SupportAgent — chunk_size=500, default prompt)
- **Tổng số cases:** 50
- **Pass / Fail / Error:** X / Y / Z
- **Pass rate:** 0.XX
- **Avg judge score:** X.XX / 5
- **Hit Rate / MRR:** 0.XX / 0.XX
- **p50 / p95 / p99 latency:** X.XXs / X.XXs / X.XXs
- **Total tokens:** X,XXX
- **Cost (USD):** $0.XXXXX

### V2 (AgentV2 — chunk_size=350, citation-focused prompt)
- **Tổng số cases:** 50
- **Pass / Fail / Error:** X / Y / Z
- **Pass rate:** 0.XX
- **Avg judge score:** X.XX / 5
- **Hit Rate / MRR:** 0.XX / 0.XX
- **p50 / p95 / p99 latency:** X.XXs / X.XXs / X.XXs
- **Total tokens:** X,XXX
- **Cost (USD):** $0.XXXXX

## 2. So sánh V1 vs V2 (Regression)
| Metric | V1 | V2 | Δ | Verdict |
|---|---|---|---|---|
| avg_score | X.XX | X.XX | +0.XX | — |
| hit_rate | 0.XX | 0.XX | +0.XX | — |
| mrr | 0.XX | 0.XX | +0.XX | — |
| agreement_rate | 0.XX | 0.XX | +0.XX | — |
| p95_latency | X.XX | X.XX | +0.XX | — |
| cost_usd | $X.XX | $X.XX | +$X.XX | — |

**Release Gate verdict:** (APPROVE | APPROVE_WITH_COST_WARN | BLOCK_RELEASE | ROLLBACK | MANUAL_REVIEW)

## 3. Phân nhóm lỗi (Failure Clustering)
| Nhóm lỗi | Số lượng (V1) | Số lượng (V2) | Nguyên nhân dự kiến |
|----------|---------------|---------------|---------------------|
| Hallucination | X | X | Retriever lấy sai context |
| Incomplete | X | X | Prompt quá ngắn, không yêu cầu chi tiết |
| Tone Mismatch | X | X | Agent trả lời quá suồng sã |
| Adversarial fail (prompt injection, OOC, paraphrase, multilingual) | X | X | Judge hoặc agent bị confuse |
| Position bias detected | X | X | Judge prefers first-listed response |

## 4. Phân tích 5 Whys (Chọn 3 case tệ nhất)

### Case #1: [Mô tả ngắn]
1. **Symptom:** Agent trả lời sai về...
2. **Why 1:** LLM không thấy thông tin trong context.
3. **Why 2:** Vector DB không tìm thấy tài liệu liên quan nhất.
4. **Why 3:** Chunking size quá lớn làm loãng thông tin quan trọng.
5. **Why 4:** ...
6. **Root Cause:** Chiến lược Chunking không phù hợp với dữ liệu bảng biểu.

## 5. Kế hoạch cải tiến (Action Plan)
- [ ] Thay đổi Chunking strategy từ Fixed-size sang Semantic Chunking.
- [ ] Cập nhật System Prompt để nhấn mạnh vào việc "Chỉ trả lời dựa trên context".
- [ ] Thêm bước Reranking vào Pipeline.
- [ ] Nếu V2 thắng V1 về hit_rate nhưng đắt hơn: cân nhắc cap top_k xuống 3 cho V3.
- [ ] Nếu position bias detected: shuffle order trước khi judge.
