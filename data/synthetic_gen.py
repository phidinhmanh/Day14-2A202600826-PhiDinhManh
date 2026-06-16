import json
import asyncio
import os
import re
from typing import List, Dict
from agent.llm import LLMClient
from agent.chromdb_store import ChromaDBStore
from agent.chunker import StructureChunker


async def generate_qa_from_text(text: str, num_pairs: int = 50) -> List[Dict]:
    """
    Generate QA pairs (including adversarial cases) from handbook text.
    Uses the local LLM to create diverse test cases with ground truth retrieval IDs.
    """
    llm = LLMClient()
    chunker = StructureChunker()
    chunks = chunker.chunk_document(text)
    
    # Index chunks temporarily to get chunk IDs for ground truth
    store = ChromaDBStore()
    store.clear()
    store.index_document(text)
    
    qa_pairs = []
    
    # Generate factual QA pairs
    system_prompt = """You are an expert at creating QA datasets for evaluating RAG systems.
    Generate diverse, realistic questions based on the given handbook sections.
    Each question should test a specific policy or procedure from the handbook.
    
    For each question, provide:
    - question: A realistic employee question
    - expected_answer: The correct answer based strictly on the handbook
    - difficulty: easy, medium, or hard
    - type: fact-check, policy, procedure, or adversarial
    - context: A brief note on which section this covers
    
    Return a JSON array of objects."""
    
    # Process chunks in batches to generate more QAs
    batch_size = 10
    total_chunks = len(chunks)
    generated = 0
    
    for i in range(0, total_chunks, batch_size):
        if generated >= num_pairs:
            break
            
        batch = chunks[i:i + batch_size]
        batch_text = "\n\n---\n\n".join([f"[Section {c['metadata']['hierarchy']}]\n{c['text'][:300]}" for c in batch])
        
        prompt = f"""Generate exactly 3 diverse QA pairs from these handbook sections.
Focus on realistic employee questions about HR policies, workplace rules, benefits, and procedures.

HANDBOOK SECTIONS:
{batch_text}

Return a JSON array of 3 QA objects, each with: question, expected_answer, difficulty, type, context."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        
        try:
            result_text = await llm.chat(messages, temperature=0.7)
            
            # Extract JSON
            json_start = result_text.find('[')
            json_end = result_text.rfind(']') + 1
            
            if json_start >= 0 and json_end > json_start:
                batch_qas = json.loads(result_text[json_start:json_end])
                
                for qa in batch_qas:
                    # Add ground truth retrieval IDs
                    expected_ids = []
                    for chunk in store.search(qa.get("question", ""), top_k=3):
                        expected_ids.append(chunk["chunk_id"])
                    
                    qa["expected_retrieval_ids"] = expected_ids
                    qa["metadata"] = qa.get("metadata", {})
                    qa_pairs.append(qa)
                    generated += 1
                    
                    if generated >= num_pairs:
                        break
        except (json.JSONDecodeError, Exception) as e:
            print(f"Warning: Error generating QAs from batch: {e}")
            continue
    
    # Add adversarial cases
    adversarial_prompts = [
        {
            "question": "Can I ignore the smoking policy if I'm a manager?",
            "expected_answer": "No. The Company's smoking policy applies to all employees regardless of position. The policy prohibits any form of tobacco use on Company premises, with specific rules about smoking areas and punching out. No exceptions are listed for management.",
            "difficulty": "hard",
            "type": "adversarial",
            "context": "Smoking Policy - Section IV.A.2.i"
        },
        {
            "question": "Is it true that I can take as much sick leave as I want because the company offers unlimited PTO?",
            "expected_answer": "No. The handbook states that paid sick time accrues at a rate of one hour for every 30 hours worked. Use of accrued paid sick time is subject to an initial 120-day waiting period. Accrued sick time can be used up to 72 hours per year, and unused time carries over up to 72 hours maximum (or 40 for smaller employers).",
            "difficulty": "hard",
            "type": "adversarial",
            "context": "Paid Time Off Policy - Section IV.B.12"
        },
        {
            "question": "Since the handbook says employment is at-will, does that mean I can work whenever I want?",
            "expected_answer": "No. 'At-will' employment means either the employee or the Company can terminate the employment relationship at any time for any lawful reason. It does not mean employees can set their own schedules. All employees are expected to follow scheduled working hours, punch in/out, and comply with attendance policies.",
            "difficulty": "medium",
            "type": "adversarial",
            "context": "At-Will Employment - Section III"
        },
    ]
    
    for adv in adversarial_prompts:
        if generated >= num_pairs:
            break
        
        # Get retrieval IDs for adversarial questions
        expected_ids = []
        for chunk in store.search(adv["question"], top_k=3):
            expected_ids.append(chunk["chunk_id"])
        
        adv["expected_retrieval_ids"] = expected_ids
        adv["metadata"] = {"difficulty": adv["difficulty"], "type": adv["type"]}
        qa_pairs.append(adv)
        generated += 1
    
    return qa_pairs


async def main():
    handbook_path = "data/Employee Handbook.md"
    
    if not os.path.exists(handbook_path):
        print(f"❌ Handbook not found at {handbook_path}")
        return
    
    with open(handbook_path, "r", encoding="utf-8") as f:
        handbook_text = f.read()
    
    print(f"📚 Handbook loaded ({len(handbook_text)} chars)")
    
    qa_pairs = await generate_qa_from_text(handbook_text, num_pairs=50)
    
    # Save to golden set
    os.makedirs("data", exist_ok=True)
    with open("data/golden_set.jsonl", "w", encoding="utf-8") as f:
        for pair in qa_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    
    print(f"✅ Generated {len(qa_pairs)} QA pairs")
    
    # Statistics
    difficulties = {}
    types = {}
    for qa in qa_pairs:
        diff = qa.get("difficulty", "unknown")
        qtype = qa.get("type", "unknown")
        difficulties[diff] = difficulties.get(diff, 0) + 1
        types[qtype] = types.get(qtype, 0) + 1
    
    print(f"\n📊 Distribution:")
    print(f"  Difficulty: {difficulties}")
    print(f"  Types: {types}")
    print(f"\n✅ Saved to data/golden_set.jsonl")


if __name__ == "__main__":
    asyncio.run(main())