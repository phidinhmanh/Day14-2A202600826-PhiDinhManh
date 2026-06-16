"""
AgentV2 — Optimized variant for A/B comparison vs SupportAgent (V1).

Differences from V1:
  1. Tighter chunker (chunk_size=350 vs V1's 500) — more granular retrieval
     surface, expected to improve hit_rate on tricky / paraphrased questions.
  2. Stricter system prompt — concise 2-3 sentence answers, always cite the
     section name in brackets. Expected to improve judge "completeness" +
     "tone" sub-scores and reduce hallucinated detail.
  3. Isolated ChromaDB collection (`handbook_v2`) so re-indexing with the
     tighter chunker does not clobber V1's index.
"""

import asyncio
import json
import os
from typing import Any, Dict

from agent.chunker import StructureChunker
from agent.chromdb_store import ChromaDBStore
from agent.llm import LLMClient
from agent.main_agent import SupportAgent


V2_SYSTEM_PROMPT = (
    "You are a concise Employee Handbook assistant. "
    "Use the available tools to find the relevant section, then answer in 2-3 sentences. "
    "ALWAYS cite the section name in square brackets, e.g. [Section IV.A.1.a]. "
    "If the answer is not in the handbook, reply exactly: 'Not found in handbook.' "
    "Do not invent policy details."
)


class AgentV2(SupportAgent):
    """
    Optimized agent. Subclass of SupportAgent: reuses the tool definitions
    and _execute_tool implementation, but swaps the system prompt and the
    default chunker / vector store.
    """

    def __init__(self, vector_store: ChromaDBStore | None = None):
        # Build the V2-specific chunker first; pass to base init via store
        self._v2_chunker = StructureChunker(chunk_size=350, chunk_overlap=50)
        # Bypass SupportAgent.__init__'s default store; build our own
        # collection so V1's index stays intact.
        if vector_store is None:
            vector_store = ChromaDBStore(
                collection_name=os.getenv("AGENT_V2_COLLECTION", "handbook_v2"),
                chunker=self._v2_chunker,
            )
        else:
            vector_store.set_chunker(self._v2_chunker)

        # Call grandparent init to skip SupportAgent's store creation
        # (its __init__ only stores vector_store into self.store, no other
        # state we need to duplicate).
        SupportAgent.__init__(self, vector_store=vector_store)
        self.name = "SupportAgent-v2"

    async def query(self, question: str) -> Dict[str, Any]:
        """
        Same flow as SupportAgent.query but with the V2 system prompt.
        Reuses the tool definitions and _execute_tool from the parent.
        """
        messages = [
            {"role": "system", "content": V2_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        usage_estimated = False
        last_model = self.llm.model

        # 1. Decide tools
        first = await self.llm.chat_with_tools_full(
            messages=messages,
            tools=self.tools,
        )
        response = first["message"]
        if first.get("usage"):
            prompt_tokens += first["usage"]["prompt_tokens"]
            completion_tokens += first["usage"]["completion_tokens"]
            total_tokens += first["usage"]["total_tokens"]
            last_model = first.get("model") or last_model
        else:
            usage_estimated = True

        # 2. Execute tool calls (reuse parent)
        tool_results = []
        if response.tool_calls:
            for tool_call in response.tool_calls:
                func_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    args = {}
                result = await self._execute_tool(func_name, args)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                })
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call],
                })
                messages.append(tool_results[-1])

            # 3. Final answer
            second = await self.llm.chat_full(messages, temperature=0.0)
            final_response = second["content"]
            if second.get("usage"):
                prompt_tokens += second["usage"]["prompt_tokens"]
                completion_tokens += second["usage"]["completion_tokens"]
                total_tokens += second["usage"]["total_tokens"]
                last_model = second.get("model") or last_model
            else:
                usage_estimated = True
        else:
            final_response = response.content or ""

        if total_tokens == 0:
            prompt_tokens = self.llm.count_tokens(V2_SYSTEM_PROMPT) + self.llm.count_tokens(question)
            completion_tokens = self.llm.count_tokens(final_response)
            total_tokens = prompt_tokens + completion_tokens
            usage_estimated = True

        contexts, retrieved_ids = self._collect_contexts(tool_results)
        return {
            "answer": final_response,
            "contexts": contexts,
            "retrieved_ids": retrieved_ids,
            "metadata": {
                "model": last_model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "usage_estimated": usage_estimated,
                "sources": ["Employee Handbook.md"],
                "num_tool_calls": len(tool_results),
                "agent_variant": "v2",
            },
        }

    @staticmethod
    def _collect_contexts(tool_results: list) -> tuple[list, list]:
        """Extract context texts and chunk_ids from tool result payloads."""
        contexts: list = []
        retrieved_ids: list = []
        for tr in tool_results:
            try:
                data = json.loads(tr["content"])
            except json.JSONDecodeError:
                data = {}
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "text" in item:
                        contexts.append(item["text"])
                        if "chunk_id" in item:
                            retrieved_ids.append(item["chunk_id"])
            elif isinstance(data, dict) and "text" in data:
                contexts.append(data["text"])
                if "chunk_id" in data:
                    retrieved_ids.append(data["chunk_id"])
        return contexts, retrieved_ids


if __name__ == "__main__":
    async def test():
        from agent.agent_v2 import AgentV2
        store = ChromaDBStore(collection_name="handbook_v2", chunker=StructureChunker(chunk_size=350))
        if store.count() == 0:
            with open("data/Employee Handbook.md", "r", encoding="utf-8") as f:
                text = f.read()
            n = store.index_document(text)
            print(f"V2 Indexed {n} chunks with tighter chunker")
        agent = AgentV2(store)
        resp = await agent.query("Can I work a second job on weekends?")
        print("V2 Answer:", resp["answer"][:400])
        print("V2 tokens:", resp["metadata"]["total_tokens"], "contexts:", len(resp["contexts"]))

    asyncio.run(test())
