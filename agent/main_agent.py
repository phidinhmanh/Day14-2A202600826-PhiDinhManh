import asyncio
import json
from typing import List, Dict, Any
from agent.llm import LLMClient
from agent.chromdb_store import ChromaDBStore


class SupportAgent:
    """
    RAG Agent with tool calling.
    Uses the handbook ChromaDB for retrieval and locally-hosted LLM for generation.
    Exposes tools for direct question answering, section lookup, and policy search.
    """
    
    def __init__(self, vector_store: ChromaDBStore | None = None):
        self.name = "SupportAgent-v1"
        self.llm = LLMClient()
        self.store = vector_store or ChromaDBStore()
        
        # Define the tools the agent can call
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_handbook",
                    "description": "Search the Employee Handbook for information relevant to a query. Returns the most relevant sections.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query to find relevant handbook sections."
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "Number of top results to return (1-10).",
                                "default": 5
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_section",
                    "description": "Get the content of a specific section by its path name (e.g., 'II. Company Policy', 'IV.A.1.a. Equal Employment Policy').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "section_name": {
                                "type": "string",
                                "description": "The section name or path to look up."
                            }
                        },
                        "required": ["section_name"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_sections",
                    "description": "List all top-level sections in the handbook (e.g., I. Welcome, II. Company Policy, etc.).",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            }
        ]

    async def query(self, question: str) -> Dict[str, Any]:
        """
        Process a question using tool-augmented RAG.
        1. LLM decides which tools to call
        2. Executes tool calls (search_handbook, get_section, list_sections)
        3. LLM generates final answer using tool results
        """
        system_prompt = """You are a helpful Employee Handbook support agent. Use the available tools to find relevant information from the handbook to answer user questions accurately.

When answering:
1. Search the handbook for relevant sections using search_handbook
2. If you need a specific section's full content, use get_section
3. Use list_sections to understand the handbook structure
4. Always cite the section names from the handbook in your answer
5. If the information is not found in the handbook, clearly state that
6. Provide comprehensive answers with specific policy details"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]

        # Aggregate token usage across all LLM calls in this query
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        usage_estimated = False
        last_model = self.llm.model

        # First LLM call - decide which tools to use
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

        # Process tool calls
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
                    "content": json.dumps(result, ensure_ascii=False)
                })
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call]
                })
                messages.append(tool_results[-1])

            # Second LLM call - generate final answer with tool results
            second = await self.llm.chat_full(messages, temperature=0.1)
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

        # Fallback estimate if the local server did not return usage
        if total_tokens == 0:
            prompt_tokens = self.llm.count_tokens(system_prompt) + self.llm.count_tokens(question)
            completion_tokens = self.llm.count_tokens(final_response)
            total_tokens = prompt_tokens + completion_tokens
            usage_estimated = True

        # Gather contexts from search results
        contexts = []
        retrieved_ids = []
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
            }
        }

    async def _execute_tool(self, func_name: str, args: dict) -> Any:
        """Execute a tool by name with given arguments."""
        if func_name == "search_handbook":
            query = args.get("query", "")
            top_k = args.get("top_k", 5)
            results = self.store.search(query, top_k=top_k)
            # Return simplified results
            return [
                {
                    "text": r["text"],
                    "chunk_id": r["chunk_id"],
                    "section": r["metadata"].get("section", ""),
                    "hierarchy": r["metadata"].get("hierarchy", ""),
                    "distance": r["distance"],
                }
                for r in results
            ]
        
        elif func_name == "get_section":
            section_name = args.get("section_name", "")
            # Search for the specific section
            results = self.store.search(section_name, top_k=3)
            # Filter to the most relevant section
            for r in results:
                if section_name.lower() in r["metadata"].get("hierarchy", "").lower():
                    return {
                        "text": r["text"],
                        "chunk_id": r["chunk_id"],
                        "section": r["metadata"].get("section", ""),
                        "hierarchy": r["metadata"].get("hierarchy", ""),
                    }
            # Return best match if section is not found by exact name
            if results:
                return {
                    "text": results[0]["text"],
                    "chunk_id": results[0]["chunk_id"],
                    "section": results[0]["metadata"].get("section", ""),
                    "hierarchy": results[0]["metadata"].get("hierarchy", ""),
                }
            return {"text": "Section not found.", "section": section_name}
        
        elif func_name == "list_sections":
            all_chunks = self.store.get_all_chunks()
            sections = set()
            for c in all_chunks:
                section = c["metadata"].get("section", "")
                hierarchy = c["metadata"].get("hierarchy", "")
                if section and section != "root":
                    sections.add(hierarchy or section)
            return sorted(list(sections))
        
        return {"error": f"Unknown tool: {func_name}"}


if __name__ == "__main__":
    async def test():
        from agent.chromdb_store import ChromaDBStore
        store = ChromaDBStore()
        
        # Check if handbook is indexed
        if store.count() == 0:
            with open("data/Employee Handbook.md", "r", encoding="utf-8") as f:
                handbook_text = f.read()
            count = store.index_document(handbook_text)
            print(f"Indexed {count} chunks from handbook")
        
        agent = SupportAgent(store)
        resp = await agent.query("What is the company policy on smoking?")
        print(f"Answer: {resp['answer'][:500]}...")
        print(f"Contexts used: {len(resp['contexts'])}")
        print(f"Tool calls: {resp['metadata']['num_tool_calls']}")
    
    asyncio.run(test())