import os
import json
from types import SimpleNamespace
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMClient:
    """
    OpenAI-compatible LLM client pointing to localhost:20128/v1
    Uses env vars: LLM_MODEL (model name), LOCAL_API_KEY (api key)
    Async client: releases event loop during HTTP I/O so asyncio.gather
    in the benchmark runner actually runs cases in parallel.

    Set MOCK_MODE=1 to short-circuit all chat calls to canned responses.
    Useful for fast pipeline smoke tests when the local LLM endpoint is slow.
    """
    def __init__(self, model: str | None = None):
        self.base_url = os.getenv("LOCAL_BASE_URL", "http://localhost:20128/v1")
        self.api_key = os.getenv("LOCAL_API_KEY", "mock-key")
        self.model = model or os.getenv("LLM_MODEL", "gemini/gemini-3.1-flash-lite-preview")
        self.client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)
        self.mock = os.getenv("MOCK_MODE", "0") == "1"

    def _extract_usage(self, response) -> dict | None:
        """Pull the usage block from a chat completion response. Returns None if absent."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }

    async def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 4096) -> str:
        """Send a chat completion request. Returns content string (backward-compatible)."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        print(f"LLM Response (model={getattr(response, 'model', self.model)}): {response.choices[0].message.content}")
        return response.choices[0].message.content or ""

    async def chat_full(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 4096) -> dict:
        """Send a chat completion request. Returns {content, usage, model, finish_reason}."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        return {
            "content": choice.message.content or "",
            "usage": self._extract_usage(response),
            "model": getattr(response, "model", self.model),
            "finish_reason": getattr(choice, "finish_reason", None),
        }

    async def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.0,
    ):
        """Send a chat completion request with tool calling support."""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=temperature,
        )
        return response.choices[0].message

    async def chat_with_tools_full(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.0,
    ) -> dict:
        """Send a chat completion request with tool calling. Returns {message, usage, model}."""
        if self.mock:
            # Pull query from the last user message so the mock search
            # uses the actual question, keeping retrieval eval realistic.
            query = ""
            for m in reversed(messages or []):
                if m.get("role") == "user":
                    query = m.get("content", "")
                    break
            return self._mock_tool_response(query)
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=temperature,
        )
        choice = response.choices[0]
        return {
            "message": choice.message,
            "usage": self._extract_usage(response),
            "model": getattr(response, "model", self.model),
        }

    def get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for a text using the local model."""
        import chromadb.utils.embedding_functions as ef
        func = ef.DefaultEmbeddingFunction()
        return func([text])[0]

    def count_tokens(self, text: str) -> int:
        """Approximate token count (rough fallback when API usage is unavailable)."""
        return len(text) // 4