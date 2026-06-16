import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class LLMClient:
    """
    OpenAI-compatible LLM client pointing to localhost:20128/v1
    Uses env vars: LLM_MODEL (model name), LOCAL_API_KEY (api key)
    """
    def __init__(self, model: str | None = None):
        self.base_url = os.getenv("LOCAL_BASE_URL", "http://localhost:20128/v1")
        self.api_key = os.getenv("LOCAL_API_KEY", "")
        self.model = model or os.getenv("LLM_MODEL", "")
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    async def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 4096) -> str:
        """Send a chat completion request."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    async def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.0,
    ):
        """Send a chat completion request with tool calling support."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=temperature,
        )
        return response.choices[0].message

    def get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for a text using the local model."""
        response = self.client.embeddings.create(
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002"),
            input=text,
        )
        return response.data[0].embedding

    def count_tokens(self, text: str) -> int:
        """Approximate token count."""
        return len(text) // 4  # rough approximation