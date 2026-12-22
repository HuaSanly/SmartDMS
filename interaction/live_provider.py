"""Explicitly configured OpenAI-compatible adapter. No network at construction."""
import asyncio
from dataclasses import dataclass, field
from math import isfinite
from urllib.parse import urlsplit

import httpx
from openai import AsyncOpenAI


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.query or url.fragment or url.hostname.endswith(".invalid")
                or any(c.isspace() for c in self.base_url)):
            raise ValueError("Provide an approved HTTPS API base URL without credentials, query or fragment")
        if not self.api_key.strip() or not self.model.strip() or self.model == "your-model-id":
            raise ValueError("Configure LLM_API_KEY and LLM_MODEL locally")


class OpenAICompatibleProvider:
    def __init__(self, config: LLMConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        self.config = config
        self.transport = transport

    def complete(self, *, instruction: str, payload: str, timeout_sec: float) -> str:
        if not isfinite(timeout_sec) or not .05 <= timeout_sec <= 30:
            raise ValueError("Invalid provider timeout")
        return asyncio.run(asyncio.wait_for(self._request(instruction, payload, timeout_sec), timeout_sec))

    async def _request(self, instruction, payload, timeout_sec):
        async with httpx.AsyncClient(transport=self.transport, timeout=timeout_sec,
                                     follow_redirects=False, trust_env=False) as http:
            async with AsyncOpenAI(api_key=self.config.api_key, base_url=self.config.base_url,
                                   timeout=timeout_sec, max_retries=0, http_client=http) as client:
                result = await client.chat.completions.create(
                    model=self.config.model, max_completion_tokens=128,
                    messages=[{"role":"system", "content":instruction}, {"role":"user", "content":payload}],
                )
                choice = result.choices[0] if len(result.choices) == 1 else None
                if not choice or choice.finish_reason != "stop" or not isinstance(choice.message.content, str):
                    raise ValueError("Provider returned no complete text selection")
                return choice.message.content
