"""Minimal chat-model clients (OpenAI-compatible wire format).

Works with DeepSeek's hosted API, a local vLLM / Ollama / llama.cpp server
that exposes ``/v1/chat/completions``, or any other compatible endpoint.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    reasoning: str = ""


class ChatModel:
    """Interface every model backend implements."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatLLM(ChatModel):
    """Client for any OpenAI-compatible ``/chat/completions`` endpoint.

    Environment variables (all optional):
      SOJOURNER_BASE_URL   default https://api.deepseek.com/v1
      SOJOURNER_MODEL      default deepseek-chat
      SOJOURNER_API_KEY / DEEPSEEK_API_KEY
    """

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, timeout: int = 180):
        self.base_url = (base_url or os.environ.get("SOJOURNER_BASE_URL")
                         or "https://api.deepseek.com/v1").rstrip("/")
        self.api_key = (api_key or os.environ.get("SOJOURNER_API_KEY")
                        or os.environ.get("DEEPSEEK_API_KEY") or "")
        self.model = model or os.environ.get("SOJOURNER_MODEL") or "deepseek-chat"
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "No API key configured. Set SOJOURNER_API_KEY (or DEEPSEEK_API_KEY), "
                "or pass --api-key / --base-url for a local server that needs none."
            )
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # surface the server message
            body = exc.read().decode("utf-8", "replace")[:800]
            raise RuntimeError(f"LLM HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach {self.base_url}: {exc.reason}") from exc

        message = data["choices"][0]["message"]
        calls: list[ToolCall] = []
        for raw_call in message.get("tool_calls") or []:
            function = raw_call.get("function", {})
            raw_args = function.get("arguments") or "{}"
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                arguments = {"_raw_arguments": raw_args}
            if not isinstance(arguments, dict):
                arguments = {"value": arguments}
            calls.append(ToolCall(
                id=raw_call.get("id") or f"call_{len(calls)}",
                name=function.get("name", ""),
                arguments=arguments,
            ))
        return LLMResponse(content=message.get("content") or "",
                           tool_calls=calls, usage=data.get("usage") or {})
