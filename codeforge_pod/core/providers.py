from __future__ import annotations

import asyncio
import json
import os
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

from codeforge_pod.core.config import CodeForgeConfig, load_config
from codeforge_pod.core.schema_bridge import (
    to_gemini_function_declarations,
    to_ollama_tools,
    to_openai_responses_tools,
)

# Loaded once, at import time, so every provider class below can read
# os.environ without each one remembering to call this itself.
load_dotenv()


class ProviderError(RuntimeError):
    """Raised when a provider is misconfigured or a request fails."""


@dataclass
class ToolCall:
    """One tool invocation a model has requested, in CodeForge Pod's own
    provider-agnostic shape, regardless of which vendor produced it."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class GenerationResult:
    """What a single generate() call actually produced: plain text, one
    or more tool calls, or both, since some providers can emit reasoning
    text alongside a function call in the same turn."""

    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMProvider(ABC):
    """The one interface every LLM provider in this book implements.

    Refactor note: Chapter 9 shipped generate(prompt: str, tools) -> str,
    because nothing yet used the tools argument and a single prompt was
    the whole conversation. This chapter's agent loop needs to append a
    tool's real output back into the conversation and call the model
    again, and it needs to tell a finished answer apart from a request to
    call a tool. A single string cannot carry either of those things, so
    generate() is refactored here, in this one visible step, to accept
    the full conversation as messages and return a structured
    GenerationResult instead of bare text. Every persona built from
    Chapter 14 onward calls this same, now-final signature.
    """

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        """Send the full conversation so far to the model and return its
        reply as structured text and, or, tool calls.

        messages is CodeForge Pod's own generic conversation shape, a
        list of dicts shaped one of three ways:
          {"role": "user", "content": "..."}
          {"role": "assistant", "content": "..." | None,
           "tool_calls": [{"id", "name", "arguments"}, ...]}
          {"role": "tool", "tool_call_id": "...", "name": "...",
           "content": "..."}
        Each provider converts this generic shape into its own SDK's
        native message or content format immediately before the call.
        """


class GeminiProvider(LLMProvider):
    """Google Gemini, the default free-tier provider for this book."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ProviderError(
                "GEMINI_API_KEY is missing. Add it to your .env file, "
                "exactly as Chapter 9's section on the Gemini provider "
                "walked you through, then try again."
            )
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def _to_gemini_contents(self, messages: list[dict[str, Any]]) -> list[Any]:
        from google.genai import types

        contents: list[Any] = []
        for message in messages:
            role = message["role"]
            if role == "user":
                contents.append(
                    types.Content(
                        role="user", parts=[types.Part(text=message["content"])]
                    )
                )
            elif role == "assistant":
                parts = []
                if message.get("content"):
                    parts.append(types.Part(text=message["content"]))
                for call in message.get("tool_calls", []):
                    parts.append(
                        types.Part(
                            thought_signature=call["id"],
                            function_call=types.FunctionCall(
                                name=call["name"], args=call["arguments"]
                            ),
                        )
                    )
                contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    name=message["name"],
                                    response={"result": message["content"]},
                                )
                            )
                        ],
                    )
                )
        return contents

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        from google.genai import types

        config = None
        if tools:
            config = types.GenerateContentConfig(
                tools=[
                    types.Tool(
                        function_declarations=to_gemini_function_declarations(tools)
                    )
                ]
            )

        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=self._to_gemini_contents(messages),
                config=config,
            )
        except Exception as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        candidate = response.candidates[0] if response.candidates else None
        parts = candidate.content.parts if candidate and candidate.content else []

        for part in parts or []:
            if getattr(part, "function_call", None):
                call_id = getattr(part, "thought_signature", None)
                if not call_id:
                    call_id = "skip_thought_signature_validator"

                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=part.function_call.name,
                        arguments=dict(part.function_call.args or {}),
                    )
                )
            elif getattr(part, "text", None):
                text_parts.append(part.text)

        return GenerationResult(text="".join(text_parts) or None, tool_calls=tool_calls)


class OpenAIProvider(LLMProvider):
    """OpenAI, wired through the Responses API, as a drop-in alternative."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError(
                "OPENAI_API_KEY is missing. Add it to your .env file "
                "before switching codeforge.yaml's provider field to "
                "openai."
            )
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key)

    def _to_responses_input(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for message in messages:
            role = message["role"]
            if role == "user":
                items.append({"role": "user", "content": message["content"]})
            elif role == "assistant":
                if message.get("content"):
                    items.append({"role": "assistant", "content": message["content"]})
                for call in message.get("tool_calls", []):
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call["id"],
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"]),
                        }
                    )
            elif role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": message["content"],
                    }
                )
        return items

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = to_openai_responses_tools(tools)

        try:
            response = await self._client.responses.create(
                model=self.model,
                input=self._to_responses_input(messages),
                **kwargs,
            )
        except Exception as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for item in response.output:
            if item.type == "message":
                for content in item.content:
                    if content.type == "output_text":
                        text_parts.append(content.text)
            elif item.type == "function_call":
                tool_calls.append(
                    ToolCall(
                        id=item.call_id,
                        name=item.name,
                        arguments=json.loads(item.arguments or "{}"),
                    )
                )

        return GenerationResult(text="".join(text_parts) or None, tool_calls=tool_calls)


class OllamaProvider(LLMProvider):
    """A local Ollama model, for fully offline, zero-cost development."""

    def __init__(self, model: str) -> None:
        super().__init__(model)
        from ollama import AsyncClient

        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self._client = AsyncClient(host=host)

    def _to_ollama_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        ollama_messages: list[dict[str, Any]] = []
        for message in messages:
            role = message["role"]
            if role == "user":
                ollama_messages.append({"role": "user", "content": message["content"]})
            elif role == "assistant":
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": message.get("content") or "",
                }
                if message.get("tool_calls"):
                    entry["tool_calls"] = [
                        {
                            "function": {
                                "name": call["name"],
                                "arguments": call["arguments"],
                            }
                        }
                        for call in message["tool_calls"]
                    ]
                ollama_messages.append(entry)
            elif role == "tool":
                ollama_messages.append({"role": "tool", "content": message["content"]})
        return ollama_messages

    async def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs["tools"] = to_ollama_tools(tools)

        try:
            response = await self._client.chat(
                model=self.model,
                messages=self._to_ollama_messages(messages),
                **kwargs,
            )
        except Exception as exc:
            raise ProviderError(
                f"Ollama request failed: {exc}. Confirm the Ollama "
                f"application is running and that you have pulled "
                f"{self.model} with ollama pull {self.model}."
            ) from exc

        message = response.message
        tool_calls = [
            ToolCall(
                id=uuid.uuid4().hex,
                name=call.function.name,
                arguments=dict(call.function.arguments or {}),
            )
            for call in (message.tool_calls or [])
        ]
        return GenerationResult(text=message.content or None, tool_calls=tool_calls)


_PROVIDER_CLASSES: dict[str, type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
}


def get_provider(config: CodeForgeConfig | None = None) -> LLMProvider:
    """Build the active provider from codeforge.yaml's provider field."""
    config = config or load_config()
    provider_class = _PROVIDER_CLASSES.get(config.provider)
    if provider_class is None:
        raise ProviderError(
            f"Unknown provider {config.provider!r} in codeforge.yaml. "
            f"Valid options are: {', '.join(_PROVIDER_CLASSES)}."
        )
    return provider_class(config.model)


async def _smoke_test() -> None:
    """Send one hardcoded prompt, with no tools, through whichever
    provider is active. Run this directly with
    python codeforge_pod/core/providers.py to prove the active provider
    still works end to end after this chapter's refactor.
    """
    provider = get_provider()
    result = await provider.generate(
        [{"role": "user", "content": "Say hello in five words."}]
    )
    print(f"[{provider.model}] {result.text}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())
