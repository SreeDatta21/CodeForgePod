from __future__ import annotations
from dotenv import load_dotenv
from codeforge_pod.core.config import CodeForgeConfig, load_config
import asyncio
import os

from abc import ABC, abstractmethod

# Load environment variables from .env file 
load_dotenv()

class ProviderError(RuntimeError):
    """ Raised when a provider cannot be launched or connected to. """
    
class LLMProvider(ABC):
    """ Abstract base class for LLM providers. """
    
    def __init__(self, model: str) -> None:
        self.model = model
        
    @abstractmethod
    async def generate(self, prompt: str, tools: list[dict] | None = None) -> str:
        """ Generate text from the given prompt using the provider's model. """
        pass

class GeminiProvider(LLMProvider):
    """ Provider for the Gemini LLM. """
    
    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.api_key = os.environ.get("GEMINI_API_KEY")
        
        if not self.api_key:
            raise ProviderError("GEMINI_API_KEY is not set in the environment variables.")
        
        from google import genai
        
        self._client = genai.Client(api_key=self.api_key)
    
    async def generate(self, prompt: str, tools: list[dict] | None = None) -> str:
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as e:
            raise ProviderError(f"Failed to generate content with Gemini: {e}") from e
        return response.text or ""

class OpenAIProvider(LLMProvider):
    """ Provider for OpenAI LLM."""
    
    def __init__(self, model: str) -> None:
        super().__init__(model)
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ProviderError("OPENAI_API_KEY is not set in the environment variables.")
        from openai import AsyncOpenAI
        
        self._client = AsyncOpenAI(api_key=api_key)
        
    async def generate(self, prompt: str, tools: list[dict] | None = None) -> str:
        try:
            response = await self._client.responses.create(
                model=self.model,
                input=prompt,
            )
        except Exception as e:
            raise ProviderError(f"Failed to generate content with OpenAI: {e}") from e
        return response.output_text or ""

class OllamaProvider(LLMProvider):
    """ Provider for Ollama LLM."""
    
    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        from ollama import AsyncClient
        
        self._client = AsyncClient(host=self.host)
        
    async def generate(self, prompt: str, tools: list[dict] | None = None) -> str:
        try:
            response = await self._client.chat(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
        except Exception as e:
            raise ProviderError(f"Failed to generate content with Ollama: {e}") from e
        return response.message.content or ""

_PROVIDER_CLASSES: dict[str, type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "ollama": OllamaProvider,
}

def get_provider(config: CodeForgeConfig | None = None) -> LLMProvider:
    config = config or load_config()
    provider_class = _PROVIDER_CLASSES.get(config.provider)
    if not provider_class:
        raise ProviderError(f"Unsupported provider: {config.provider}")
    return provider_class(config.model)

async def _smoke_test() -> None:
    provider = get_provider()
    reply = await provider.generate("Say hello in a friendly way.")
    print(f"Provider {provider.__class__.__name__} replied: {reply}")

if __name__ == "__main__":
    asyncio.run(_smoke_test())
    