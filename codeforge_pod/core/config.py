from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "codeforge.yaml"

DEFAULT_PROVIDER = "gemini"

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-5-mini",
    "ollama": "llama3.1",
}

@dataclass
class CodeForgeConfig:
    provider: str
    model: str  

def load_config() -> CodeForgeConfig:
    
    if not CONFIG_PATH.exists():
        return CodeForgeConfig(provider=DEFAULT_PROVIDER, model=DEFAULT_MODELS[DEFAULT_PROVIDER])
    
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    provider = raw.get("provider", DEFAULT_PROVIDER)
    model = raw.get("model", DEFAULT_MODELS.get(provider, ""))
    return CodeForgeConfig(provider=provider, model=model)

def save_config(config: CodeForgeConfig) -> None:
    raw: dict = {}
    if CONFIG_PATH.exists():
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    raw["provider"] = config.provider
    raw["model"] = config.model
    CONFIG_PATH.write_text(yaml.dump(raw, sort_keys=False), encoding="utf-8")