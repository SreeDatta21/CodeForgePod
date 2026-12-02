"""
Language: Python 3.14.6
Key Libraries: pyyaml
Purpose: Load codeforge.yaml from the project root and expose the pluggable
    LLM provider settings to the rest of CodeForge Pod as a single typed
    structure, with safe fallbacks for a reader who has not run init yet.
Book: Engineering Multi-Agent Systems For Professionals
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# The single codeforge.yaml this whole project reads from and writes to,
# always resolved relative to this file rather than the current working
# directory or the reader's home folder. core/config.py sits three
# folders below the project root no matter whether that root is
# ~/projects/codeforge-pod on macOS or C:\CodeForgePod on Windows, so
# PROJECT_ROOT stays correct either way.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "codeforge.yaml"

# The workspace CodeForge Pod is jailed to when codeforge.yaml does not
# specify one explicitly, or does not exist yet. Chapters 8 through 10
# hardcoded this same sandbox/ folder directly inside core/mcp_client.py;
# Chapter 11 promotes it to a real, overridable config field instead,
# since the workspace boundary now has to be shared with the Command
# Execution server and re-validated on every single tool call.
DEFAULT_WORKSPACE = PROJECT_ROOT / "sandbox"


DEFAULT_PROVIDER = "gemini"

# One sensible default model per provider, used whenever codeforge.yaml is
# missing a model field, or missing entirely. Gemini's free tier is what
# every fresh install of this book runs against until a reader deliberately
# switches to a paid provider or a local one.
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-5-mini",
    "ollama": "llama3.1",
}


@dataclass
class SafetyConfig:
    """The two safety toggles this chapter introduces. Both default to
    True, per NFR-02 in Chapter 5's Product Requirements Document: dry
    run and diff preview are the default behavior on a fresh install,
    never something a reader has to remember to opt into.
    """

    dry_run_default: bool = True
    diff_preview_default: bool = True


@dataclass
class CodeForgeConfig:
    """The full shape of codeforge.yaml as of this chapter.

    Refactor note: Chapter 9 shipped this dataclass with only provider
    and model. Chapter 11 extends it with workspace and safety, exactly
    as the Product Requirements Document's configuration schema
    predicted in Chapter 5. provider and model are untouched; nothing
    that already reads config.provider or config.model needs to change.
    Chapter 16 extends this dataclass again with the a2a.* fields.
    """

    provider: str
    model: str
    workspace: Path = field(default_factory=lambda: DEFAULT_WORKSPACE)
    safety: SafetyConfig = field(default_factory=SafetyConfig)


def load_config() -> CodeForgeConfig:
    """Read codeforge.yaml if it exists, falling back to sane defaults.

    A missing codeforge.yaml is deliberately not an error. A reader who
    has cloned this project but has not yet run codeforge init should
    still be able to run this chapter's smoke tests against the default
    free-tier provider and the default sandbox/ workspace, with zero
    configuration.
    """
    if not CONFIG_PATH.exists():
        return CodeForgeConfig(
            provider=DEFAULT_PROVIDER,
            model=DEFAULT_MODELS[DEFAULT_PROVIDER],
            workspace=DEFAULT_WORKSPACE,
            safety=SafetyConfig(),
        )

    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    provider = raw.get("provider", DEFAULT_PROVIDER)
    model = raw.get(
        "model", DEFAULT_MODELS.get(provider, DEFAULT_MODELS[DEFAULT_PROVIDER])
    )

    # expanduser() first, so a reader who writes ~/codeforge-pod/sandbox
    # into codeforge.yaml by hand gets what they meant on every OS.
    # resolve() second, so the stored path is always absolute before
    # core/safety.py ever compares another path against it.
    workspace_raw = raw.get("workspace")
    workspace = (
        Path(workspace_raw).expanduser().resolve()
        if workspace_raw
        else DEFAULT_WORKSPACE
    )

    safety_raw = raw.get("safety") or {}
    safety = SafetyConfig(
        dry_run_default=bool(safety_raw.get("dry_run_default", True)),
        diff_preview_default=bool(safety_raw.get("diff_preview_default", True)),
    )

    return CodeForgeConfig(
        provider=provider, model=model, workspace=workspace, safety=safety
    )


def save_config(config: CodeForgeConfig) -> None:
    """Write the given configuration back to codeforge.yaml.

    The file is read first and merged rather than overwritten outright,
    so a future chapter's fields, such as Chapter 16's a2a.* block, are
    never wiped out by an earlier chapter's write.
    """
    raw: dict = {}
    if CONFIG_PATH.exists():
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}

    raw["provider"] = config.provider
    raw["model"] = config.model
    raw["workspace"] = str(config.workspace)
    raw["safety"] = {
        "dry_run_default": config.safety.dry_run_default,
        "diff_preview_default": config.safety.diff_preview_default,
    }

    CONFIG_PATH.write_text(yaml.dump(raw, sort_keys=False), encoding="utf-8")
