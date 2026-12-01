"""
Language: Python 3.14.6
Key Libraries: mcp
Purpose: Translate the tool payload returned by session.list_tools() into a
    single normalized shape every LLMProvider can consume, then adapt that
    normalized shape into Gemini, OpenAI, and Ollama's own, mutually
    incompatible function-calling formats.
Book: Engineering Multi-Agent Systems For Professionals
"""

from __future__ import annotations

from typing import Any

from mcp.types import Tool as MCPTool

# JSON Schema keys the Filesystem MCP server actually uses to describe its
# tool parameters. Anything outside this set is vendor or tooling noise
# (things like $schema or additionalProperties) that Gemini, OpenAI, and
# Ollama do not need and, in some cases, will reject outright.
_JSON_SCHEMA_KEYS_TO_KEEP = {
    "type",
    "properties",
    "required",
    "items",
    "enum",
    "description",
}


def _clean_json_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively strip a JSON Schema dict down to the keys every
    provider's function-calling format actually understands.

    The Filesystem MCP server's inputSchema is valid JSON Schema, which
    is close to, but not identical to, what a function-calling API wants.
    Nested object properties and array items get the same treatment so a
    parameter like paths, an array of path strings, survives the trip
    intact.
    """
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    cleaned = {
        key: value for key, value in schema.items() if key in _JSON_SCHEMA_KEYS_TO_KEEP
    }
    cleaned.setdefault("type", "object")

    if "properties" in cleaned and isinstance(cleaned["properties"], dict):
        cleaned["properties"] = {
            name: _clean_json_schema(sub_schema)
            for name, sub_schema in cleaned["properties"].items()
        }
    if "items" in cleaned:
        cleaned["items"] = _clean_json_schema(cleaned["items"])

    return cleaned


def normalize_mcp_tools(mcp_tools: list[MCPTool]) -> list[dict[str, Any]]:
    """Convert the raw list_tools() response into CodeForge Pod's own,
    provider-agnostic tool shape: name, description, parameters.

    Every LLMProvider.generate() call receives tools in exactly this
    shape from here on. Individual providers translate it further, into
    their own SDK's function-calling format, immediately before the
    network call, never before.
    """
    normalized: list[dict[str, Any]] = []
    for tool in mcp_tools:
        normalized.append(
            {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": _clean_json_schema(tool.inputSchema),
            }
        )
    return normalized


def to_gemini_function_declarations(
    normalized_tools: list[dict[str, Any]],
) -> list[Any]:
    """Adapt normalized tools into google-genai FunctionDeclaration objects."""
    from google.genai import types

    return [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool["description"],
            parameters=tool["parameters"],
        )
        for tool in normalized_tools
    ]


def to_openai_responses_tools(
    normalized_tools: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Adapt normalized tools into the OpenAI Responses API's flat tool shape.

    Unlike the older Chat Completions tool format, the Responses API does
    not nest name, description, and parameters inside a function key.
    """
    return [
        {
            "type": "function",
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        }
        for tool in normalized_tools
    ]


def to_ollama_tools(normalized_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt normalized tools into Ollama's tool shape, which mirrors the
    OpenAI Chat Completions convention of a nested function object.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            },
        }
        for tool in normalized_tools
    ]
