from __future__ import annotations

from typing import Any

from mcp.types import Tool as MCPTool

_JSON_SCHEMA_KEYS_TO_KEEP = {
    "type",
    "properties",
    "required",
    "enum",
    "description",
}

def _clean_json_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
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

def normalize_mcp_tools(mcp_tools: list[MCPtool]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    