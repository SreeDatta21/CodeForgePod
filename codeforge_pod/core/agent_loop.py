"""
Language: Python 3.14.6
Key Libraries: asyncio, mcp
Purpose: Fuse the MCP client from Chapter 8 with the pluggable LLM
    provider layer from Chapter 9 into a single working agent: ask the
    model what to do, run any tool it requests through the Filesystem
    MCP server, feed the result back, and repeat until the model returns
    a final plain-text answer.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from codeforge_pod.core.mcp_client import MCPConnectionError, open_filesystem_session
from codeforge_pod.core.providers import (
    GenerationResult,
    ProviderError,
    ToolCall,
    get_provider,
)
from codeforge_pod.core.schema_bridge import normalize_mcp_tools

# A hard ceiling on how many times this loop will call a tool before
# giving up. Chapter 15's orchestrator replaces this single-agent guard
# with a per-persona retry limit, but the underlying lesson is the same
# one this chapter's Common pitfalls section names directly: an
# unbounded tool-calling loop is a real production incident, not a
# theoretical one.
MAX_TOOL_CALLS = 10

# The single system-style instruction this chapter's lone agent reasons
# under. Chapter 14 replaces this one blob with four separate, narrowly
# scoped persona instructions, one per stage of the pipeline.
AGENT_INSTRUCTIONS = (
    "You are CodeForge Pod, an autonomous coding agent. You have access "
    "to Filesystem tools scoped to a single sandbox directory. "
    "CRITICAL PATHING RULE: Always use relative paths without a leading slash "
    "(e.g., 'hello.py' or 'output/data.txt'). Never use leading slashes "
    "(e.g., '/sandbox/hello.py'), as they will be rejected by the system. "
    "Use these tools to complete the user's task exactly as described. "
    "When the task is fully complete, reply with a short, plain-text confirmation "
    "and do not call any further tools."
)


class AgentLoopError(RuntimeError):
    """Raised when the agent loop cannot reach a final answer safely."""


@dataclass
class AgentRunResult:
    """What a completed run of the agent loop produced, for the CLI to
    print and, starting in Chapter 12, for SQLite to persist."""

    final_text: str
    tool_call_count: int
    transcript: list[dict[str, Any]] = field(default_factory=list)


def _stringify_tool_result(call_tool_result: Any) -> str:
    """Flatten an MCP CallToolResult's content blocks into one string.

    The Filesystem server can return multiple content blocks per call.
    Joining their text is enough context for the model to keep
    reasoning; the full structured result still lives in the transcript
    for anything that needs it later, such as Chapter 12's history log.
    """
    pieces: list[str] = []
    for block in getattr(call_tool_result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            pieces.append(text)
    joined = "\n".join(pieces) if pieces else "(tool returned no content)"
    if getattr(call_tool_result, "isError", False):
        return f"ERROR: {joined}"
    return joined


async def run_agent_loop(task: str) -> AgentRunResult:
    """Run the full request-call-respond loop for a single plain-English
    task and return the final answer once the model stops calling tools.
    """
    async with AsyncExitStack() as stack:
        try:
            session = await open_filesystem_session(stack)
        except MCPConnectionError:
            raise

        tools_response = await session.list_tools()
        normalized_tools = normalize_mcp_tools(tools_response.tools)
        provider = get_provider()

        messages: list[dict[str, Any]] = [
            {"role": "user", "content": f"{AGENT_INSTRUCTIONS}\n\nTask: {task}"}
        ]
        transcript: list[dict[str, Any]] = list(messages)

        for _ in range(MAX_TOOL_CALLS):
            try:
                result: GenerationResult = await provider.generate(
                    messages, tools=normalized_tools
                )
            except ProviderError:
                raise

            if not result.tool_calls:
                final_text = result.text or "(the model returned an empty response)"
                transcript.append({"role": "assistant", "content": final_text})
                return AgentRunResult(
                    final_text=final_text,
                    tool_call_count=_count_tool_calls(transcript),
                    transcript=transcript,
                )

            assistant_turn = {
                "role": "assistant",
                "content": result.text,
                "tool_calls": [
                    {"id": call.id, "name": call.name, "arguments": call.arguments}
                    for call in result.tool_calls
                ],
            }
            messages.append(assistant_turn)
            transcript.append(assistant_turn)

            for call in result.tool_calls:
                tool_message = await _execute_tool_call(session, call)
                messages.append(tool_message)
                transcript.append(tool_message)

        raise AgentLoopError(
            f"Stopped after {MAX_TOOL_CALLS} tool calls without a final answer. "
            "This is the infinite tool-calling loop guard from section 10.7; "
            "the task most likely needs to be narrowed."
        )


async def _execute_tool_call(session: Any, call: ToolCall) -> dict[str, Any]:
    """Execute one tool call through the MCP session and package the
    result as a tool-role conversation turn ready to feed back in."""
    try:
        call_result = await session.call_tool(call.name, call.arguments)
        output_text = _stringify_tool_result(call_result)
    except Exception as exc:  # noqa: BLE001 - surfaced to the model, not swallowed
        output_text = f"ERROR: {exc}"

    return {
        "role": "tool",
        "tool_call_id": call.id,
        "name": call.name,
        "content": output_text,
    }


def _count_tool_calls(transcript: list[dict[str, Any]]) -> int:
    return sum(
        len(turn.get("tool_calls", []))
        for turn in transcript
        if turn.get("role") == "assistant"
    )
