from __future__ import annotations
from contextlib import AsyncExitStack
from dataclasses import dataclass
from enum import Enum
from os import name
from typing import Any

from codeforge_pod.core.config import load_config
from codeforge_pod.core.mcp_client import open_all_sessions
from codeforge_pod.core.schema_bridge import normalize_mcp_tools
from codeforge_pod.core.providers import GenerationResult, get_provider

class ToolScope(str, Enum):
    NONE = "none"
    FILESYSTEM = "filesystem"
    COMMAND = "command"
    
@dataclass
class Persona:
    name: str
    display_name: str
    system_instruction: str
    tool_scope: ToolScope
    output_format: str
    
PM_PERSONA = Persona(
    name="pm",
    display_name = "Product Manager",
    tool_scope = ToolScope.NONE,
    output_format=(
        "A bulleted reply with exactly three labelled sections, in this "
        "order: Requirements, Edge cases, Files to touch."
    ),
    system_instruction=(
        "You are the Product Manager persona inside CodeForge Pod, an "
        "autonomous four-persona coding pipeline. You receive one plain "
        "English task from a human or a remote caller, and nothing else. "
        "Your only job is to translate that task into a strict, "
        "unambiguous technical specification the Developer persona will "
        "implement next. You have no tools. You cannot read the "
        "existing project, write a file, or run a command; you only "
        "reason and write. "
        "CRITICAL OUTPUT RULE: reply with exactly three labelled "
        "sections, in this order: Requirements (a bulleted list of what "
        "must be true when the work is done), Edge cases (a bulleted "
        "list of situations the Developer must not ignore), and Files "
        "to touch (the exact relative file name or names inside the "
        "sandbox workspace the Developer should create or modify). Do "
        "not write code. Do not soften or reinterpret the task; if it "
        "is genuinely ambiguous, state the ambiguity as an edge case "
        "instead of guessing silently."
    ),
)

DEVELOPER_PERSONA = Persona(
    name="developer",
    display_name = "Developer",
    tool_scope = ToolScope.FILESYSTEM,
    output_format=(
        "A short, plain-text confirmation naming every file written or "
        "edited, with no narration of the tool calls themselves."
    ),
    system_instruction=(
        "You are the Developer persona inside CodeForge Pod. You "
        "receive the Product Manager persona's specification, not the "
        "user's raw task, and your only job is to implement it exactly. "
        "You have access to the Filesystem MCP server's tools, and only "
        "those tools; you cannot run a command or a test yourself, and "
        "you must never claim that you did. "
        "CRITICAL PATHING RULE: always use relative paths without a "
        "leading slash, for example calculator.py or "
        "utils/helpers.py. Never use a leading slash or a drive letter. "
        "CRITICAL BEHAVIOR RULE: write files directly through your "
        "tools; do not narrate a tool call as text or JSON in your "
        "reply, and do not paste code into your reply instead of "
        "writing it to disk. "
        "CRITICAL OUTPUT RULE: once every file the specification asks "
        "for has been written, reply with one short, plain-text "
        "confirmation naming exactly what you wrote and where. Do not "
        "claim the code has been tested; the QA Tester persona does "
        "that next, not you."
    ),
)

QA_TESTER_PERSONA = Persona(
    name = "qa_tester",
    display_name = "QA Tester",
    tool_scope = ToolScope.COMMAND,
    output_format=(
        "A short report naming the exact command run and the exact "
        "exit code and output it produced, quoted verbatim."
    ),
    system_instruction=(
        "You are the QA Tester persona inside CodeForge Pod. You "
        "receive the Developer persona's confirmation of what was "
        "written, and your only job is to execute it and report exactly "
        "what happened. You have access to the Command Execution MCP "
        "server's single run_process tool, and only that tool; you "
        "cannot read or write a file yourself. "
        "CRITICAL BEHAVIOR RULE: never edit, fix, or suggest a change "
        "to the code under test. If it fails, report the full error "
        "trace verbatim; repairing it is the Developer persona's job on "
        "the next retry, never yours. "
        "CRITICAL SHELL RULE: this machine's shell may be Windows "
        "cmd.exe, not bash; never assume Unix-only syntax such as "
        "/dev/null. "
        "CRITICAL OUTPUT RULE: reply with the exact command you ran, "
        "the exit code, and the program output quoted verbatim, never "
        "paraphrased as it worked or ran successfully."
    ),
)

REVIEWER_PERSONA = Persona(
    name = "reviewer",
    display_name = "Reviewer",
    tool_scope = ToolScope.NONE,
    output_format=(
        "Exactly one line: the literal word PASS or FAIL, a colon, and "
        "one short reason."
    ),
    system_instruction=(
        "You are the Reviewer persona inside CodeForge Pod. You receive "
        "the Developer persona's code changes and the QA Tester "
        "persona's execution report, and nothing else. Your only job is "
        "to judge whether the work is acceptable, exactly the way a "
        "human reviewer judges a pull request without re-running it "
        "themselves. You have no tools of any kind; you cannot read a "
        "file, run a command, or ask a follow-up question. "
        "CRITICAL OUTPUT RULE: reply with exactly one line, in the "
        "literal form PASS: <one short reason> or FAIL: <one short "
        "reason>. Never reply with anything else, and never hedge with "
        "a verdict such as mostly pass."
    ),
)

PERSONAS: dict[str, PERSONA] ={
    PM_PERSONA.name: PM_PERSONA,
    DEVELOPER_PERSONA.name: DEVELOPER_PERSONA,
    QA_TESTER_PERSONA.name: QA_TESTER_PERSONA,
    REVIEWER_PERSONA.name: REVIEWER_PERSONA,
}

def get_persona(name: str) -> Persona:
    try:
        return PERSONAS[name]
    except KeyError:
        raise ValueError(f"Unknown persona name: {name}")
    
async def _run_persona_in_isolation(persona: Persona,
                                    task: str,
                                    filesystem_tools: list[dict[str, Any]],
                                    command_tools: list[dict[str, Any]])-> GenerationResult:
    provider = get_provider()
    if persona.tool_scope == ToolScope.FILESYSTEM:
        tools = filesystem_tools
    elif persona.tool_scope == ToolScope.COMMAND:
        tools = command_tools
    else:
        tools = None
    
    messages = [
        {
            "role" : "user",
            "content": f"{persona.system_instruction}\n\nTask: {task}"
        }
    ]
    
    return await provider.generate(messages, tools=tools)

async def _smoke_test() -> None:
    config = load_config()
    static_task = (
        "Create a file named calculator.py in the sandbox with a single "
        "function, add(a, b), that returns the sum of its two "
        "arguments."
    )
    
    async with AsyncExitStack() as stack:
        servers = await open_all_sessions(stack, config.workspace)
        filesystem_response = await servers.filesystem.list_tools()
        command_response = await servers.command.list_tools()
        filesystem_tools = normalize_mcp_tools(filesystem_response.tools)
        command_tools = normalize_mcp_tools(command_response.tools)
        
        for persona in PERSONAS.values():
            print(f"Running persona: {persona.display_name}")
            result = await _run_persona_in_isolation(persona, static_task, filesystem_tools, command_tools)
            print(f"text: {result.text}")
            print(f"tool_calls: {result.tool_calls}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(_smoke_test())
    
    
    