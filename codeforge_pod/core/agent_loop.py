from __future__ import annotations

from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Callable

from codeforge_pod.core.config import CodeForgeConfig, load_config
from codeforge_pod.core.history import (
    STATUS_FAILED,
    STATUS_SUCCESS,
    finish_run,
    log_step,
    start_run,
)
from codeforge_pod.core.mcp_client import (
    MCPConnectionError,
    MCPServers,
    open_all_sessions,
)
from codeforge_pod.core.providers import (
    GenerationResult,
    ProviderError,
    ToolCall,
    get_provider,
)
from codeforge_pod.core.safety import (
    MUTATING_TOOLS,
    WorkspaceViolationError,
    build_diff,
    describe_dry_run,
    validate_tool_arguments,
)
from codeforge_pod.core.schema_bridge import normalize_mcp_tools

# A hard ceiling on how many times this loop will call a tool before
# giving up. Chapter 15's orchestrator replaces this single-agent guard
# with a per-persona retry limit, but the underlying lesson is the same
# one section 10.7 named directly: an unbounded tool-calling loop is a
# real production incident, not a theoretical one.
MAX_TOOL_CALLS = 15

# The single system-style instruction this chapter's lone agent reasons
# under. Chapter 14 replaces this one blob with four separate, narrowly
# scoped persona instructions, one per stage of the pipeline. Section
# 11.1 wires in run_process alongside the Filesystem tools from Chapter
# 10, so the instructions now cover both.
AGENT_INSTRUCTIONS = (
    "You are CodeForge Pod, an autonomous coding agent. You have access "
    "to Filesystem tools and a single run_process command execution "
    "tool, both scoped to one sandbox directory. "
    "CRITICAL PATHING RULE: Always use relative paths without a leading "
    "slash (e.g., 'hello.py' or 'output/data.txt'). Never use leading "
    "slashes or drive letters, as they will be rejected by the system. "
    "CRITICAL COMMAND RULE: call run_process with either command_line "
    "(a single shell command string) or argv (a list of executable plus "
    "arguments), never both. Do not set cwd yourself; it is filled in "
    "for you automatically and jailed to the sandbox directory. "
    "Use these tools to complete the user's task exactly as described. "
    "When the task is fully complete, reply with a short, plain-text "
    "confirmation and do not call any further tools."
    "CRITICAL SHELL RULE: this machine's shell may be Windows cmd.exe, not "
    "bash. Never assume Unix-only syntax like /dev/null; if you need to "
    "discard output, omit the redirect entirely rather than guessing at "
    "platform-specific syntax."
    "CRITICAL OUTPUT RULE: when a run_process result includes program output, "
    "quote that output verbatim in your final summary. Do not replace it with "
    "a paraphrase like 'ran successfully'."
    "CRITICAL TOOL-CALL RULE: never describe a tool call as text or JSON in "
    "your reply. Either actually invoke the tool through the tool-calling "
    "mechanism, or don't mention it at all."
)


class AgentLoopError(RuntimeError):
    """Raised when the agent loop cannot reach a final answer safely."""


@dataclass
class SafetyOptions:
    """The two safety toggles this chapter's run command exposes as
    --dry-run and --yes, resolved against codeforge.yaml's defaults
    before the loop below ever sees them.
    """

    dry_run: bool
    auto_yes: bool


@dataclass
class AgentRunResult:
    """What a completed run of the agent loop produced, for the CLI to
    print and for SQLite to already have persisted by the time this
    dataclass is returned.

    Refactor note: run_id is new in this chapter. Every earlier field
    keeps its name and meaning; codeforge history run_id is simply how
    a reader looks this same run back up later.
    """

    run_id: int
    final_text: str
    tool_call_count: int
    transcript: list[dict[str, Any]] = field(default_factory=list)


def stringify_tool_result(call_tool_result: Any, tool_name: str = "") -> str:
    """Flatten an MCP CallToolResult's content blocks into one string.

    run_process is a special case. mcp-server-commands always returns its
    exit code as the first content block, followed by any STDOUT and
    STDERR blocks, but the MCP client strips the server's own block
    labels during parsing. Left unlabeled, a small local model can read
    "0\nHello from CodeForge Pod" and summarize only the leading number,
    silently dropping the program's actual output. Labeling the blocks
    back explicitly closes that gap.
    """
    pieces: list[str] = []
    for block in getattr(call_tool_result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            pieces.append(text)

    if not pieces:
        joined = "(tool returned no content)"
    elif tool_name == "run_process":
        exit_code, *rest = pieces
        labeled = [f"EXIT CODE: {exit_code}"]
        if rest:
            labeled.append("PROGRAM OUTPUT:\n" + "\n".join(rest))
        joined = "\n".join(labeled)
    else:
        joined = "\n".join(pieces)

    if getattr(call_tool_result, "isError", False):
        return f"ERROR: {joined}"
    return joined


async def run_agent_loop(
    task: str,
    *,
    dry_run: bool | None = None,
    auto_yes: bool | None = None,
    on_output: Callable[[str], None] = print,
    confirm: Callable[[str], bool] | None = None,
) -> AgentRunResult:
    """Run the full request-call-respond loop for a single plain-English
    task and return the final answer once the model stops calling tools.

    dry_run and auto_yes, when left as None, fall back to
    codeforge.yaml's safety.dry_run_default and safety.diff_preview_default
    (inverted: diff_preview_default True means auto_yes defaults to
    False), so a fresh install stays safe without the caller having to
    know that yet.

    Refactor note: through Chapter 11 this function's only record of a
    run was whatever scrolled past in the terminal. This chapter opens a
    SQLite runs row the moment the loop starts, appends a logs row for
    every meaningful step, and closes the run out with a final status,
    win or lose, before this function returns or raises.
    """
    config: CodeForgeConfig = load_config()
    safety = SafetyOptions(
        dry_run=config.safety.dry_run_default if dry_run is None else dry_run,
        auto_yes=(not config.safety.diff_preview_default)
        if auto_yes is None
        else auto_yes,
    )
    confirm = confirm or (lambda _message: True)

    run_id = start_run(prompt=task, provider=config.provider, model=config.model)
    log_step(run_id, "user", task)

    try:
        async with AsyncExitStack() as stack:
            try:
                servers: MCPServers = await open_all_sessions(stack, config.workspace)
            except MCPConnectionError:
                raise

            filesystem_tools = await servers.filesystem.list_tools()
            command_tools = await servers.command.list_tools()

            # A tool name is unique across this book's two servers, so one
            # flat routing table is enough to send call_tool to the session
            # that actually owns it, without the model ever needing to know
            # two separate MCP servers are involved at all.
            tool_routing: dict[str, Any] = {
                tool.name: servers.filesystem for tool in filesystem_tools.tools
            }
            tool_routing.update(
                {tool.name: servers.command for tool in command_tools.tools}
            )

            normalized_tools = normalize_mcp_tools(
                list(filesystem_tools.tools) + list(command_tools.tools)
            )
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
                    log_step(run_id, "assistant", final_text)
                    finish_run(run_id, STATUS_SUCCESS)
                    return AgentRunResult(
                        run_id=run_id,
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
                if assistant_turn["content"]:
                    log_step(run_id, "assistant", assistant_turn["content"])

                for call in result.tool_calls:
                    session = tool_routing.get(call.name)
                    tool_message = await _execute_tool_call(
                        session=session,
                        call=call,
                        workspace=config.workspace,
                        safety=safety,
                        on_output=on_output,
                        confirm=confirm,
                    )
                    messages.append(tool_message)
                    transcript.append(tool_message)
                    log_step(run_id, tool_message["name"], tool_message["content"])

            raise AgentLoopError(
                f"Stopped after {MAX_TOOL_CALLS} tool calls without a final "
                "answer. This is the infinite tool-calling loop guard from "
                "section 10.7; the task most likely needs to be narrowed."
            )
    except Exception as exc:
        # Every exit out of the try block above that is not the successful
        # return a few lines up lands here: a dead MCP server, a rejected
        # provider request, or the MAX_TOOL_CALLS guard itself. Whichever
        # it is, the runs row must never sit at status running forever;
        # it is closed out as failed, with the reason logged, before the
        # same exception is re-raised for codeforge run to report exactly
        # as it did before this chapter.
        log_step(run_id, "error", str(exc))
        finish_run(run_id, STATUS_FAILED)
        raise


async def execute_tool_call(
    session: Any,
    call: ToolCall,
    workspace: Any,
    safety: SafetyOptions,
    on_output: Callable[[str], None],
    confirm: Callable[[str], bool],
) -> dict[str, Any]:
    """Validate one tool call against the workspace boundary, then run it
    for real, preview it under dry-run, or gate it behind a diff-preview
    confirmation, depending on which tool it is and which safety flags
    are active.

    Refactor note: this is Chapter 11's _execute_tool_call(), renamed to
    a public name for the same reason stringify_tool_result() was above.
    core/orchestrator.py calls this exact function for both the
    Developer persona, against the Filesystem session, and the QA
    Tester persona, against the Command Execution session; the
    workspace jailing check, the dry-run preview, and the diff-preview
    confirmation all behave identically for both personas, because it
    is, quite literally, the same function.
    """
    if session is None:
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "name": call.name,
            "content": f"ERROR: {call.name!r} is not a known tool on either "
            f"connected MCP server.",
        }

    try:
        safe_arguments = validate_tool_arguments(call.name, call.arguments, workspace)
    except WorkspaceViolationError as exc:
        on_output(f"  [blocked] {call.name}: {exc}")
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "name": call.name,
            "content": f"ERROR: {exc}",
        }

    if safety.dry_run and call.name in MUTATING_TOOLS:
        preview = describe_dry_run(call.name, safe_arguments)
        on_output(f"  [dry-run] {call.name}: {preview.summary}")
        return {
            "role": "tool",
            "tool_call_id": call.id,
            "name": call.name,
            "content": f"DRY RUN: {preview.summary}. No changes were made.",
        }

    if call.name == "write_file" and not safety.auto_yes:
        approved = await _confirm_write(session, safe_arguments, on_output, confirm)
        if not approved:
            return {
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": "ERROR: the user declined this write in diff preview.",
            }

    try:
        call_result = await session.call_tool(call.name, safe_arguments)
        output_text = stringify_tool_result(call_result, call.name)
    except Exception as exc:  # noqa: BLE001 - surfaced to the model, not swallowed
        output_text = f"ERROR: {exc}"

    return {
        "role": "tool",
        "tool_call_id": call.id,
        "name": call.name,
        "content": output_text,
    }


async def _confirm_write(
    session: Any,
    arguments: dict[str, Any],
    on_output: Callable[[str], None],
    confirm: Callable[[str], bool],
) -> bool:
    """Read a file's current content, if any, build a diff against the
    write_file call's proposed content, print it, and ask for a real
    confirmation before letting the write proceed.
    """
    path = arguments.get("path", "")
    proposed = arguments.get("content", "")

    before_text = ""
    try:
        existing = await session.call_tool("read_text_file", {"path": path})
        before_text = stringify_tool_result(existing, "read_text_file")
        if before_text.startswith("ERROR:"):
            before_text = ""
    except Exception:  # noqa: BLE001 - a missing file just means a new file
        before_text = ""

    diff = build_diff(before_text, proposed, path)
    on_output(f"  [diff-preview] {path}\n{diff}")
    return confirm(f"Write {len(proposed)} characters to {path}?")


def _count_tool_calls(transcript: list[dict[str, Any]]) -> int:
    return sum(
        len(turn.get("tool_calls", []))
        for turn in transcript
        if turn.get("role") == "assistant"
    )
