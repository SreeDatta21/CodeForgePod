"""
Language: Python 3.14.6
Key Libraries: typer, rich, textual, mcp, a2a-sdk, python-dotenv, pyyaml,
    google-genai, fastapi, uvicorn, sqlite3, asyncio
Purpose: Own the headless, four-stage multi-agent state machine (Product
    Manager, Developer, QA Tester, Reviewer) that Chapter 14 defined the
    personas for. Pass a growing context payload between stages, gate
    every mutating tool call behind the same workspace jailing, dry-run,
    and diff-preview safety layer Chapter 11 built, run the bounded
    self-correction retry loop, and write every state transition to a
    JSON ledger so the Textual dashboard (Chapter 17) and the A2A Task
    status stream (Chapter 16) both have one live source of truth to
    read from.
Book: Engineering Multi-Agent Systems For Professionals
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Callable

from codeforge_pod.core.agent_loop import (
    MAX_TOOL_CALLS,
    AgentLoopError,
    SafetyOptions,
    execute_tool_call,
)
from codeforge_pod.core.config import CodeForgeConfig, PROJECT_ROOT, load_config
from codeforge_pod.core.history import (
    STATUS_FAILED,
    STATUS_NEEDS_HUMAN_REVIEW,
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
from codeforge_pod.core.personas import (
    DEVELOPER_PERSONA,
    PM_PERSONA,
    QA_TESTER_PERSONA,
    REVIEWER_PERSONA,
    Persona,
)
from codeforge_pod.core.providers import GenerationResult, ProviderError, get_provider
from codeforge_pod.core.schema_bridge import normalize_mcp_tools

# The JSON ledger this whole book keeps coming back to: one small file,
# sitting next to codeforge.yaml at the project root, that every reader
# of the current run's live state polls instead of reaching into
# another process's memory. Picture two people in different rooms who
# can only communicate by reading and writing the same whiteboard bolted
# to the wall between them. Neither one ever walks into the other's
# room; they both just keep glancing at the board. The CLI process
# running codeforge run is the one holding the marker. The Textual
# dashboard from Chapter 17, the browser view from Chapter 19, and the
# A2A Task status stream from Chapter 16 are all just readers of the
# same board, and none of them needs to know anything about asyncio,
# MCP, or which LLM provider is active to make sense of what they see.
LEDGER_PATH = PROJECT_ROOT / "codeforge_ledger.json"

# How many of the most recent log lines the ledger keeps inline. The
# full transcript always lives in SQLite's logs table; the ledger only
# ever needs enough recent history for a dashboard to render something
# meaningful, not a full audit trail.
LEDGER_LOG_TAIL = 50

# The state machine's named stages, in the exact order Chapter 4 argued
# for: a simple, deterministic pipeline before any general graph of
# agents is worth reaching for. STAGE_DONE and STAGE_NEEDS_REVIEW are
# the two terminal states; every other stage always moves forward, or,
# in the Developer's case, loops backward exactly once per retry.
STAGE_PM = "pm"
STAGE_DEVELOPER = "developer"
STAGE_QA = "qa_tester"
STAGE_REVIEWER = "reviewer"
STAGE_DONE = "done"
STAGE_NEEDS_REVIEW = "done_needs_human_review"
STAGE_FAILED = "failed"


class OrchestratorError(RuntimeError):
    """Raised when the orchestrator cannot complete a run safely, for a
    reason no amount of retrying would fix, such as a dead MCP server or
    a rejected provider request.
    """


@dataclass
class OrchestrationContext:
    """The context payload Chapter 4 described as the shared record that
    travels between stages: the original task, each persona's key
    output so far, and the running retry count. Every stage function
    below reads only the fields it actually needs off this one object
    and appends its own output to it before handing it to the next
    stage, exactly the way a relay racer only ever touches the baton
    long enough to run their own leg before passing it on.
    """

    task: str
    pm_spec: str = ""
    developer_summary: str = ""
    qa_report: str = ""
    reviewer_verdict: str = ""
    reviewer_reason: str = ""
    retry_count: int = 0


@dataclass
class OrchestratorResult:
    """What a completed orchestrated run produced, for codeforge run to
    print and for a caller to inspect. status is one of
    history.STATUS_SUCCESS or history.STATUS_NEEDS_HUMAN_REVIEW; a
    genuinely unrecoverable failure raises OrchestratorError instead of
    ever being returned as a result.
    """

    run_id: int
    status: str
    context: OrchestrationContext


def _write_ledger_atomic(state: dict[str, Any]) -> None:
    """Serialize state to LEDGER_PATH without ever letting a concurrent
    reader observe a half-written file.

    json.dump straight into LEDGER_PATH would work almost all of the
    time, and fail exactly when it matters most: the Textual dashboard's
    polling timer landing mid-write and reading a truncated, unparseable
    file. Writing to a temporary file in the same directory first, then
    calling os.replace(), sidesteps that race entirely. os.replace() is
    atomic on every operating system this book targets, so any reader
    that opens LEDGER_PATH at any moment either sees the previous
    complete state or this one, never a mixture of both.
    """
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(
        dir=str(LEDGER_PATH.parent), prefix=".ledger_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
        os.replace(temp_path, LEDGER_PATH)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def read_ledger() -> dict[str, Any] | None:
    """Read the current ledger state, or None if no run has ever written
    one yet. Chapter 17's dashboard.py and Chapter 16's a2a_server.py
    both import this exact function rather than reading LEDGER_PATH
    directly, so the on-disk shape of the ledger only has to be
    understood correctly in one place.
    """
    if not LEDGER_PATH.exists():
        return None
    try:
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # A read landing on the extremely narrow window between
        # tempfile creation and os.replace() is the only way this
        # should ever happen, and even that window no longer exists
        # for the write itself; this is a defensive fallback for an
        # externally corrupted file, not an expected code path.
        return None


def _update_ledger(
    run_id: int,
    stage: str,
    active_persona: str | None,
    retry_count: int,
    log_lines: list[str],
) -> None:
    state = {
        "current_run_id": run_id,
        "current_stage": stage,
        "active_persona": active_persona,
        "retry_count": retry_count,
        "recent_logs": log_lines[-LEDGER_LOG_TAIL:],
    }
    _write_ledger_atomic(state)


async def _run_reasoning_only_persona(
    persona: Persona, prompt: str
) -> GenerationResult:
    """Call a no-tools persona, the Product Manager or the Reviewer, with
    a single prompt and return its structured result directly. Neither
    persona is ever handed a tools argument at all, not even an empty
    list, exactly as Chapter 14 designed: a persona with tool_scope
    ToolScope.NONE reasons and writes, and nothing else.
    """
    provider = get_provider()
    messages = [
        {"role": "user", "content": f"{persona.system_instruction}\n\n{prompt}"}
    ]
    return await provider.generate(messages, tools=None)


async def _run_tool_using_persona(
    persona: Persona,
    prompt: str,
    session: Any,
    normalized_tools: list[dict[str, Any]],
    workspace: Any,
    safety: SafetyOptions,
    on_output: Callable[[str], None],
    confirm: Callable[[str], bool],
    run_id: int,
) -> str:
    """Run the same request-call-respond loop Chapter 10 built, scoped to
    exactly one MCP session and one persona's system instruction, and
    return the persona's final plain-text reply once it stops calling
    tools.

    This is the one piece of Chapter 15's own new logic that mirrors
    core/agent_loop.py's run_agent_loop() closely on purpose: the
    Developer persona, talking only to the Filesystem session, and the
    QA Tester persona, talking only to the Command Execution session,
    both need the identical call-a-tool, get-a-result, keep-reasoning
    cycle. What actually executes each tool call, workspace jailing,
    dry-run preview, and diff-preview confirmation, is not duplicated
    here; it is the exact execute_tool_call() function Chapter 11 built
    and this chapter promoted to a public name in core/agent_loop.py,
    imported and reused as-is.
    """
    provider = get_provider()
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"{persona.system_instruction}\n\n{prompt}"}
    ]

    for _ in range(MAX_TOOL_CALLS):
        try:
            result: GenerationResult = await provider.generate(
                messages, tools=normalized_tools
            )
        except ProviderError:
            raise

        if not result.tool_calls:
            final_text = result.text or "(the model returned an empty response)"
            log_step(run_id, persona.name, final_text)
            return final_text

        assistant_turn = {
            "role": "assistant",
            "content": result.text,
            "tool_calls": [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in result.tool_calls
            ],
        }
        messages.append(assistant_turn)
        if assistant_turn["content"]:
            log_step(run_id, persona.name, assistant_turn["content"])

        for call in result.tool_calls:
            tool_message = await execute_tool_call(
                session=session,
                call=call,
                workspace=workspace,
                safety=safety,
                on_output=on_output,
                confirm=confirm,
            )
            messages.append(tool_message)
            log_step(run_id, tool_message["name"], tool_message["content"])

    raise AgentLoopError(
        f"The {persona.display_name} persona stopped after {MAX_TOOL_CALLS} tool "
        f"calls without a final answer. This is the same infinite tool-calling "
        f"loop guard section 10.7 introduced, now applied per persona."
    )


def _parse_reviewer_verdict(verdict_text: str) -> tuple[bool, str]:
    """Split the Reviewer persona's one-line reply into a pass/fail flag
    and the reason that followed it, tolerating the model wrapping its
    answer in a little extra whitespace or a stray leading dash.

    The Reviewer's own system instruction, in core/personas.py, is
    already strict about the exact output format: PASS: <reason> or
    FAIL: <reason>. This function still checks case-insensitively and
    falls back to treating anything that is not an unambiguous PASS as
    a fail, because a self-correction loop that silently treats a
    malformed verdict as a pass is worse than one that retries one extra
    time it did not strictly need to.
    """
    cleaned = verdict_text.strip().lstrip("-").strip()
    if cleaned.upper().startswith("PASS"):
        _, _, reason = cleaned.partition(":")
        return True, reason.strip() or "no reason given"
    _, _, reason = cleaned.partition(":")
    return False, reason.strip() or cleaned or "no reason given"


async def run_orchestrated_task(
    task: str,
    *,
    dry_run: bool | None = None,
    auto_yes: bool | None = None,
    on_output: Callable[[str], None] = print,
    confirm: Callable[[str], bool] | None = None,
) -> OrchestratorResult:
    """Run the full four-stage pipeline, Product Manager, Developer, QA
    Tester, Reviewer, for a single plain-English task, with a bounded
    self-correction retry loop between the Reviewer and the Developer.

    dry_run and auto_yes resolve against codeforge.yaml's safety
    defaults exactly as they did for core/agent_loop.py's run_agent_loop()
    in Chapter 11; this function is codeforge run's new entry point from
    this chapter onward, replacing that single-agent call directly.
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
    log_lines: list[str] = [f"user: {task}"]

    def _remember(step: str, message: str) -> None:
        log_lines.append(f"{step}: {message}")

    context = OrchestrationContext(task=task)

    try:
        async with AsyncExitStack() as stack:
            try:
                servers: MCPServers = await open_all_sessions(stack, config.workspace)
            except MCPConnectionError:
                raise

            filesystem_response = await servers.filesystem.list_tools()
            command_response = await servers.command.list_tools()
            filesystem_tools = normalize_mcp_tools(filesystem_response.tools)
            command_tools = normalize_mcp_tools(command_response.tools)

            # Phase 1, Product Manager. The PM persona receives only the
            # raw task text, per Chapter 14's persona definitions, and
            # has no tools at all.
            _update_ledger(run_id, STAGE_PM, PM_PERSONA.name, 0, log_lines)
            on_output(f"[{PM_PERSONA.display_name}] writing the specification...")
            pm_result = await _run_reasoning_only_persona(PM_PERSONA, f"Task: {task}")
            context.pm_spec = pm_result.text or "(the Product Manager returned nothing)"
            log_step(run_id, PM_PERSONA.name, context.pm_spec)
            _remember(PM_PERSONA.name, context.pm_spec)
            on_output(context.pm_spec)

            # Phases 2 through 4 run inside the self-correction loop.
            # retry_count reaches config.orchestrator.max_retries only
            # after that many *failing* Reviewer verdicts; the loop
            # therefore runs at most max_retries + 1 total attempts,
            # exactly as section 15.4 specifies.
            max_retries = config.orchestrator.max_retries
            reviewer_reason = ""

            while True:
                # Phase 2, Developer. On the first attempt the Developer
                # sees only the PM's specification. On every retry after
                # a failing review, the Reviewer's stated reason is
                # appended to the prompt, so the Developer is correcting
                # a named problem, never guessing at what went wrong.
                _update_ledger(
                    run_id,
                    STAGE_DEVELOPER,
                    DEVELOPER_PERSONA.name,
                    context.retry_count,
                    log_lines,
                )
                developer_prompt = f"Specification:\n{context.pm_spec}"
                if reviewer_reason:
                    developer_prompt += (
                        f"\n\nThe Reviewer rejected your previous attempt "
                        f"for this reason: {reviewer_reason}\nFix it."
                    )
                on_output(
                    f"[{DEVELOPER_PERSONA.display_name}] "
                    f"attempt {context.retry_count + 1} of {max_retries + 1}..."
                )
                context.developer_summary = await _run_tool_using_persona(
                    DEVELOPER_PERSONA,
                    developer_prompt,
                    servers.filesystem,
                    filesystem_tools,
                    config.workspace,
                    safety,
                    on_output,
                    confirm,
                    run_id,
                )
                _remember(DEVELOPER_PERSONA.name, context.developer_summary)
                on_output(context.developer_summary)

                # Phase 3, QA Tester. The QA Tester only ever sees the
                # Developer's confirmation of what was written, never the
                # PM's specification, exactly as Chapter 14 scoped it.
                _update_ledger(
                    run_id,
                    STAGE_QA,
                    QA_TESTER_PERSONA.name,
                    context.retry_count,
                    log_lines,
                )
                on_output(f"[{QA_TESTER_PERSONA.display_name}] running it...")
                context.qa_report = await _run_tool_using_persona(
                    QA_TESTER_PERSONA,
                    f"The Developer reported:\n{context.developer_summary}",
                    servers.command,
                    command_tools,
                    config.workspace,
                    safety,
                    on_output,
                    confirm,
                    run_id,
                )
                _remember(QA_TESTER_PERSONA.name, context.qa_report)
                on_output(context.qa_report)

                # Phase 4, Reviewer. The Reviewer sees the Developer's
                # code changes and the QA Tester's execution report, and
                # nothing else; it has no tools of any kind.
                _update_ledger(
                    run_id,
                    STAGE_REVIEWER,
                    REVIEWER_PERSONA.name,
                    context.retry_count,
                    log_lines,
                )
                on_output(f"[{REVIEWER_PERSONA.display_name}] judging the work...")
                reviewer_prompt = (
                    f"Developer's changes:\n{context.developer_summary}\n\n"
                    f"QA Tester's report:\n{context.qa_report}"
                )
                reviewer_result = await _run_reasoning_only_persona(
                    REVIEWER_PERSONA, reviewer_prompt
                )
                context.reviewer_verdict = (
                    reviewer_result.text or "FAIL: the Reviewer returned nothing"
                )
                log_step(run_id, REVIEWER_PERSONA.name, context.reviewer_verdict)
                _remember(REVIEWER_PERSONA.name, context.reviewer_verdict)
                on_output(context.reviewer_verdict)

                passed, reason = _parse_reviewer_verdict(context.reviewer_verdict)
                context.reviewer_reason = reason

                if passed:
                    finish_run(run_id, STATUS_SUCCESS)
                    _update_ledger(
                        run_id, STAGE_DONE, None, context.retry_count, log_lines
                    )
                    return OrchestratorResult(
                        run_id=run_id, status=STATUS_SUCCESS, context=context
                    )

                if context.retry_count >= max_retries:
                    finish_run(run_id, STATUS_NEEDS_HUMAN_REVIEW)
                    _update_ledger(
                        run_id,
                        STAGE_NEEDS_REVIEW,
                        None,
                        context.retry_count,
                        log_lines,
                    )
                    return OrchestratorResult(
                        run_id=run_id,
                        status=STATUS_NEEDS_HUMAN_REVIEW,
                        context=context,
                    )

                # The Reviewer failed the work and the retry ceiling has
                # not been reached yet. Route control back to the
                # Developer with the Reviewer's stated reason folded
                # into the next attempt's prompt.
                context.retry_count += 1
                reviewer_reason = reason
                on_output(
                    f"Reviewer said FAIL: {reason}. Retrying with the Developer "
                    f"({context.retry_count} of {max_retries})..."
                )
    except Exception as exc:
        log_step(run_id, "error", str(exc))
        finish_run(run_id, STATUS_FAILED)
        _update_ledger(run_id, STAGE_FAILED, None, context.retry_count, log_lines)
        raise
