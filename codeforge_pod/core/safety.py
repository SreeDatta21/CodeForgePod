"""
Language: Python 3.14.6
Key Libraries: pathlib, difflib
Purpose: Enforce workspace jailing against every tool call CodeForge Pod
    is about to execute, and provide the dry-run preview and diff-preview
    helpers the agent loop uses before a write_file or run_process call
    is allowed to touch the real machine.
Book: Engineering Multi-Agent Systems For Professionals
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Which argument keys on which tools carry a filesystem path. This table is
# the single place that knows the Filesystem server uses path, source, and
# destination, and the Command Execution server uses cwd. Wiring in a new
# MCP server later means adding one line here, never touching the
# validation logic itself.
_PATH_ARGUMENT_KEYS: dict[str, tuple[str, ...]] = {
    "read_file": ("path",),
    "read_text_file": ("path",),
    "read_media_file": ("path",),
    "write_file": ("path",),
    "edit_file": ("path",),
    "create_directory": ("path",),
    "list_directory": ("path",),
    "list_directory_with_sizes": ("path",),
    "directory_tree": ("path",),
    "move_file": ("source", "destination"),
    "search_files": ("path",),
    "get_file_info": ("path",),
    "run_process": ("cwd",),
}

# Tools whose whole purpose is to change something on disk or on the host
# machine. Every other tool this book wires in is read-only. The dry-run
# and diff-preview layers only ever need to intercept this set; letting a
# read_file call through untouched, even in dry-run mode, is what keeps
# dry-run genuinely useful instead of blocking the model from gathering
# the context it needs to plan the real write.
MUTATING_TOOLS = frozenset(
    {"write_file", "edit_file", "create_directory", "move_file", "run_process"}
)


class WorkspaceViolationError(RuntimeError):
    """Raised when a tool call's arguments would resolve outside workspace."""


def resolve_within_workspace(candidate: str | Path, workspace: Path) -> Path:
    """Resolve candidate to an absolute path and confirm it lives inside
    workspace, no matter which operating system CodeForge Pod is running
    on or where workspace itself happens to be rooted on disk.

    Path.resolve() collapses every ../ segment, normalizes drive letters
    and case on Windows, and follows symlinks, before this function ever
    compares it to the workspace boundary. That ordering matters: a
    relative-looking argument like ../../Windows/System32 or an absolute
    argument like C:\\Windows\\System32 both resolve to their real,
    final location before the relative_to() check below ever runs, so
    neither one can sneak past a naive string comparison.
    """
    workspace = workspace.resolve()
    candidate_path = Path(candidate)
    resolved = (
        candidate_path.resolve()
        if candidate_path.is_absolute()
        else (workspace / candidate_path).resolve()
    )
    try:
        resolved.relative_to(workspace)
    except ValueError:
        raise WorkspaceViolationError(
            f"{str(candidate)!r} resolves to {resolved}, which is outside the "
            f"configured workspace {workspace}. CodeForge Pod refuses to touch "
            f"anything outside that boundary, whether the request came from "
            f"the model or from a config typo."
        ) from None
    return resolved


def validate_tool_arguments(
    tool_name: str, arguments: dict[str, Any], workspace: Path
) -> dict[str, Any]:
    """Validate every path-shaped argument in a tool call against the
    workspace boundary before it is allowed anywhere near an MCP server.

    Returns a copy of arguments rather than mutating the caller's dict.
    For run_process specifically, a missing cwd is not left to whatever
    directory the Command Execution server subprocess happens to have
    inherited; it is backfilled with the workspace itself, so every
    command this tool ever runs is anchored inside the jail even when
    the model never thought to ask for a working directory at all.
    """
    keys = _PATH_ARGUMENT_KEYS.get(tool_name, ())
    if not keys:
        return dict(arguments)

    validated = dict(arguments)
    for key in keys:
        value = validated.get(key)
        if value is None:
            if tool_name == "run_process" and key == "cwd":
                validated["cwd"] = str(workspace.resolve())
            continue
        if isinstance(value, list):
            for item in value:
                resolve_within_workspace(item, workspace)
        else:
            resolved = resolve_within_workspace(value, workspace)
            if key == "cwd":
                validated["cwd"] = str(resolved)
    return validated


@dataclass
class ToolPreview:
    """A human-readable description of what a tool call would do, built
    without ever letting the call reach the MCP server. This is what
    dry-run mode prints instead of a real result, and what the agent
    loop feeds back to the model so it can keep reasoning as if the
    action had happened.
    """

    tool_name: str
    summary: str
    diff: str | None = None


def build_diff(before_text: str, after_text: str, display_name: str) -> str:
    """Build a unified diff between a file's current content and the
    content a pending write_file call would replace it with.

    An empty before_text means the file does not exist yet; the diff
    then reads as a pure addition, which is exactly what a reviewer
    would want to see for a brand-new file.
    """
    diff_lines = difflib.unified_diff(
        before_text.splitlines(keepends=True),
        after_text.splitlines(keepends=True),
        fromfile=f"a/{display_name}",
        tofile=f"b/{display_name}",
    )
    rendered = "".join(diff_lines)
    return rendered or "(no textual change)"


def describe_dry_run(tool_name: str, arguments: dict[str, Any]) -> ToolPreview:
    """Describe a mutating tool call in plain English for dry-run mode,
    without executing it, reading a file for comparison, or touching the
    MCP server at all.
    """
    if tool_name == "write_file":
        return ToolPreview(
            tool_name=tool_name,
            summary=f"would write {len(str(arguments.get('content', '')))} "
            f"characters to {arguments.get('path')}",
        )
    if tool_name == "edit_file":
        return ToolPreview(
            tool_name=tool_name, summary=f"would edit {arguments.get('path')}"
        )
    if tool_name == "create_directory":
        return ToolPreview(
            tool_name=tool_name,
            summary=f"would create the directory {arguments.get('path')}",
        )
    if tool_name == "move_file":
        return ToolPreview(
            tool_name=tool_name,
            summary=f"would move {arguments.get('source')} to "
            f"{arguments.get('destination')}",
        )
    if tool_name == "run_process":
        command = arguments.get("command_line") or arguments.get("argv")
        return ToolPreview(
            tool_name=tool_name,
            summary=f"would run {command!r} in {arguments.get('cwd')}",
        )
    return ToolPreview(tool_name=tool_name, summary=f"would call {tool_name}")
