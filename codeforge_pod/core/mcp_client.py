"""
Language: Python 3.14.6
Key Libraries: asyncio, mcp
Purpose: Manage the asyncio-driven connections to the local Filesystem and
         Command Execution MCP servers, launching each as a subprocess
         jailed to a caller-supplied workspace directory, and exposing
         both sessions to the rest of CodeForge Pod through one shared
         AsyncExitStack.
Book: Engineering Multi-Agent Systems For Professionals
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from codeforge_pod.core.config import load_config

# Both MCP servers this book wires in ship as Node.js packages on npm.
# npx -y fetches and runs each one on demand, so nothing extra needs to
# be installed globally before this module can launch either of them.
FILESYSTEM_SERVER_COMMAND = "npx"
FILESYSTEM_SERVER_PACKAGE = "@modelcontextprotocol/server-filesystem"

# mcp-server-commands exposes exactly one tool, run_process, which can
# execute either a shell command line or a direct argv invocation. It
# defers to the host operating system's own default shell for command_line
# mode, cmd.exe on Windows and sh on macOS and Linux, rather than baking
# in Unix-only syntax like set -euo pipefail the way some alternative
# command servers do. That is precisely why this book standardizes on it:
# the same tool call behaves correctly whether sandbox/ sits under
# ~/projects on macOS or under C:\CodeForgePod on Windows.
COMMAND_SERVER_COMMAND = "npx"
COMMAND_SERVER_PACKAGE = "mcp-server-commands"


def build_filesystem_server_params(workspace: Path) -> StdioServerParameters:
    """Build the launch parameters for the official Filesystem server,
    jailed to workspace at launch time.

    Refactor note: through Chapter 10 this function computed its own
    hardcoded SANDBOX_PATH. Chapter 11 makes the workspace a caller
    argument instead, sourced from codeforge.yaml's new workspace field,
    because the same jailing boundary now has to be shared with the
    Command Execution server below and re-validated per call by
    core/safety.py. Nothing about the server launch itself changes,
    only where the path comes from.
    """
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    return StdioServerParameters(
        command=FILESYSTEM_SERVER_COMMAND,
        args=["-y", FILESYSTEM_SERVER_PACKAGE, str(workspace)],
        env=None,
    )


def build_command_server_params(workspace: Path) -> StdioServerParameters:
    """Build the launch parameters for the Command Execution server.

    Unlike the Filesystem server, mcp-server-commands has no notion of a
    jail directory at launch time; run_process happily accepts a cwd
    argument pointing anywhere on disk. That is exactly why every call
    to run_process is intercepted and validated by
    core.safety.validate_tool_arguments before it ever reaches this
    server, rather than trusted to the server's own launch arguments the
    way the Filesystem server's jail is.
    """
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    return StdioServerParameters(
        command=COMMAND_SERVER_COMMAND,
        args=["-y", COMMAND_SERVER_PACKAGE],
        env=None,
    )


class MCPConnectionError(RuntimeError):
    """Raised when an MCP server cannot be reached or fails to start."""


async def _open_session(
    stack: AsyncExitStack, server_params: StdioServerParameters, server_label: str
) -> ClientSession:
    try:
        read, write = await stack.enter_async_context(stdio_client(server_params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return session
    except FileNotFoundError as exc:
        raise MCPConnectionError(
            f"Could not launch the {server_label} MCP server because the npx "
            f"command was not found. Confirm Node.js is installed and on "
            f"your PATH, then retry."
        ) from exc


async def open_filesystem_session(
    stack: AsyncExitStack, workspace: Path
) -> ClientSession:
    """Launch the Filesystem MCP server and return an initialized session."""
    return await _open_session(
        stack, build_filesystem_server_params(workspace), "Filesystem"
    )


async def open_command_session(stack: AsyncExitStack, workspace: Path) -> ClientSession:
    """Launch the Command Execution MCP server and return an initialized
    session. workspace is accepted here for symmetry with
    open_filesystem_session and so a future server swap never has to
    change this function's signature, even though this particular server
    does not take a jail path at launch time.
    """
    return await _open_session(
        stack, build_command_server_params(workspace), "Command Execution"
    )


@dataclass
class MCPServers:
    """Both live sessions this book's agent needs from Chapter 11 onward,
    bundled together so callers stop threading two separate session
    variables through every function signature.
    """

    filesystem: ClientSession
    command: ClientSession


async def open_all_sessions(stack: AsyncExitStack, workspace: Path) -> MCPServers:
    """Launch the Filesystem and Command Execution servers on one shared
    AsyncExitStack, so closing that single stack tears down both
    subprocesses cleanly, in reverse order, with no risk of one zombie
    Node.js process surviving the other's cleanup.
    """
    filesystem = await open_filesystem_session(stack, workspace)
    command = await open_command_session(stack, workspace)
    return MCPServers(filesystem=filesystem, command=command)


async def _smoke_test() -> None:
    config = load_config()
    async with AsyncExitStack() as stack:
        servers = await open_all_sessions(stack, config.workspace)

        filesystem_tools = await servers.filesystem.list_tools()
        print(f"Filesystem server, jailed to {config.workspace}:")
        for tool in filesystem_tools.tools:
            print(f"  {tool.name}: {tool.description}")

        command_tools = await servers.command.list_tools()
        print("Command Execution server:")
        for tool in command_tools.tools:
            print(f"  {tool.name}: {tool.description}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())
