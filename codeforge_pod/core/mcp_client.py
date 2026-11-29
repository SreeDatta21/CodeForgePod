"""
Language: Python 3.15.2
Key Libraries: asyncio, mcp
Purpose: Manage the asyncio connection to the local FileSystem MCP server,
        launching it as a subprocess and exposing the tools it discovers to the
        rest of CodeForgePod.
"""

import asyncio
from pathlib import Path

from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

class MCPConnectionError(RuntimeError):
    """ Raised when the FileSystem MCP server cannot be launched or connected to. """
    
async def open_filesystem_session(stack: AsyncExitStack) -> ClientSession:
    """
    Launch the FileSystem MCP server and return an initialized session.
    
    The caller supplies the AsyncExitStack, rather than this function creating its own, so a caller that needs several MCP servers opens at once
    
    """
    
    server_params = build_filesystem_server_params()
    
    try:
        read, write = await stack.enter_async_context(stdio_client(server_params))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return session
    except FileNotFoundError as e:
        raise MCPConnectionError(
            "The FileSystem MCP server could not be launched. "
            "Make sure Node.js is installed and available in your PATH."
        ) from e

#The FileSystem MCP server ships as a Node.js package on npm. npx -y
# fetches and runs it on demand, so nothing extra needs to be installed.
#globally before this module can launch it.

FILESYSTEM_SERVER_COMMAND = "npx"
FILESYSTEM_SERVER_PACKAGE = "@modelcontextprotocol/server-filesystem"

SANDBOX_PATH = Path(__file__).resolve().parent.parent.parent / "sandbox"

def build_filesystem_server_params() -> StdioServerParameters:
    """
    Build the command to launch the FileSystem MCP server as a subprocess.
    Returns:
        A list of strings representing the command and its arguments.
    """
    SANDBOX_PATH.mkdir(parents=True, exist_ok=True)
    
    return StdioServerParameters(
        command=FILESYSTEM_SERVER_COMMAND, args = ["-y", FILESYSTEM_SERVER_PACKAGE,
        str(SANDBOX_PATH)], env=None,
    )
    
async def _smoke_test() -> None:
    async with AsyncExitStack() as stack:
        session = await open_filesystem_session(stack)
        response = await session.list_tools()
        for tool in response.tools:
            print(f"Discovered tool: {tool.name} - {tool.description}")
        print("Successfully connected to the FileSystem MCP server.", session is not None)
        
if __name__ == "__main__":
    asyncio.run(_smoke_test())