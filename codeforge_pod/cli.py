""" 
Language: Python 3.15.2
Key Libraries: typer, mcp
Purpose: Entry point for the codeforge CLI. Defines the Typer app
            object and every top-level command, including status, which 
            now opens a real MCP connection instead of a placeholder.
"""
import asyncio
from contextlib import AsyncExitStack

import typer

from codeforge_pod.core.config import (
    CONFIG_PATH,
    DEFAULT_MODELS,
    CodeForgeConfig,
    save_config,
)

from codeforge_pod.core.mcp_client import open_filesystem_session, MCPConnectionError

app = typer.Typer(
    name = "codeforge",
    help = "CodeForge Pod: your headless AI dev team, one command away.",
)

@app.callback()
def main() -> None:
    # This callback has no body of its own. Its only job is to force
    # Typer to keep treating this app as a group of named subcommands,
    # even while hello is the only command registered below.
    pass
    

@app.command()
def hello() -> None:
    typer.echo("Hello from CodeForge Pod. Your CLI skeleton is alive.")

@app.command()
def init() -> None:
    """Configure a workspace directory, an LLM provider, and safety defaults."""
    typer.echo("Initializing a new CodeForge Pod workspace. This is where your project will live.")
    provider = typer.prompt("Enter the LLM provider (gemini, openai, ollama)",
                            default="gemini",
                            )
    if provider not in DEFAULT_MODELS:
        typer.echo(f"Error: Unsupported provider '{provider}'. Supported providers are: {', '.join(DEFAULT_MODELS.keys())}.")
        raise typer.Exit(code=1)
    model = typer.prompt("Model", default=DEFAULT_MODELS[provider])
    save_config(CodeForgeConfig(provider=provider, model=model))
    
    typer.echo(f"Workspace initialized with provider '{provider}' and model '{model}'. Configuration saved to {CONFIG_PATH}.")
    typer.echo("You can now run tasks in this workspace using the 'codeforge run <task>' command.")
    
@app.command()
def run(task: str) -> None:
    """Run a task in the CodeForge Pod workspace."""
    typer.echo(f"Running task: {task}")
    

    
@app.command()
def history() -> None:
    """Show the history of tasks run in the CodeForge Pod workspace."""
    typer.echo("Showing the history of tasks run in the CodeForge Pod workspace.")
    
async def _discover_filesystem_tools() -> list[dict[str, str]]:
    """Discover tools exposed by the FileSystem MCP server."""
    async with AsyncExitStack() as stack:
        session = await open_filesystem_session(stack)
        response = await session.list_tools()
        return [
            {"name": tool.name, "description": tool.description or ""}
            for tool in response.tools
        ]
       
@app.command()
def status() -> None:
    """Check the status of the CodeForge Pod workspace."""
    typer.echo("Checking the status of the CodeForge Pod workspace.")
    try:
        tools = asyncio.run(_discover_filesystem_tools())
    except MCPConnectionError as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(code=1)
    typer.echo(f"Discovered {len(tools)} tools from the FileSystem MCP server:")
    for tool in tools:
        typer.echo(f"- {tool['name']}: {tool['description']}")
    
if __name__ == "__main__":
    app()