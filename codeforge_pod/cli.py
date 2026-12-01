"""
Language: Python 3.14.6
Key Libraries: typer, mcp
Purpose: Entry point for the codeforge CLI. Defines the Typer app object
    and every top-level command. codeforge run now drives the real
    request-call-respond agent loop from core/agent_loop.py instead of
    printing a stub message.
"""

import asyncio
from contextlib import AsyncExitStack

import typer

from codeforge_pod.core.agent_loop import AgentLoopError, run_agent_loop
from codeforge_pod.core.config import (
    CONFIG_PATH,
    DEFAULT_MODELS,
    CodeForgeConfig,
    save_config,
)
from codeforge_pod.core.mcp_client import (
    MCPConnectionError,
    open_filesystem_session,
)
from codeforge_pod.core.providers import ProviderError

app = typer.Typer(
    name="codeforge",
    help="CodeForge Pod: your headless AI dev team, one command away.",
)


@app.callback()
def main() -> None:
    """CodeForge Pod: your headless AI dev team, one command away."""
    # This callback has no body of its own. Its only job is to force
    # Typer to keep treating this app as a group of named subcommands.


@app.command()
def hello() -> None:
    """Print a friendly greeting to confirm the CLI is wired up correctly."""
    typer.echo("Hello from CodeForge Pod. Your CLI skeleton is alive.")


@app.command()
def init() -> None:
    """Configure a workspace directory, an LLM provider, and safety defaults."""
    typer.echo("Configure CodeForge Pod's LLM provider.")
    provider = typer.prompt(
        "Provider (gemini, openai, ollama)",
        default="gemini",
    )
    if provider not in DEFAULT_MODELS:
        typer.echo(
            f"Unknown provider {provider!r}. Choose gemini, openai, or ollama.",
            err=True,
        )
        raise typer.Exit(code=1)

    model = typer.prompt("Model", default=DEFAULT_MODELS[provider])
    save_config(CodeForgeConfig(provider=provider, model=model))

    typer.echo(f"Wrote {CONFIG_PATH.name} with provider={provider!r}, model={model!r}.")
    typer.echo(
        "Workspace and safety defaults are not part of this file yet. "
        "Chapter 11 extends codeforge init to configure those once the "
        "Command Execution MCP server and the dry-run and diff-preview "
        "safety layer exist."
    )


@app.command()
def run(task: str) -> None:
    """Submit a plain-English task to your first real working agent."""
    typer.echo(f"Starting CodeForge Pod on: {task!r}")
    try:
        result = asyncio.run(run_agent_loop(task))
    except MCPConnectionError as exc:
        typer.echo(f"Could not reach the Filesystem MCP server: {exc}", err=True)
        raise typer.Exit(code=1)
    except ProviderError as exc:
        typer.echo(f"The LLM provider rejected the request: {exc}", err=True)
        raise typer.Exit(code=1)
    except AgentLoopError as exc:
        typer.echo(f"Agent loop stopped early: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"\n{result.final_text}")
    typer.echo(f"\n(completed using {result.tool_call_count} tool call(s))")


async def _discover_filesystem_tools() -> list[dict[str, str]]:
    """Open one MCP session, list its tools, and return plain dicts."""
    async with AsyncExitStack() as stack:
        session = await open_filesystem_session(stack)
        response = await session.list_tools()
        return [
            {"name": tool.name, "description": tool.description or ""}
            for tool in response.tools
        ]


@app.command()
def status() -> None:
    """Report the live state of the current or most recent run."""
    typer.echo("Connecting to the Filesystem MCP server...")
    try:
        tools = asyncio.run(_discover_filesystem_tools())
    except MCPConnectionError as exc:
        typer.echo(f"Connection failed: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Connected. The Filesystem server exposes {len(tools)} tools:")
    for tool in tools:
        typer.echo(f" - {tool['name']}: {tool['description']}")


@app.command()
def history() -> None:
    """List the ten most recent runs from persistent history."""
    typer.echo("codeforge history is not implemented yet. This arrives in Chapter 12.")


if __name__ == "__main__":
    app()
