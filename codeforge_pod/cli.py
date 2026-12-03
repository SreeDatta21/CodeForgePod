import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from codeforge_pod.core.agent_loop import AgentLoopError, run_agent_loop
from codeforge_pod.core.config import (
    CONFIG_PATH,
    DEFAULT_MODELS,
    DEFAULT_WORKSPACE,
    CodeForgeConfig,
    SafetyConfig,
    save_config,
)
from codeforge_pod.core.history import get_run_detail, list_recent_runs
from codeforge_pod.core.mcp_client import MCPConnectionError, open_all_sessions
from codeforge_pod.core.providers import ProviderError

app = typer.Typer(
    name="codeforge",
    help="CodeForge Pod: your headless AI dev team, one command away.",
)
console = Console()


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
    typer.echo("Configure CodeForge Pod.")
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

    workspace_input = typer.prompt(
        "Workspace directory (the only folder CodeForge Pod may touch)",
        default=str(DEFAULT_WORKSPACE),
    )
    workspace = Path(workspace_input).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    dry_run_default = typer.confirm(
        "Enable dry-run by default for every run?", default=True
    )
    diff_preview_default = typer.confirm(
        "Require diff-preview confirmation before every file write?",
        default=True,
    )

    save_config(
        CodeForgeConfig(
            provider=provider,
            model=model,
            workspace=workspace,
            safety=SafetyConfig(
                dry_run_default=dry_run_default,
                diff_preview_default=diff_preview_default,
            ),
        )
    )

    typer.echo(f"Wrote {CONFIG_PATH.name}:")
    typer.echo(f"  provider   = {provider!r}")
    typer.echo(f"  model      = {model!r}")
    typer.echo(f"  workspace  = {workspace}")
    typer.echo(f"  dry_run    = {dry_run_default}")
    typer.echo(f"  diff_preview = {diff_preview_default}")


@app.command()
def run(
    task: str,
    dry_run: bool | None = typer.Option(
        None,
        "--dry-run/--no-dry-run",
        help="Preview every write and command without touching disk. "
        "Defaults to codeforge.yaml's safety.dry_run_default.",
    ),
    yes: bool | None = typer.Option(
        None,
        "--yes/--no-yes",
        help="Skip the interactive diff-preview confirmation before every write."
        "Defaults to codeforge.yaml's safety.diff_preview_default (inverted).",
    ),
) -> None:
    """Submit a plain-English task to the agent."""
    typer.echo(f"Starting CodeForge Pod on: {task!r}")

    def on_output(message: str) -> None:
        typer.echo(message)

    def confirm(message: str) -> bool:
        return typer.confirm(message, default=False)

    try:
        result = asyncio.run(
            run_agent_loop(
                task,
                dry_run=dry_run,
                auto_yes=yes,
                on_output=on_output,
                confirm=confirm,
            )
        )
    except MCPConnectionError as exc:
        typer.echo(f"Could not reach an MCP server: {exc}", err=True)
        raise typer.Exit(code=1)
    except ProviderError as exc:
        typer.echo(f"The LLM provider rejected the request: {exc}", err=True)
        raise typer.Exit(code=1)
    except AgentLoopError as exc:
        typer.echo(f"Agent loop stopped early: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"\n{result.final_text}")
    typer.echo(
        f"\n(completed using {result.tool_call_count} tool call(s), "
        f"recorded as run {result.run_id}. Run codeforge history "
        f"{result.run_id} to read it back any time.)"
    )


async def _discover_all_tools() -> tuple[
    Path, list[dict[str, str]], list[dict[str, str]]
]:
    """Open both MCP sessions, list their tools, and return plain dicts."""
    from codeforge_pod.core.config import load_config

    config = load_config()
    async with AsyncExitStack() as stack:
        servers = await open_all_sessions(stack, config.workspace)

        filesystem_response = await servers.filesystem.list_tools()
        command_response = await servers.command.list_tools()

        def to_dicts(tools) -> list[dict[str, str]]:
            return [
                {"name": tool.name, "description": tool.description or ""}
                for tool in tools
            ]

        return (
            config.workspace,
            to_dicts(filesystem_response.tools),
            to_dicts(command_response.tools),
        )


@app.command()
def status() -> None:
    """Report the live state of both connected MCP servers."""
    typer.echo("Connecting to the Filesystem and Command Execution MCP servers...")
    try:
        workspace, filesystem_tools, command_tools = asyncio.run(_discover_all_tools())
    except MCPConnectionError as exc:
        typer.echo(f"Connection failed: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Workspace: {workspace}")
    typer.echo(f"Filesystem server exposes {len(filesystem_tools)} tools:")
    for tool in filesystem_tools:
        typer.echo(f" - {tool['name']}: {tool['description']}")

    typer.echo(f"Command Execution server exposes {len(command_tools)} tools:")
    for tool in command_tools:
        typer.echo(f" - {tool['name']}: {tool['description']}")


@app.command()
def history(
    run_id: Optional[int] = typer.Argument(
        None,
        help="Show the full stage-by-stage transcript for one specific "
        "run id. Omit this argument to list the ten most recent runs "
        "instead.",
    ),
) -> None:
    """List the ten most recent runs, or show one run's full transcript."""
    if run_id is None:
        runs = list_recent_runs(limit=10)
        if not runs:
            typer.echo(
                'No runs recorded yet. Run codeforge run "<task>" first, '
                "then come back here."
            )
            return

        table = Table(title="Recent CodeForge Pod runs")
        table.add_column("ID", justify="right")
        table.add_column("Status")
        table.add_column("Provider / Model")
        table.add_column("Prompt")
        table.add_column("Started at (UTC)")
        for entry in runs:
            prompt_preview = (
                entry.prompt if len(entry.prompt) <= 60 else entry.prompt[:57] + "..."
            )
            table.add_row(
                str(entry.id),
                entry.status,
                f"{entry.provider}/{entry.model}",
                prompt_preview,
                entry.started_at,
            )
        console.print(table)
        return

    detail = get_run_detail(run_id)
    if detail is None:
        typer.echo(f"No run found with id {run_id}.", err=True)
        raise typer.Exit(code=1)

    run_summary, log_lines = detail
    console.print(f"[bold]Run {run_summary.id}[/bold]: {run_summary.prompt!r}")
    console.print(
        f"Provider: {run_summary.provider}/{run_summary.model}  "
        f"Status: {run_summary.status}"
    )
    console.print(
        f"Started: {run_summary.started_at}   "
        f"Finished: {run_summary.finished_at or '(still in progress)'}"
    )

    transcript_table = Table(title=f"Transcript for run {run_summary.id}")
    transcript_table.add_column("Step")
    transcript_table.add_column("Message")
    transcript_table.add_column("Timestamp (UTC)")
    for line in log_lines:
        message_preview = (
            line.message if len(line.message) <= 200 else line.message[:197] + "..."
        )
        transcript_table.add_row(line.step, message_preview, line.timestamp)
    console.print(transcript_table)


if __name__ == "__main__":
    app()
