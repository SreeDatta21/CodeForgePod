import typer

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
    
if __name__ == "__main__":
    app()