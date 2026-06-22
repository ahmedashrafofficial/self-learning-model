"""
CLI Entrypoint — simple Typer app for testing the infrastructure and running the agent.
"""

from __future__ import annotations

import typer
from rich.console import Console

from packages.event_store import EventStore
from packages.retrieval.redis_client import RedisClient
from packages.retrieval.qdrant_client import QdrantClient
from packages.graph.neo4j_client import Neo4jClient
from packages.model_runtime.ollama_adapter import OllamaAdapter


app = typer.Typer(help="Self-Learning Model CLI")
console = Console()


@app.command()
def health():
    """Check connections to all core backend services."""
    console.print("[bold cyan]Checking SLM Backend Services...[/bold cyan]")
    
    # Check Redis
    try:
        redis_ok = RedisClient().ping()
        console.print(f"Redis: {'[green]OK[/green]' if redis_ok else '[red]FAILED[/red]'}")
    except Exception as e:
        console.print(f"Redis: [red]ERROR ({e})[/red]")

    # Check Qdrant
    try:
        qdrant_ok = QdrantClient().ping()
        console.print(f"Qdrant: {'[green]OK[/green]' if qdrant_ok else '[red]FAILED[/red]'}")
    except Exception as e:
        console.print(f"Qdrant: [red]ERROR ({e})[/red]")

    # Check Neo4j
    try:
        neo4j_ok = Neo4jClient().ping()
        console.print(f"Neo4j: {'[green]OK[/green]' if neo4j_ok else '[red]FAILED[/red]'}")
    except Exception as e:
        console.print(f"Neo4j: [red]ERROR ({e})[/red]")

    # Check Ollama
    try:
        ollama_ok = OllamaAdapter().ping()
        console.print(f"Ollama: {'[green]OK[/green]' if ollama_ok else '[red]FAILED[/red]'}")
    except Exception as e:
        console.print(f"Ollama: [red]ERROR ({e})[/red]")

    # Check Event Store
    try:
        EventStore()
        console.print("Event Store: [green]OK[/green]")
    except Exception as e:
        console.print(f"Event Store: [red]ERROR ({e})[/red]")


@app.command()
def setup():
    """Initialize databases and setup constraints."""
    console.print("[bold cyan]Setting up SLM Infrastructure...[/bold cyan]")
    
    # 1. Neo4j Constraints
    try:
        neo4j = Neo4jClient()
        neo4j.setup_constraints()
        console.print("[green]✓[/green] Neo4j constraints created.")
    except Exception as e:
        console.print(f"[red]✗ Neo4j setup failed: {e}[/red]")

    # 2. Qdrant Collections
    try:
        QdrantClient()
        console.print("[green]✓[/green] Qdrant collections verified.")
    except Exception as e:
        console.print(f"[red]✗ Qdrant setup failed: {e}[/red]")

    console.print("\nSetup complete. Run 'python -m apps.cli health' to verify.")


@app.command()
def task(goal: str, max_steps: int = 10, project_path: str = "."):
    """Run a coding task using the full Orchestrator and Tool loop."""
    console.print(f"[bold cyan]Task Goal:[/bold cyan] {goal}")
    
    from packages.controller.orchestrator import Orchestrator
    from packages.controller.tool_executor import ToolExecutor
    from packages.verifier.rules_engine import Verifier
    from packages.retrieval.artifact_store import ArtifactStore
    from pathlib import Path
    
    # Initialize all necessary components
    event_store = EventStore()
    ollama = OllamaAdapter()
    artifact_store = ArtifactStore()
    
    # Optional dependencies (fail mostly gracefully if not running locally yet)
    try:
        qdrant = QdrantClient()
        neo4j = Neo4jClient()
    except Exception as e:
        console.print(f"[bold yellow]Warning: Graph or Semantic DB offline: {e}[/bold yellow]")
        qdrant = None
        neo4j = None

    verifier = Verifier(project_root=Path(project_path).resolve())
    
    tool_executor = ToolExecutor(
        artifact_store=artifact_store,
        qdrant_client=qdrant,      # type: ignore
        neo4j_client=neo4j,        # type: ignore
        verifier=verifier,
        workspace_root=Path(project_path).resolve(),
    )
    
    orchestrator = Orchestrator(
        event_store=event_store,
        ollama=ollama,
        tool_executor=tool_executor,
    )
    
    console.print("[dim]Starting session...[/dim]")
    session = orchestrator.start_session("cli_project")
    console.print(f"[green]Session ID: {session.session_id}[/green]")
    
    console.print("[dim]Executing task RLM loop...[/dim]")
    final_output = orchestrator.execute_task(session.session_id, goal=goal, max_steps=max_steps)
    
    console.print("\n[bold green]Final Output:[/bold green]")
    console.print(final_output)


if __name__ == "__main__":
    app()
