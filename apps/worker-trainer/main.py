"""
Trainer Worker entrypoint.
Runs in the background, executing the Continuous Self-Improvement loop:
1. Crawl internet for new knowledge
2. Synthesize challenges (Challenger)
3. Solve challenges (Solver)
4. Convert logs to SFT and DPO datasets
5. Run unsloth loop (mocked for MVP)
"""

import typer
from rich.console import Console
from packages.dataset_builder.crawler import KnowledgeCrawler

app = typer.Typer(help="Background Trainer Worker")
console = Console()

@app.command()
def run_curriculum(url: str):
    """Crawl a URL and generate a synthetic trace set."""
    console.print(f"[bold cyan]Crawling {url}...[/bold cyan]")
    
    import asyncio
    crawler = KnowledgeCrawler()
    
    try:
        # Run crawler async
        result = asyncio.run(crawler.crawl_url(url))
        console.print(f"[green]Crawled! Saved to {result['file']}[/green]")
        
        # In full system, we parse this markdown, feed it to CurriculumGenerator,
        # then orchestrator, then preference builder.
        console.print("[dim]Simulating synthetic challenge generation...[/dim]")
        # ... logic here ...
        
    except ImportError:
        console.print("[red]crawl4ai not installed. Skipping crawl.[/red]")
        
@app.command()
def build_datasets():
    """Convert all existing event logs into JSONL SFT datasets."""
    from packages.dataset_builder.converter import TraceConverter
    from packages.dataset_builder.preference import PreferenceBuilder
    from packages.event_store import EventStore
    
    console.print("[dim]Building datasets...[/dim]")
    events = EventStore()
    
    conv = TraceConverter(events)
    # Grab all sessions in a real setup, here we just do a mock demo
    sessions = set([e.session_id for e in events.read_all()])
    
    if not sessions:
        console.print("[yellow]No sessions found in event store.[/yellow]")
        return
        
    for sess in sessions:
        out = f"data/datasets/sft_{sess}.jsonl"
        records = conv.convert_session_to_sft(sess, output_path=out)
        console.print(f"Built SFT dataset with {len(records)} traces: {out}")
        
    pref = PreferenceBuilder(events)
    pref.build_preference_pairs("data/datasets/dpo_pairs.jsonl")
    console.print("Built Preference pairs: data/datasets/dpo_pairs.jsonl")

@app.command()
def train_lora(dataset_path: str, adapter_name: str):
    """Run LoRA Fine-Tuning on a dataset."""
    from packages.model_runtime.trainer import Trainer
    from packages.model_runtime.adapter_registry import AdapterRegistry
    
    console.print(f"[bold cyan]Starting LoRA training for {adapter_name}...[/bold cyan]")
    trainer = Trainer()
    output_path = trainer.train_sft(dataset_path, adapter_name)
    
    console.print("[dim]Registering newly trained adapter...[/dim]")
    registry = AdapterRegistry()
    adapter = registry.register_adapter(name=adapter_name, base_model=trainer.base_model, path=output_path)
    
    console.print(f"[green]Training complete! Adapter {adapter.adapter_id} saved to {output_path}[/green]")

@app.command()
def test_time_training(task_id: str):
    """Run TTT on a specific highly-confident task execution."""
    from packages.model_runtime.test_time_training import ContinuousImprover
    from packages.model_runtime.trainer import Trainer
    from packages.model_runtime.adapter_registry import AdapterRegistry
    from packages.event_store import EventStore
    
    improver = ContinuousImprover(
        event_store=EventStore(),
        registry=AdapterRegistry(),
        trainer=Trainer()
    )
    
    # Mock a high-confidence verification result
    mock_score = {"score": 1.0, "lint_pass": True, "tests_pass": True}
    
    console.print(f"[bold cyan]Running Test-Time Training for Task {task_id}...[/bold cyan]")
    improver.run_test_time_training(task_id, mock_score)
    
    console.print("[dim]Evaluating new candidate adapter against regression baseline...[/dim]")
    # The adapter id was generated dynamically, we can just grab latest eval
    latest_eval = list(improver.registry.adapters.keys())[-1]
    
    promoted = improver.evaluate_and_promote(latest_eval)
    
    if promoted:
        console.print(f"[bold green]TTT Adapter {latest_eval} PROMOTED to active![/bold green]")
    else:
        console.print(f"[bold red]TTT Adapter {latest_eval} REJECTED due to eval regression.[/bold red]")

if __name__ == "__main__":
    app()
