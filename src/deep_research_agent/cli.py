"""
Command line interface for the deep research agent.

This module provides command-line tools for running research and managing
the deep research system.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich.markdown import Markdown

from deep_research_agent import DeepResearchAgent


console = Console()


@click.group()
@click.version_option()
def cli():
    """Deep Research Agent - AI-powered comprehensive research tool."""
    pass


@cli.command()
@click.argument("query", required=True)
@click.option(
    "--output-format", 
    type=click.Choice(["markdown", "json", "text"]), 
    default="markdown",
    help="Output format for the research report"
)
@click.option(
    "--output-file", 
    type=click.Path(),
    help="Save output to file instead of displaying"
)
@click.option(
    "--max-concurrent", 
    type=int, 
    default=3,
    help="Maximum number of concurrent research agents"
)
@click.option(
    "--max-iterations", 
    type=int, 
    default=6,
    help="Maximum research iterations per agent"
)
@click.option(
    "--config-file",
    type=click.Path(exists=True),
    help="Path to configuration file"
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    help="Enable verbose output"
)
def research(
    query: str,
    output_format: str,
    output_file: Optional[str],
    max_concurrent: int,
    max_iterations: int,
    config_file: Optional[str],
    verbose: bool
):
    """Conduct comprehensive research on a QUERY."""
    
    # Load configuration
    config = _load_config(config_file) if config_file else {}
    
    # Merge CLI options with config
    research_config = {
        "max_concurrent_researchers": max_concurrent,
        "max_research_iterations": max_iterations,
        **config.get("research", {})
    }
    
    model_config = config.get("models", {})
    api_keys = config.get("api_keys", {})
    
    try:
        # Initialize agent
        if verbose:
            console.print("[blue]Initializing Deep Research Agent...[/blue]")
        
        agent = DeepResearchAgent(
            api_keys=api_keys,
            model_config=model_config,
            research_config=research_config
        )
        
        # Check status
        status = agent.get_status()
        if not status["agent_ready"]:
            console.print("[red]Agent initialization failed![/red]")
            return
        
        if verbose:
            console.print("[green]Agent initialized successfully[/green]")
            console.print(f"API Keys configured: {', '.join(status['api_keys_configured'])}")
        
        # Conduct research with progress indication
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Conducting comprehensive research...", total=None)
            
            result = asyncio.run(agent.research(query, output_format))
        
        # Handle results
        if result.get("success", False):
            _display_results(result, output_format, output_file, verbose)
        else:
            console.print(Panel(
                f"[red]Research failed:[/red] {result.get('error', 'Unknown error')}",
                title="Error",
                border_style="red"
            ))
            
    except KeyboardInterrupt:
        console.print("\n[yellow]Research interrupted by user[/yellow]")
    except Exception as e:
        console.print(f"[red]Unexpected error:[/red] {e}")
        if verbose:
            import traceback
            console.print(traceback.format_exc())


@cli.command()
@click.option(
    "--config-file",
    type=click.Path(),
    help="Path to save configuration file"
)
def configure(config_file: Optional[str]):
    """Configure the Deep Research Agent."""
    
    config_path = Path(config_file) if config_file else Path.home() / ".deep_research_config.json"
    
    console.print(Panel(
        "Deep Research Agent Configuration",
        title="Setup",
        border_style="blue"
    ))
    
    # Collect API keys
    api_keys = {}
    
    console.print("\n[bold]API Keys Configuration[/bold]")
    console.print("Enter your API keys (press Enter to skip):")
    
    openai_key = click.prompt("OpenAI API Key", default="", show_default=False)
    if openai_key:
        api_keys["openai"] = openai_key
    
    anthropic_key = click.prompt("Anthropic API Key", default="", show_default=False)
    if anthropic_key:
        api_keys["anthropic"] = anthropic_key
    
    tavily_key = click.prompt("Tavily API Key", default="", show_default=False)
    if tavily_key:
        api_keys["tavily"] = tavily_key
    
    # Collect model preferences
    console.print("\n[bold]Model Configuration[/bold]")
    
    models = {}
    if click.confirm("Configure custom models?", default=False):
        models["scoping"] = click.prompt(
            "Scoping Agent Model",
            default="openai:gpt-4.1-mini-2025-04-14"
        )
        models["supervisor"] = click.prompt(
            "Supervisor Agent Model",
            default="openai:gpt-4.1-mini-2025-04-14"
        )
        models["synthesis"] = click.prompt(
            "Synthesis Agent Model",
            default="openai:gpt-4.1-mini-2025-04-14"
        )
    
    # Collect research preferences
    console.print("\n[bold]Research Configuration[/bold]")
    
    research = {}
    if click.confirm("Configure research parameters?", default=False):
        research["max_concurrent_researchers"] = click.prompt(
            "Max Concurrent Researchers", 
            type=int, 
            default=3
        )
        research["max_research_iterations"] = click.prompt(
            "Max Research Iterations", 
            type=int, 
            default=6
        )
    
    # Save configuration
    config = {
        "api_keys": api_keys,
        "models": models,
        "research": research
    }
    
    try:
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        console.print(f"\n[green]Configuration saved to: {config_path}[/green]")
        
    except Exception as e:
        console.print(f"[red]Failed to save configuration:[/red] {e}")


@cli.command()
def status():
    """Check the status of the Deep Research Agent."""
    try:
        agent = DeepResearchAgent()
        status = agent.get_status()
        
        console.print(Panel(
            _format_status(status),
            title="Deep Research Agent Status",
            border_style="green" if status["agent_ready"] else "red"
        ))
        
    except Exception as e:
        console.print(f"[red]Status check failed:[/red] {e}")


def _load_config(config_file: str) -> dict:
    """Load configuration from file."""
    try:
        with open(config_file, 'r') as f:
            return json.load(f)
    except Exception as e:
        console.print(f"[yellow]Warning: Could not load config file:[/yellow] {e}")
        return {}


def _display_results(
    result: dict, 
    output_format: str, 
    output_file: Optional[str], 
    verbose: bool
):
    """Display or save research results."""
    
    if output_format == "json":
        content = json.dumps(result, indent=2)
    else:
        content = result.get("report", "No report generated")
    
    # Save to file
    if output_file:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(content)
            console.print(f"[green]Research report saved to:[/green] {output_file}")
            return
        except Exception as e:
            console.print(f"[red]Failed to save file:[/red] {e}")
            return
    
    # Display results
    if output_format == "markdown":
        console.print(Markdown(content))
    else:
        console.print(content)
    
    # Show metadata if verbose
    if verbose and "metadata" in result:
        metadata = result["metadata"]
        console.print("\n" + "="*50)
        console.print("[bold]Research Metadata[/bold]")
        console.print(f"Session ID: {metadata.get('session_id', 'Unknown')}")
        console.print(f"Total Iterations: {metadata.get('total_iterations', 0)}")
        console.print(f"Research Notes: {len(metadata.get('research_notes', []))}")
        console.print(f"Citations: {len(metadata.get('citations', []))}")


def _format_status(status: dict) -> str:
    """Format status information for display."""
    lines = []
    
    if status["agent_ready"]:
        lines.append("[green]✓ Agent Ready[/green]")
    else:
        lines.append("[red]✗ Agent Not Ready[/red]")
    
    workflow_status = status.get("workflow_status", {})
    
    lines.append("\n[bold]Workflow Status:[/bold]")
    agents = workflow_status.get("agents_initialized", {})
    for agent_name, initialized in agents.items():
        symbol = "✓" if initialized else "✗"
        color = "green" if initialized else "red"
        lines.append(f"[{color}]{symbol} {agent_name.title()} Agent[/{color}]")
    
    lines.append(f"\n[bold]Context Store:[/bold] {workflow_status.get('context_store_artifacts', 0)} artifacts")
    
    api_keys = status.get("api_keys_configured", [])
    if api_keys:
        lines.append(f"\n[bold]API Keys:[/bold] {', '.join(api_keys)}")
    else:
        lines.append("\n[yellow]No API keys configured[/yellow]")
    
    return "\n".join(lines)


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()