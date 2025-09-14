"""
Main entry point for the deep research agent.

This module provides a simple interface to run the deep research workflow
either programmatically or from the command line.
"""

import asyncio
import json
import os
from typing import Dict, Any, Optional

from deep_research_agent.core.workflow import DeepResearchWorkflow


class DeepResearchAgent:
    """
    Main interface for the deep research agent system.
    
    This class provides a simple API for conducting comprehensive research
    using the multi-agent workflow system.
    """
    
    def __init__(
        self,
        api_keys: Optional[Dict[str, str]] = None,
        model_config: Optional[Dict[str, str]] = None,
        research_config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the deep research agent.
        
        Args:
            api_keys: API keys for external services
            model_config: Model configuration overrides
            research_config: Research process configuration
        """
        # Load API keys from environment if not provided
        if api_keys is None:
            api_keys = self._load_api_keys_from_env()
        
        # Default model configuration with master model fallback
        if model_config is None:
            master_model = os.getenv("MASTER_MODEL", "openai:gpt-4.1-mini-2025-04-14")
            model_config = {
                "scoping": os.getenv("SCOPING_MODEL", master_model),
                "supervisor": os.getenv("SUPERVISOR_MODEL", master_model),
                "synthesis": os.getenv("SYNTHESIS_MODEL", master_model),
                "researcher": os.getenv("RESEARCHER_MODEL", master_model)
            }
        
        # Default research configuration
        if research_config is None:
            research_config = {
                "max_concurrent_researchers": int(os.getenv("MAX_CONCURRENT_RESEARCHERS", "3")),
                "max_research_iterations": int(os.getenv("MAX_RESEARCH_ITERATIONS", "6")),
                "research_timeout_minutes": int(os.getenv("RESEARCH_TIMEOUT_MINUTES", "10"))
            }
        
        # Initialize workflow
        self.workflow = DeepResearchWorkflow(
            api_keys=api_keys,
            model_config=model_config,
            research_config=research_config
        )
        
        self.api_keys = api_keys
        self.model_config = model_config
        self.research_config = research_config
    
    def _load_api_keys_from_env(self) -> Dict[str, str]:
        """Load API keys from environment variables."""
        api_keys = {}
        
        # Load common API keys
        if openai_key := os.getenv("OPENAI_API_KEY"):
            api_keys["openai"] = openai_key
        
        if anthropic_key := os.getenv("ANTHROPIC_API_KEY"):
            api_keys["anthropic"] = anthropic_key
            
        if tavily_key := os.getenv("TAVILY_API_KEY"):
            api_keys["tavily"] = tavily_key
        
        return api_keys
    
    async def research(
        self,
        query: str,
        output_format: str = "markdown"
    ) -> Dict[str, Any]:
        """
        Conduct comprehensive research on a query.
        
        Args:
            query: The research question or topic
            output_format: Output format ("markdown", "json", "text")
            
        Returns:
            Dictionary with research results and final report
        """
        # Run the research workflow
        result = await self.workflow.run_research(query)
        
        # Format output based on requested format
        if output_format == "json":
            return result
        elif output_format == "text":
            return {
                "query": query,
                "report": result.get("final_report", "No report generated"),
                "success": result.get("success", False)
            }
        else:  # markdown (default)
            return self._format_markdown_result(result)
    
    def _format_markdown_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Format result as markdown with metadata."""
        if not result.get("success", False):
            return {
                "query": result.get("user_query", "Unknown"),
                "report": f"# Research Failed\n\nError: {result.get('error', 'Unknown error')}",
                "success": False
            }
        
        # Create markdown report with metadata
        markdown_parts = [
            f"# Research Report: {result['user_query']}",
            "",
            result.get("final_report", "No report content available"),
            "",
            "---",
            "",
            "## Research Metadata",
            f"- **Session ID**: {result.get('session_id', 'Unknown')}",
            f"- **Research Phase**: {result.get('research_phase', 'Unknown')}",
            f"- **Total Iterations**: {result.get('total_iterations', 0)}",
            f"- **Research Notes**: {len(result.get('research_notes', []))} entries",
            f"- **Citations**: {len(result.get('citations', []))} sources",
            f"- **Created**: {result.get('created_at', 'Unknown')}",
            f"- **Completed**: {result.get('completed_at', 'Unknown')}",
            ""
        ]
        
        # Add context store summary if available
        if context_summary := result.get("context_store_summary"):
            markdown_parts.extend([
                "## Knowledge Artifacts",
                context_summary,
                ""
            ])
        
        return {
            "query": result["user_query"],
            "report": "\n".join(markdown_parts),
            "metadata": result,
            "success": True
        }
    
    def get_status(self) -> Dict[str, Any]:
        """Get the current status of the research agent."""
        return {
            "agent_ready": True,
            "workflow_status": self.workflow.get_workflow_status(),
            "api_keys_configured": list(self.api_keys.keys()),
            "model_config": self.model_config,
            "research_config": self.research_config
        }


# Command line interface
async def main():
    """Main CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Deep Research Agent")
    parser.add_argument("query", help="Research query or topic")
    parser.add_argument(
        "--output", 
        choices=["markdown", "json", "text"], 
        default="markdown",
        help="Output format"
    )
    parser.add_argument(
        "--output-file", 
        help="Save output to file instead of printing"
    )
    parser.add_argument(
        "--max-concurrent", 
        type=int, 
        default=3,
        help="Maximum concurrent researchers"
    )
    
    args = parser.parse_args()
    
    # Initialize agent
    research_config = {
        "max_concurrent_researchers": args.max_concurrent
    }
    
    agent = DeepResearchAgent(research_config=research_config)
    
    # Conduct research
    print(f"Starting research on: {args.query}")
    print("This may take several minutes...")
    
    try:
        result = await agent.research(args.query, args.output)
        
        if args.output == "json":
            output_content = json.dumps(result, indent=2)
        else:
            output_content = result.get("report", "No report generated")
        
        # Save to file or print
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                f.write(output_content)
            print(f"Research report saved to: {args.output_file}")
        else:
            print("\n" + "="*80)
            print("RESEARCH REPORT")
            print("="*80)
            print(output_content)
            print("="*80)
        
        if result.get("success", False):
            print(f"\nResearch completed successfully!")
            if metadata := result.get("metadata"):
                print(f"Session ID: {metadata.get('session_id', 'Unknown')}")
                print(f"Total iterations: {metadata.get('total_iterations', 0)}")
        else:
            print(f"\nResearch failed: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    # Run the CLI
    exit_code = asyncio.run(main())
    exit(exit_code)