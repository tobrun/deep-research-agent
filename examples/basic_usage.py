"""
Basic usage examples for the Deep Research Agent.

This file demonstrates how to use the deep research system for various
research scenarios.
"""

import asyncio
import os
from deep_research_agent import DeepResearchAgent, load_config


async def basic_research_example():
    """Basic example of conducting research with the agent."""
    print("=== Basic Research Example ===")
    
    # Initialize the agent with default configuration
    agent = DeepResearchAgent()
    
    # Check agent status
    status = agent.get_status()
    if not status["agent_ready"]:
        print("❌ Agent not ready. Please check your API keys and configuration.")
        return
    
    print("✅ Agent initialized successfully")
    print(f"📋 API Keys configured: {', '.join(status['api_keys_configured'])}")
    
    # Conduct research
    query = "What are the latest developments in renewable energy storage technologies?"
    print(f"\n🔍 Starting research on: {query}")
    print("⏳ This may take several minutes...")
    
    try:
        result = await agent.research(query, output_format="markdown")
        
        if result.get("success", False):
            print("✅ Research completed successfully!")
            print(f"📊 Session ID: {result['metadata']['session_id']}")
            print(f"⚡ Total iterations: {result['metadata']['total_iterations']}")
            print(f"📝 Research notes: {len(result['metadata']['research_notes'])}")
            print(f"🔗 Citations: {len(result['metadata']['citations'])}")
            
            # Display first 500 characters of the report
            report = result["report"]
            print(f"\n📄 Report preview (first 500 chars):")
            print("=" * 60)
            print(report[:500] + "..." if len(report) > 500 else report)
            print("=" * 60)
            
            # Save full report to file
            with open("research_report.md", "w", encoding="utf-8") as f:
                f.write(report)
            print("💾 Full report saved to: research_report.md")
            
        else:
            print(f"❌ Research failed: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"💥 Error during research: {e}")


async def configured_research_example():
    """Example using custom configuration."""
    print("\n=== Configured Research Example ===")
    
    # Custom configuration
    api_keys = {
        "openai": os.getenv("OPENAI_API_KEY", ""),
        "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
        "tavily": os.getenv("TAVILY_API_KEY", "")
    }
    
    model_config = {
        "scoping": "anthropic:claude-sonnet-4-20250514",
        "supervisor": "anthropic:claude-sonnet-4-20250514", 
        "synthesis": "openai:gpt-4.1"
    }
    
    research_config = {
        "max_concurrent_researchers": 2,  # Reduced for cost control
        "max_research_iterations": 4,
        "research_timeout_minutes": 8
    }
    
    # Initialize agent with custom config
    agent = DeepResearchAgent(
        api_keys=api_keys,
        model_config=model_config,
        research_config=research_config
    )
    
    # Conduct focused research
    query = "Impact of artificial intelligence on healthcare diagnostics"
    print(f"🔍 Researching: {query}")
    
    try:
        result = await agent.research(query, output_format="json")
        
        if result.get("success", False):
            print("✅ Research completed")
            
            # Extract key metrics
            metadata = result.get("metadata", {})
            print(f"📊 Research metrics:")
            print(f"   • Session: {metadata.get('session_id', 'Unknown')}")
            print(f"   • Iterations: {metadata.get('total_iterations', 0)}")
            print(f"   • Phase: {metadata.get('research_phase', 'Unknown')}")
            print(f"   • Notes: {len(metadata.get('research_notes', []))}")
            
            # Save JSON result
            import json
            with open("research_result.json", "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            print("💾 JSON result saved to: research_result.json")
            
        else:
            print(f"❌ Research failed: {result.get('error', 'Unknown error')}")
            
    except Exception as e:
        print(f"💥 Error: {e}")


async def config_file_example():
    """Example using configuration file."""
    print("\n=== Configuration File Example ===")
    
    try:
        # Load configuration from file
        config_file = "configs/default_config.yaml"
        config = load_config(config_file)
        
        print(f"📁 Loaded configuration from: {config_file}")
        print(f"🤖 Models configured: {len(config.models.to_dict())}")
        print(f"⚙️  Research settings: {config.research.max_concurrent_researchers} concurrent researchers")
        
        # Create agent with loaded config
        agent = DeepResearchAgent(
            api_keys=config.api_keys,
            model_config=config.models.to_dict(),
            research_config=config.research.to_dict()
        )
        
        # Quick research example
        query = "Benefits and risks of autonomous vehicles"
        print(f"🔍 Quick research: {query}")
        
        result = await agent.research(query, output_format="text")
        
        if result.get("success", False):
            print("✅ Quick research completed")
            report_length = len(result.get("report", ""))
            print(f"📄 Report length: {report_length:,} characters")
        else:
            print(f"❌ Quick research failed: {result.get('error', 'Unknown error')}")
            
    except FileNotFoundError:
        print("⚠️  Configuration file not found. Using default settings.")
        print("💡 You can create a config file using: deep-research configure")
    except Exception as e:
        print(f"💥 Configuration error: {e}")


async def multi_query_example():
    """Example of running multiple research queries."""
    print("\n=== Multi-Query Example ===")
    
    agent = DeepResearchAgent()
    
    queries = [
        "Future of quantum computing",
        "Climate change adaptation strategies", 
        "Advances in gene therapy"
    ]
    
    print(f"🔄 Running {len(queries)} research queries...")
    
    results = []
    for i, query in enumerate(queries, 1):
        print(f"\n📋 Query {i}/{len(queries)}: {query}")
        
        try:
            result = await agent.research(query, output_format="markdown")
            results.append({
                "query": query,
                "success": result.get("success", False),
                "report_length": len(result.get("report", "")),
                "session_id": result.get("metadata", {}).get("session_id", "Unknown")
            })
            
            if result.get("success", False):
                print(f"✅ Completed - {len(result.get('report', '')):,} characters")
            else:
                print(f"❌ Failed - {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"💥 Error: {e}")
            results.append({
                "query": query,
                "success": False,
                "error": str(e)
            })
    
    # Summary
    print(f"\n📊 Multi-query summary:")
    successful = sum(1 for r in results if r.get("success", False))
    print(f"   • Successful: {successful}/{len(queries)}")
    print(f"   • Total reports generated: {successful}")
    
    for result in results:
        status = "✅" if result.get("success", False) else "❌"
        query_short = result["query"][:50] + "..." if len(result["query"]) > 50 else result["query"]
        print(f"   {status} {query_short}")


def status_check_example():
    """Example of checking system status."""
    print("\n=== Status Check Example ===")
    
    try:
        agent = DeepResearchAgent()
        status = agent.get_status()
        
        print("🔍 Deep Research Agent Status:")
        print(f"   • Agent Ready: {'✅' if status['agent_ready'] else '❌'}")
        
        workflow_status = status.get("workflow_status", {})
        agents = workflow_status.get("agents_initialized", {})
        print(f"   • Agents Initialized:")
        for agent_name, initialized in agents.items():
            symbol = "✅" if initialized else "❌"
            print(f"     - {agent_name.title()}: {symbol}")
        
        print(f"   • Context Store: {workflow_status.get('context_store_artifacts', 0)} artifacts")
        
        api_keys = status.get("api_keys_configured", [])
        print(f"   • API Keys: {', '.join(api_keys) if api_keys else 'None configured'}")
        
        model_config = status.get("model_config", {})
        if model_config:
            print(f"   • Models Configured: {len(model_config)}")
            for model_type, model_name in model_config.items():
                print(f"     - {model_type}: {model_name}")
                
        research_config = status.get("research_config", {})
        if research_config:
            print(f"   • Research Config:")
            print(f"     - Max concurrent: {research_config.get('max_concurrent_researchers', 'Unknown')}")
            print(f"     - Max iterations: {research_config.get('max_research_iterations', 'Unknown')}")
        
    except Exception as e:
        print(f"💥 Status check failed: {e}")


async def main():
    """Run all examples."""
    print("🚀 Deep Research Agent Examples")
    print("=" * 50)
    
    # Check if we have any API keys configured
    has_api_keys = any([
        os.getenv("OPENAI_API_KEY"),
        os.getenv("ANTHROPIC_API_KEY"), 
        os.getenv("TAVILY_API_KEY")
    ])
    
    if not has_api_keys:
        print("⚠️  No API keys found in environment variables.")
        print("💡 Please set at least OPENAI_API_KEY and ANTHROPIC_API_KEY to run examples.")
        print("💡 You can also use: deep-research configure")
        print("\nRunning status check example only...")
        status_check_example()
        return
    
    # Run examples
    try:
        status_check_example()
        await basic_research_example()
        await configured_research_example()
        await config_file_example()
        # await multi_query_example()  # Commented out to avoid long runtime
        
        print("\n🎉 Examples completed!")
        print("💡 Try running: deep-research \"Your research question\" for command-line usage")
        
    except KeyboardInterrupt:
        print("\n⏹️  Examples interrupted by user")
    except Exception as e:
        print(f"\n💥 Examples failed: {e}")


if __name__ == "__main__":
    asyncio.run(main())