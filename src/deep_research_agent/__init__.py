"""
Deep Research Agent - AI-powered comprehensive research tool.

This package provides a sophisticated multi-agent research system that can
conduct thorough investigations on complex topics using LangGraph workflows.
"""

__version__ = "0.1.0"
__author__ = "Deep Research Team"
__email__ = "research@example.com"

# Core imports
from deep_research_agent.__main__ import DeepResearchAgent
from deep_research_agent.core.workflow import DeepResearchWorkflow
from deep_research_agent.core.state import (
    ResearchState,
    AgentState,
    ContextStore,
    ResearchPhase,
    AgentType,
    TaskStatus
)

# Agent imports
from deep_research_agent.agents.scoping import ScopingAgent
from deep_research_agent.agents.researcher import ResearchAgent
from deep_research_agent.agents.supervisor import SupervisorAgent
from deep_research_agent.agents.synthesis import SynthesisAgent

# Configuration
from deep_research_agent.utils.config import (
    DeepResearchConfig,
    ConfigManager,
    load_config
)

# Version info
version_info = tuple(map(int, __version__.split('.')))

# Package metadata
__all__ = [
    # Main classes
    "DeepResearchAgent",
    "DeepResearchWorkflow",
    
    # State management
    "ResearchState",
    "AgentState", 
    "ContextStore",
    "ResearchPhase",
    "AgentType",
    "TaskStatus",
    
    # Individual agents
    "ScopingAgent",
    "ResearchAgent", 
    "SupervisorAgent",
    "SynthesisAgent",
    
    # Configuration
    "DeepResearchConfig",
    "ConfigManager",
    "load_config",
    
    # Version info
    "__version__",
    "version_info"
]

# Package description
__doc__ = """
Deep Research Agent provides a comprehensive AI-powered research system that:

1. **Clarifies Research Scope**: Understands user requirements and generates research briefs
2. **Coordinates Research**: Manages multiple research agents working in parallel  
3. **Conducts Research**: Performs web searches, analyzes documents, and gathers information
4. **Synthesizes Results**: Creates comprehensive, well-structured final reports

Key Features:
- Multi-agent architecture with specialized roles
- LangGraph workflow orchestration  
- Parallel research execution
- Context-aware knowledge management
- Comprehensive citation tracking
- Configurable research parameters
- Multiple output formats (Markdown, JSON, Text)

Quick Start:
```python
from deep_research_agent import DeepResearchAgent

# Initialize the agent
agent = DeepResearchAgent()

# Conduct research
result = await agent.research("What are the latest developments in quantum computing?")
print(result["report"])
```

Command Line Usage:
```bash
deep-research "Your research question here" --output-format markdown
```

For more information, visit: https://github.com/example/deep-research-agent
"""