# Deep Research Agent

A sophisticated multi-agent research system built with LangGraph that performs iterative, in-depth research on complex topics.

## Features

- **Multi-Agent Architecture**: Coordinated agents for scoping, research, and synthesis
- **LangGraph Workflows**: Structured research processes with state management
- **Iterative Research**: Deep investigation with multiple rounds of refinement
- **Context Management**: Intelligent knowledge artifact storage and sharing
- **Parallel Execution**: Multiple research agents working simultaneously
- **Citation Tracking**: Comprehensive source verification and references

## Architecture

```
Orchestrator → Scoping Agent → Supervisor Agent → Research Agents → Synthesis Agent
                     ↓               ↓                ↓               ↓
               User Clarification  Task Planning  Web Search     Report Generation
               Research Brief     Agent Dispatch  Document       Quality Control
                                 Coordination     Analysis
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd deep-research-agent
```

2. Install dependencies:
```bash
pip install -e .
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

## Usage

### Command Line Interface

```bash
# Basic research
deep-research "What are the latest developments in quantum computing?"

# With specific configuration
deep-research "Climate change impacts on agriculture" --max-iterations 10 --output-format json
```

### Python API

```python
from deep_research_agent import DeepResearchAgent

agent = DeepResearchAgent()
result = await agent.research("Your research question here")
print(result.final_report)
```

## Configuration

The system can be configured via environment variables or YAML configuration files. See `.env.example` for available options.

## Development

### Running Tests

```bash
pytest tests/
```

### Development Setup

```bash
pip install -e ".[dev]"
```

## License

MIT License