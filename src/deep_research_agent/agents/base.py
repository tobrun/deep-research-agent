"""
Base agent framework providing common functionality for all research agents.

This module defines the abstract base agent class and common utilities
used across all specialized agents in the research system.
"""

import asyncio
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional, Any, Callable, Union

from langchain.chat_models import init_chat_model
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import BaseTool
from loguru import logger

from deep_research_agent.core.state import (
    AgentState,
    AgentType,
    TaskStatus,
    ContextStore,
    ContextArtifact
)


class BaseAgent(ABC):
    """
    Abstract base class for all research agents.
    
    Provides common functionality including model management, tool handling,
    context access, and state management.
    """
    
    def __init__(
        self,
        agent_type: AgentType,
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        context_store: Optional[ContextStore] = None,
        max_iterations: int = 10,
        tools: Optional[List[BaseTool]] = None,
        **kwargs
    ):
        self.agent_id = f"{agent_type.value}_{uuid.uuid4().hex[:8]}"
        self.agent_type = agent_type
        self.model_name = model_name
        self.max_iterations = max_iterations
        self.context_store = context_store or ContextStore()
        
        # Initialize model
        self.model = init_chat_model(model=model_name, **kwargs)
        
        # Tools setup
        self.tools = tools or []
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        if self.tools:
            self.model_with_tools = self.model.bind_tools(self.tools)
        else:
            self.model_with_tools = self.model
        
        # Initialize state
        self.state = self._initialize_state()
        
        logger.info(f"Initialized {self.agent_type.value} agent: {self.agent_id}")
    
    def _initialize_state(self) -> AgentState:
        """Initialize the agent's state."""
        return AgentState(
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            messages=[],
            context_refs=[],
            task_id=None,
            status=TaskStatus.PENDING,
            iterations=0,
            max_iterations=self.max_iterations,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat()
        )
    
    @abstractmethod
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input and return results.
        
        This is the main entry point for agent processing and must be
        implemented by all concrete agent classes.
        """
        pass
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent type."""
        pass
    
    async def invoke_model(
        self,
        messages: List[BaseMessage],
        use_tools: bool = True
    ) -> BaseMessage:
        """Invoke the language model with messages."""
        try:
            model = self.model_with_tools if (use_tools and self.tools) else self.model
            
            # Add system message if not present
            if not messages or not isinstance(messages[0], SystemMessage):
                system_prompt = self.get_system_prompt()
                messages = [SystemMessage(content=system_prompt)] + messages
            
            response = await model.ainvoke(messages)
            self._update_iterations()
            
            logger.debug(f"Model invoked by {self.agent_id}: {len(messages)} messages")
            return response
            
        except Exception as e:
            logger.error(f"Model invocation failed for {self.agent_id}: {e}")
            raise
    
    async def execute_tool_calls(self, tool_calls: List[Dict]) -> List[BaseMessage]:
        """Execute tool calls and return tool messages."""
        from langchain_core.messages import ToolMessage
        
        if not tool_calls:
            return []
        
        tool_messages = []
        
        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call["id"]
            
            try:
                if tool_name not in self.tools_by_name:
                    raise ValueError(f"Unknown tool: {tool_name}")
                
                tool = self.tools_by_name[tool_name]
                result = await tool.ainvoke(tool_args) if hasattr(tool, 'ainvoke') else tool.invoke(tool_args)
                
                tool_message = ToolMessage(
                    content=str(result),
                    name=tool_name,
                    tool_call_id=tool_id
                )
                tool_messages.append(tool_message)
                
                logger.debug(f"Tool {tool_name} executed by {self.agent_id}")
                
            except Exception as e:
                error_message = f"Tool {tool_name} failed: {str(e)}"
                logger.error(f"{self.agent_id}: {error_message}")
                
                tool_message = ToolMessage(
                    content=error_message,
                    name=tool_name,
                    tool_call_id=tool_id
                )
                tool_messages.append(tool_message)
        
        return tool_messages
    
    def store_context_artifact(
        self,
        artifact_type: str,
        title: str,
        content: str,
        source: str = "agent_processing",
        relevance_score: float = 1.0,
        tags: Optional[List[str]] = None
    ) -> str:
        """Store a knowledge artifact in the context store."""
        return self.context_store.store_artifact(
            artifact_type=artifact_type,
            title=title,
            content=content,
            source=source,
            created_by=self.agent_id,
            relevance_score=relevance_score,
            tags=tags or []
        )
    
    def get_relevant_context(
        self,
        context_refs: Optional[List[str]] = None,
        query: Optional[str] = None,
        limit: int = 5
    ) -> List[ContextArtifact]:
        """Get relevant context artifacts for this agent."""
        if context_refs:
            return self.context_store.get_context_for_agent(
                agent_id=self.agent_id,
                context_refs=context_refs,
                limit=limit
            )
        elif query:
            return self.context_store.search_artifacts(
                query=query,
                limit=limit
            )
        else:
            return self.context_store.search_artifacts(limit=limit)
    
    def format_context_for_prompt(
        self,
        context_artifacts: List[ContextArtifact]
    ) -> str:
        """Format context artifacts for inclusion in prompts."""
        if not context_artifacts:
            return "No relevant context available."
        
        context_lines = ["=== RELEVANT CONTEXT ==="]
        
        for artifact in context_artifacts:
            context_lines.extend([
                f"\n**{artifact.title}** ({artifact.artifact_type})",
                f"Source: {artifact.source}",
                f"Relevance: {artifact.relevance_score:.2f}",
                f"Content: {artifact.content[:500]}{'...' if len(artifact.content) > 500 else ''}",
                f"Tags: {', '.join(artifact.tags) if artifact.tags else 'None'}",
                "---"
            ])
        
        return "\n".join(context_lines)
    
    def update_state(self, **updates) -> None:
        """Update the agent's state."""
        for key, value in updates.items():
            if key in self.state:
                self.state[key] = value
        
        self.state["updated_at"] = datetime.now().isoformat()
    
    def _update_iterations(self) -> None:
        """Update iteration count and check limits."""
        self.state["iterations"] += 1
        
        if self.state["iterations"] >= self.max_iterations:
            logger.warning(f"{self.agent_id} reached max iterations: {self.max_iterations}")
    
    def should_continue(self) -> bool:
        """Check if the agent should continue processing."""
        return (
            self.state["status"] in [TaskStatus.PENDING, TaskStatus.IN_PROGRESS] and
            self.state["iterations"] < self.max_iterations
        )
    
    def set_status(self, status: TaskStatus) -> None:
        """Set the agent's status."""
        self.update_state(status=status)
        logger.info(f"{self.agent_id} status changed to {status.value}")
    
    def get_state_summary(self) -> Dict[str, Any]:
        """Get a summary of the agent's current state."""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type.value,
            "status": self.state["status"].value,
            "iterations": self.state["iterations"],
            "max_iterations": self.max_iterations,
            "message_count": len(self.state["messages"]),
            "context_refs": len(self.state["context_refs"]),
            "created_at": self.state["created_at"],
            "updated_at": self.state["updated_at"]
        }


class AgentCoordinator:
    """
    Coordinator for managing multiple agents and their interactions.
    
    Inspired by the orchestrator's task management pattern.
    """
    
    def __init__(self, context_store: Optional[ContextStore] = None):
        self.context_store = context_store or ContextStore()
        self.agents: Dict[str, BaseAgent] = {}
        self.active_tasks: Dict[str, Dict[str, Any]] = {}
        self.completed_tasks: Dict[str, Dict[str, Any]] = {}
        
    def register_agent(self, agent: BaseAgent) -> None:
        """Register an agent with the coordinator."""
        self.agents[agent.agent_id] = agent
        logger.info(f"Registered agent: {agent.agent_id} ({agent.agent_type.value})")
    
    def get_agent(self, agent_id: str) -> Optional[BaseAgent]:
        """Get an agent by ID."""
        return self.agents.get(agent_id)
    
    def get_agents_by_type(self, agent_type: AgentType) -> List[BaseAgent]:
        """Get all agents of a specific type."""
        return [
            agent for agent in self.agents.values()
            if agent.agent_type == agent_type
        ]
    
    async def dispatch_task(
        self,
        agent_id: str,
        task_data: Dict[str, Any],
        task_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Dispatch a task to a specific agent."""
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not found")
        
        task_id = task_id or f"task_{uuid.uuid4().hex[:8]}"
        agent = self.agents[agent_id]
        
        # Update agent's task info
        agent.update_state(task_id=task_id, status=TaskStatus.IN_PROGRESS)
        
        # Track task
        self.active_tasks[task_id] = {
            "task_id": task_id,
            "agent_id": agent_id,
            "agent_type": agent.agent_type.value,
            "task_data": task_data,
            "started_at": datetime.now().isoformat(),
            "status": TaskStatus.IN_PROGRESS.value
        }
        
        try:
            # Execute task
            result = await agent.process(task_data)
            
            # Mark as completed
            agent.set_status(TaskStatus.COMPLETED)
            self.completed_tasks[task_id] = self.active_tasks.pop(task_id)
            self.completed_tasks[task_id].update({
                "status": TaskStatus.COMPLETED.value,
                "completed_at": datetime.now().isoformat(),
                "result": result
            })
            
            logger.info(f"Task {task_id} completed by {agent_id}")
            return result
            
        except Exception as e:
            # Mark as failed
            agent.set_status(TaskStatus.FAILED)
            self.completed_tasks[task_id] = self.active_tasks.pop(task_id)
            self.completed_tasks[task_id].update({
                "status": TaskStatus.FAILED.value,
                "completed_at": datetime.now().isoformat(),
                "error": str(e)
            })
            
            logger.error(f"Task {task_id} failed for {agent_id}: {e}")
            raise
    
    async def dispatch_parallel_tasks(
        self,
        tasks: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Dispatch multiple tasks in parallel."""
        coroutines = []
        
        for task in tasks:
            agent_id = task["agent_id"]
            task_data = task["task_data"]
            task_id = task.get("task_id")
            
            coroutines.append(
                self.dispatch_task(agent_id, task_data, task_id)
            )
        
        results = await asyncio.gather(*coroutines, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "task_index": i,
                    "error": str(result),
                    "success": False
                })
            else:
                processed_results.append({
                    "task_index": i,
                    "result": result,
                    "success": True
                })
        
        return processed_results
    
    def get_task_summary(self) -> Dict[str, Any]:
        """Get a summary of all tasks."""
        return {
            "active_tasks": len(self.active_tasks),
            "completed_tasks": len(self.completed_tasks),
            "total_agents": len(self.agents),
            "agents_by_type": {
                agent_type.value: len(self.get_agents_by_type(agent_type))
                for agent_type in AgentType
            },
            "context_artifacts": len(self.context_store.artifacts)
        }