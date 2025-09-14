"""
Research supervisor responsible for coordinating multiple research agents.

This agent manages the overall research strategy by breaking down research briefs
into specific tasks and coordinating multiple research agents working in parallel.
"""

import asyncio
from typing import Dict, List, Any, Optional, Union
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from loguru import logger

from deep_research_agent.agents.base import BaseAgent, AgentCoordinator
from deep_research_agent.agents.researcher import ResearchAgent
from deep_research_agent.core.state import (
    AgentType,
    TaskStatus,
    ResearchTask,
    SupervisorState
)
from deep_research_agent.utils.prompts import (
    get_system_prompt_for_agent,
    create_research_prompt
)
from deep_research_agent.utils.tools import ThinkTool


# ===== SUPERVISOR TOOLS =====

class ConductResearchInput(BaseModel):
    """Input schema for ConductResearch tool."""
    topic: str = Field(description="Specific research topic or subtopic to investigate")
    priority: int = Field(default=5, description="Priority level (1-10)")
    estimated_iterations: int = Field(default=4, description="Estimated research iterations needed")
    context_refs: List[str] = Field(default=[], description="Context artifact references")


class ConductResearchTool(BaseTool):
    """Tool for dispatching research agents to investigate specific topics."""

    name: str = "ConductResearch"
    description: str = (
        "Dispatch a research agent to investigate a specific topic or subtopic. "
        "Use this to break down the research brief into focused investigations."
    )
    args_schema: type[BaseModel] = ConductResearchInput
    supervisor: Any = Field(default=None, exclude=True)

    def __init__(self, supervisor_agent, **data):
        super().__init__(supervisor=supervisor_agent, **data)
    
    def _run(
        self,
        topic: str,
        priority: int = 5,
        estimated_iterations: int = 4,
        context_refs: List[str] = None
    ) -> str:
        """Dispatch research task synchronously."""
        return asyncio.run(self._arun(topic, priority, estimated_iterations, context_refs))
    
    async def _arun(
        self,
        topic: str,
        priority: int = 5,
        estimated_iterations: int = 4,
        context_refs: List[str] = None
    ) -> str:
        """Dispatch research task asynchronously."""
        return await self.supervisor._dispatch_research_task(
            topic, priority, estimated_iterations, context_refs or []
        )


class ResearchCompleteInput(BaseModel):
    """Input schema for ResearchComplete tool."""
    reason: str = Field(description="Reason why research is considered complete")


class ResearchCompleteTool(BaseTool):
    """Tool for signaling that research is complete."""

    name: str = "ResearchComplete"
    description: str = (
        "Signal that the research is complete and sufficient information has been gathered. "
        "Use this when you have comprehensive findings that address the research brief."
    )
    args_schema: type[BaseModel] = ResearchCompleteInput
    supervisor: Any = Field(default=None, exclude=True)

    def __init__(self, supervisor_agent, **data):
        super().__init__(supervisor=supervisor_agent, **data)
    
    def _run(self, reason: str) -> str:
        """Mark research as complete."""
        return self.supervisor._mark_research_complete(reason)
    
    async def _arun(self, reason: str) -> str:
        """Mark research as complete asynchronously."""
        return self._run(reason)


# ===== SUPERVISOR AGENT =====

class SupervisorAgent(BaseAgent):
    """
    Agent responsible for coordinating multiple research agents.
    
    This agent:
    1. Analyzes research briefs and breaks them into subtasks
    2. Dispatches research agents to work on specific topics
    3. Coordinates parallel research execution
    4. Synthesizes findings from multiple research streams
    5. Decides when research is complete
    """
    
    def __init__(
        self,
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        max_concurrent_researchers: int = 3,
        api_keys: Optional[Dict[str, str]] = None,
        **kwargs
    ):
        # Create supervisor-specific tools
        think_tool = ThinkTool()
        conduct_research_tool = ConductResearchTool(self)
        research_complete_tool = ResearchCompleteTool(self)
        
        tools = [think_tool, conduct_research_tool, research_complete_tool]
        
        super().__init__(
            agent_type=AgentType.SUPERVISOR,
            model_name=model_name,
            max_iterations=10,  # Supervisor may need multiple rounds
            tools=tools,
            **kwargs
        )
        
        self.max_concurrent_researchers = max_concurrent_researchers
        self.api_keys = api_keys or {}
        
        # Coordinator for managing research agents
        self.coordinator = AgentCoordinator(self.context_store)
        
        # Supervisor-specific state
        self.supervisor_state = {
            "research_brief": "",
            "active_tasks": {},
            "completed_tasks": {},
            "research_notes": [],
            "research_complete": False,
            "completion_reason": ""
        }
        
        # Pool of research agents
        self.research_agents: List[ResearchAgent] = []
        self._initialize_research_agents()
        
        logger.info(f"Initialized supervisor agent: {self.agent_id} with {max_concurrent_researchers} max concurrent researchers")
    
    def _initialize_research_agents(self):
        """Initialize a pool of research agents."""
        for i in range(self.max_concurrent_researchers):
            research_agent = ResearchAgent(
                api_keys=self.api_keys,
                context_store=self.context_store
            )
            self.research_agents.append(research_agent)
            self.coordinator.register_agent(research_agent)
            
        logger.info(f"Initialized {len(self.research_agents)} research agents")
    
    def get_system_prompt(self) -> str:
        """Get the system prompt for the supervisor agent."""
        return get_system_prompt_for_agent(
            "supervisor",
            max_concurrent_researchers=self.max_concurrent_researchers,
            research_brief=self.supervisor_state.get("research_brief", "")
        )
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Coordinate research based on a research brief.
        
        Args:
            input_data: Dictionary containing:
                - research_brief: Detailed research brief to coordinate
                - max_iterations: Optional iteration limit override
                
        Returns:
            Dictionary with coordinated research results
        """
        self.set_status(self.state["status"].IN_PROGRESS)
        
        try:
            research_brief = input_data.get("research_brief", "")
            if not research_brief:
                raise ValueError("Research brief is required")
            
            self.supervisor_state["research_brief"] = research_brief
            
            # Conduct supervised research
            coordination_result = await self._coordinate_research(research_brief)
            
            self.set_status(self.state["status"].COMPLETED)
            
            logger.info(f"Supervisor agent {self.agent_id} completed coordination")
            return coordination_result
            
        except Exception as e:
            logger.error(f"Supervisor agent {self.agent_id} failed: {e}")
            self.set_status(self.state["status"].FAILED)
            raise
    
    async def _coordinate_research(self, research_brief: str) -> Dict[str, Any]:
        """
        Coordinate research activities based on the research brief.
        
        Args:
            research_brief: The research brief to coordinate
            
        Returns:
            Dictionary with coordination results and findings
        """
        logger.info(f"Starting research coordination for: {research_brief[:100]}...")
        
        # Initialize conversation with research brief
        messages = [
            HumanMessage(content=f"Research Brief:\n{research_brief}")
        ]
        
        # Coordinate research through iterative supervision
        iteration_count = 0
        while self.should_continue() and not self.supervisor_state["research_complete"]:
            iteration_count += 1
            logger.debug(f"Supervision iteration {iteration_count} for {self.agent_id}")
            
            # Get supervisor decision
            planning_prompt = create_research_prompt(
                "supervisor_planning",
                research_brief=research_brief,
                completed_tasks=len(self.supervisor_state["completed_tasks"]),
                active_tasks=len(self.supervisor_state["active_tasks"]),
                notes_count=len(self.supervisor_state["research_notes"]),
                current_notes=self._format_current_notes()
            )
            
            messages.append(HumanMessage(content=planning_prompt))
            
            # Get model response (with tool access)
            response = await self.invoke_model(messages, use_tools=True)
            messages.append(response)
            
            # Execute any tool calls
            if hasattr(response, 'tool_calls') and response.tool_calls:
                tool_messages = await self.execute_tool_calls(response.tool_calls)
                messages.extend(tool_messages)
                
                # Update research notes from completed tasks
                await self._update_research_notes()
        
        # Collect all research findings
        all_findings = await self._collect_all_findings()
        
        # Store final coordination artifact
        artifact_id = self.store_context_artifact(
            artifact_type="coordination_result",
            title="Supervised Research Coordination",
            content=self._create_coordination_summary(all_findings),
            tags=["supervision", "coordination", "complete"]
        )
        
        return {
            "research_brief": research_brief,
            "coordination_complete": True,
            "iterations_used": iteration_count,
            "tasks_completed": len(self.supervisor_state["completed_tasks"]),
            "research_notes": self.supervisor_state["research_notes"],
            "all_findings": all_findings,
            "completion_reason": self.supervisor_state["completion_reason"],
            "artifact_id": artifact_id
        }
    
    async def _dispatch_research_task(
        self,
        topic: str,
        priority: int,
        estimated_iterations: int,
        context_refs: List[str]
    ) -> str:
        """
        Dispatch a research task to an available research agent.
        
        Args:
            topic: Research topic
            priority: Task priority
            estimated_iterations: Estimated iterations needed
            context_refs: Context artifact references
            
        Returns:
            Result message about task dispatch
        """
        # Check if we're at capacity
        if len(self.supervisor_state["active_tasks"]) >= self.max_concurrent_researchers:
            return f"Cannot dispatch research on '{topic}' - at maximum capacity ({self.max_concurrent_researchers} concurrent researchers)"
        
        # Find an available research agent
        available_agent = None
        for agent in self.research_agents:
            if agent.state["status"] not in [TaskStatus.IN_PROGRESS]:
                available_agent = agent
                break
        
        if not available_agent:
            return f"No available research agents for '{topic}'"
        
        # Create research task
        task_data = {
            "research_topic": topic,
            "context_refs": context_refs,
            "max_iterations": estimated_iterations
        }
        
        # Dispatch task asynchronously (don't wait for completion)
        task_future = asyncio.create_task(
            self.coordinator.dispatch_task(
                available_agent.agent_id,
                task_data
            )
        )
        
        # Track active task
        task_id = f"research_task_{len(self.supervisor_state['active_tasks']) + 1}"
        self.supervisor_state["active_tasks"][task_id] = {
            "topic": topic,
            "priority": priority,
            "agent_id": available_agent.agent_id,
            "task_future": task_future,
            "started_at": datetime.now().isoformat()
        }
        
        logger.info(f"Dispatched research task: {topic} to agent {available_agent.agent_id}")
        return f"Dispatched research on '{topic}' to agent {available_agent.agent_id}. Priority: {priority}"
    
    def _mark_research_complete(self, reason: str) -> str:
        """Mark research as complete with a reason."""
        self.supervisor_state["research_complete"] = True
        self.supervisor_state["completion_reason"] = reason
        
        logger.info(f"Research marked complete by supervisor: {reason}")
        return f"Research marked as complete. Reason: {reason}"
    
    async def _update_research_notes(self):
        """Update research notes by collecting completed task results."""
        # Check for completed tasks
        completed_task_ids = []
        
        for task_id, task_info in self.supervisor_state["active_tasks"].items():
            task_future = task_info["task_future"]
            
            if task_future.done():
                try:
                    result = await task_future
                    
                    # Extract key findings from research result
                    if isinstance(result, dict) and "compressed_research" in result:
                        note = f"Research on '{task_info['topic']}': {result['compressed_research']}"
                        self.supervisor_state["research_notes"].append(note)
                    
                    # Move to completed tasks
                    self.supervisor_state["completed_tasks"][task_id] = {
                        **task_info,
                        "completed_at": datetime.now().isoformat(),
                        "result": result
                    }
                    completed_task_ids.append(task_id)
                    
                    logger.info(f"Task {task_id} completed: {task_info['topic']}")
                    
                except Exception as e:
                    logger.error(f"Task {task_id} failed: {e}")
                    # Still move to completed but mark as failed
                    self.supervisor_state["completed_tasks"][task_id] = {
                        **task_info,
                        "completed_at": datetime.now().isoformat(),
                        "error": str(e)
                    }
                    completed_task_ids.append(task_id)
        
        # Remove completed tasks from active list
        for task_id in completed_task_ids:
            del self.supervisor_state["active_tasks"][task_id]
    
    def _format_current_notes(self) -> str:
        """Format current research notes for prompts."""
        if not self.supervisor_state["research_notes"]:
            return "No research notes collected yet."
        
        formatted_notes = ["Current Research Notes:"]
        for i, note in enumerate(self.supervisor_state["research_notes"], 1):
            formatted_notes.append(f"{i}. {note}")
        
        return "\n".join(formatted_notes)
    
    async def _collect_all_findings(self) -> List[Dict[str, Any]]:
        """Collect findings from all completed research tasks."""
        all_findings = []
        
        for task_id, task_info in self.supervisor_state["completed_tasks"].items():
            if "result" in task_info and isinstance(task_info["result"], dict):
                finding = {
                    "task_id": task_id,
                    "topic": task_info["topic"],
                    "agent_id": task_info["agent_id"],
                    "completed_at": task_info["completed_at"],
                    "finding": task_info["result"]
                }
                all_findings.append(finding)
        
        return all_findings
    
    def _create_coordination_summary(self, all_findings: List[Dict[str, Any]]) -> str:
        """Create a summary of the coordination process and results."""
        summary_parts = [
            f"Research Coordination Summary",
            f"Research Brief: {self.supervisor_state['research_brief'][:200]}...",
            f"Tasks Completed: {len(self.supervisor_state['completed_tasks'])}",
            f"Research Notes: {len(self.supervisor_state['research_notes'])}",
            f"Completion Reason: {self.supervisor_state['completion_reason']}",
            "",
            "Findings Summary:"
        ]
        
        for finding in all_findings:
            topic = finding["topic"]
            compressed_research = finding["finding"].get("compressed_research", "No summary available")
            summary_parts.extend([
                f"\n**{topic}**:",
                f"  {compressed_research[:300]}{'...' if len(compressed_research) > 300 else ''}",
            ])
        
        return "\n".join(summary_parts)
    
    async def coordinate_research_brief(
        self,
        research_brief: str,
        max_iterations: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Convenient method to coordinate research based on a brief.
        
        Args:
            research_brief: Research brief to coordinate
            max_iterations: Optional iteration limit override
            
        Returns:
            Coordination results
        """
        if max_iterations:
            original_max = self.max_iterations
            self.max_iterations = max_iterations
        
        try:
            result = await self.process({
                "research_brief": research_brief
            })
            return result
            
        finally:
            if max_iterations:
                self.max_iterations = original_max
    
    def get_supervision_summary(self) -> Dict[str, Any]:
        """Get a summary of the supervision process."""
        return {
            "agent_id": self.agent_id,
            "status": self.state["status"].value,
            "research_brief": self.supervisor_state["research_brief"][:100] + "...",
            "active_tasks": len(self.supervisor_state["active_tasks"]),
            "completed_tasks": len(self.supervisor_state["completed_tasks"]),
            "research_notes": len(self.supervisor_state["research_notes"]),
            "research_complete": self.supervisor_state["research_complete"],
            "completion_reason": self.supervisor_state["completion_reason"],
            "iterations_used": self.state["iterations"],
            "max_concurrent_researchers": self.max_concurrent_researchers,
            "research_agents_available": len(self.research_agents)
        }