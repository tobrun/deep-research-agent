"""
LangGraph workflow orchestration for the deep research agent system.

This module defines the main research workflow that coordinates all agents
from initial user input through final report generation.
"""

import uuid
from typing import Dict, Any, Optional, Literal, List
from datetime import datetime

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langchain_core.messages import HumanMessage, BaseMessage
from loguru import logger

from deep_research_agent.core.state import (
    ResearchState,
    ResearchPhase,
    ContextStore
)
from deep_research_agent.agents.scoping import ScopingAgent
from deep_research_agent.agents.supervisor import SupervisorAgent
from deep_research_agent.agents.synthesis import SynthesisAgent


class DeepResearchWorkflow:
    """
    Main workflow orchestrator for the deep research system.
    
    This class coordinates the entire research process through multiple phases:
    1. Scoping: User clarification and research brief generation
    2. Research: Supervised research coordination with multiple agents
    3. Synthesis: Final report generation and refinement
    """
    
    def __init__(
        self,
        api_keys: Optional[Dict[str, str]] = None,
        model_config: Optional[Dict[str, str]] = None,
        research_config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the deep research workflow.
        
        Args:
            api_keys: Dictionary of API keys for various services
            model_config: Model configuration overrides
            research_config: Research process configuration
        """
        self.api_keys = api_keys or {}
        self.model_config = model_config or {}
        self.research_config = research_config or {}
        
        # Shared context store across all agents
        self.context_store = ContextStore()
        
        # Initialize agents
        self._initialize_agents()
        
        # Build workflow graph
        self.workflow = self._build_workflow()
        
        logger.info("Initialized deep research workflow")
    
    def _initialize_agents(self):
        """Initialize all agents used in the workflow."""
        # Extract model configurations
        # Use master model as fallback for all agents
        import os
        master_model = os.getenv("MASTER_MODEL", "openai:gpt-4.1-mini-2025-04-14")

        scoping_model = self.model_config.get("scoping", master_model)
        supervisor_model = self.model_config.get("supervisor", master_model)
        synthesis_model = self.model_config.get("synthesis", master_model)
        
        # Research configuration
        max_concurrent = self.research_config.get("max_concurrent_researchers", 3)
        
        # Initialize agents with shared context store
        self.scoping_agent = ScopingAgent(
            model_name=scoping_model,
            context_store=self.context_store
        )
        
        self.supervisor_agent = SupervisorAgent(
            model_name=supervisor_model,
            max_concurrent_researchers=max_concurrent,
            api_keys=self.api_keys,
            context_store=self.context_store
        )
        
        self.synthesis_agent = SynthesisAgent(
            model_name=synthesis_model,
            context_store=self.context_store
        )
        
        logger.info("Initialized all workflow agents")
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(ResearchState)
        
        # Add workflow nodes
        workflow.add_node("clarify_user", self._clarify_user_node)
        workflow.add_node("generate_brief", self._generate_brief_node)
        workflow.add_node("coordinate_research", self._coordinate_research_node)
        workflow.add_node("synthesize_report", self._synthesize_report_node)
        
        # Define workflow edges
        workflow.add_edge(START, "clarify_user")
        
        # Conditional edge from clarification
        workflow.add_conditional_edges(
            "clarify_user",
            self._needs_clarification,
            {
                "clarify": "clarify_user",  # Loop back for more clarification
                "proceed": "generate_brief"  # Proceed to brief generation
            }
        )
        
        workflow.add_edge("generate_brief", "coordinate_research")
        workflow.add_edge("coordinate_research", "synthesize_report")
        workflow.add_edge("synthesize_report", END)
        
        return workflow.compile()
    
    async def _clarify_user_node(self, state: ResearchState) -> Dict[str, Any]:
        """
        Node for user clarification and requirement analysis.
        
        Args:
            state: Current research state
            
        Returns:
            Updated state with clarification results
        """
        logger.info("Starting user clarification phase")
        
        try:
            # Get clarification from scoping agent
            clarification_result = await self.scoping_agent.process({
                "messages": state["messages"],
                "mode": "clarify"
            })
            
            # Update state
            updates = {
                "current_phase": ResearchPhase.SCOPING,
                "clarification_needed": clarification_result["need_clarification"],
                "updated_at": datetime.now().isoformat()
            }
            
            # Add clarification question or verification to messages
            if clarification_result["need_clarification"]:
                question = clarification_result["question"]
                updates["messages"] = [HumanMessage(content=question)]
                logger.info("Clarification needed - question generated")
            else:
                verification = clarification_result["verification"]
                updates["messages"] = [HumanMessage(content=verification)]
                logger.info("No clarification needed - proceeding with research")
            
            return updates
            
        except Exception as e:
            logger.error(f"Clarification node failed: {e}")
            return {
                "clarification_needed": False,
                "messages": [HumanMessage(content="Proceeding with available information due to clarification error.")],
                "current_phase": ResearchPhase.SCOPING,
                "updated_at": datetime.now().isoformat()
            }
    
    async def _generate_brief_node(self, state: ResearchState) -> Dict[str, Any]:
        """
        Node for research brief generation.
        
        Args:
            state: Current research state
            
        Returns:
            Updated state with research brief
        """
        logger.info("Starting research brief generation")
        
        try:
            # Generate research brief
            brief_result = await self.scoping_agent.process({
                "messages": state["messages"],
                "mode": "generate_brief"
            })
            
            research_brief = brief_result["research_brief"]
            
            # Store the brief in context
            artifact_id = self.context_store.store_artifact(
                artifact_type="research_brief",
                title="Generated Research Brief",
                content=research_brief,
                source="scoping_agent",
                created_by="workflow",
                tags=["brief", "scope", "planning"]
            )
            
            # Update state
            updates = {
                "research_brief": research_brief,
                "current_phase": ResearchPhase.PLANNING,
                "updated_at": datetime.now().isoformat(),
                "intermediate_results": {
                    **state.get("intermediate_results", {}),
                    "scoping_artifact_id": artifact_id,
                    "research_areas": brief_result.get("research_areas", []),
                    "key_questions": brief_result.get("key_questions", [])
                }
            }
            
            logger.info(f"Generated research brief: {len(research_brief)} characters")
            return updates
            
        except Exception as e:
            logger.error(f"Brief generation node failed: {e}")
            # Fallback brief based on user query
            fallback_brief = f"Research the topic: {state.get('user_query', 'Unknown topic')}"
            
            return {
                "research_brief": fallback_brief,
                "current_phase": ResearchPhase.PLANNING,
                "updated_at": datetime.now().isoformat(),
                "intermediate_results": {
                    **state.get("intermediate_results", {}),
                    "brief_generation_error": str(e)
                }
            }
    
    async def _coordinate_research_node(self, state: ResearchState) -> Dict[str, Any]:
        """
        Node for coordinated research execution.
        
        Args:
            state: Current research state
            
        Returns:
            Updated state with research findings
        """
        logger.info("Starting coordinated research phase")
        
        try:
            research_brief = state["research_brief"]
            
            # Coordinate research through supervisor
            coordination_result = await self.supervisor_agent.process({
                "research_brief": research_brief
            })
            
            # Extract research findings
            all_findings = coordination_result.get("all_findings", [])
            research_notes = coordination_result.get("research_notes", [])
            
            # Update state
            updates = {
                "current_phase": ResearchPhase.RESEARCH,
                "research_notes": research_notes,
                "intermediate_results": {
                    **state.get("intermediate_results", {}),
                    "coordination_result": coordination_result,
                    "findings_count": len(all_findings),
                    "research_tasks_completed": coordination_result.get("tasks_completed", 0)
                },
                "updated_at": datetime.now().isoformat(),
                "total_iterations": state.get("total_iterations", 0) + coordination_result.get("iterations_used", 0)
            }
            
            # Store findings for synthesis
            if all_findings:
                findings_artifact_id = self.context_store.store_artifact(
                    artifact_type="research_findings_collection",
                    title="Coordinated Research Findings",
                    content=str(all_findings),  # Convert to string for storage
                    source="supervisor_agent",
                    created_by="workflow",
                    tags=["findings", "research", "coordination"]
                )
                updates["intermediate_results"]["findings_artifact_id"] = findings_artifact_id
            
            logger.info(f"Coordinated research completed: {len(all_findings)} findings collected")
            return updates
            
        except Exception as e:
            logger.error(f"Research coordination node failed: {e}")
            return {
                "current_phase": ResearchPhase.RESEARCH,
                "research_notes": [f"Research coordination failed: {str(e)}"],
                "intermediate_results": {
                    **state.get("intermediate_results", {}),
                    "coordination_error": str(e)
                },
                "updated_at": datetime.now().isoformat()
            }
    
    async def _synthesize_report_node(self, state: ResearchState) -> Dict[str, Any]:
        """
        Node for final report synthesis.
        
        Args:
            state: Current research state
            
        Returns:
            Updated state with final report
        """
        logger.info("Starting report synthesis phase")
        
        try:
            research_brief = state["research_brief"]
            
            # Get findings from intermediate results or context store
            coordination_result = state.get("intermediate_results", {}).get("coordination_result", {})
            all_findings = coordination_result.get("all_findings", [])
            
            if not all_findings:
                # Try to reconstruct findings from research notes
                all_findings = [{"content": note} for note in state.get("research_notes", [])]
            
            # Synthesize final report
            synthesis_result = await self.synthesis_agent.process({
                "research_brief": research_brief,
                "findings": all_findings,
                "metadata": {
                    "total_iterations": state.get("total_iterations", 0),
                    "research_duration": state.get("updated_at", ""),
                    "session_id": state.get("session_id", "")
                }
            })
            
            final_report = synthesis_result["final_report"]
            
            # Update state
            updates = {
                "final_report": final_report,
                "current_phase": ResearchPhase.COMPLETE,
                "updated_at": datetime.now().isoformat(),
                "intermediate_results": {
                    **state.get("intermediate_results", {}),
                    "synthesis_result": synthesis_result,
                    "report_quality_score": synthesis_result.get("quality_assessment", {}).get("overall_score", 0.0)
                }
            }
            
            # Calculate token usage (simplified)
            report_tokens = len(final_report.split())
            updates["token_usage"] = {
                "final_report_tokens": report_tokens,
                "total_estimated_tokens": state.get("token_usage", {}).get("total_estimated_tokens", 0) + report_tokens
            }
            
            logger.info(f"Report synthesis completed: {len(final_report)} character report generated")
            return updates
            
        except Exception as e:
            logger.error(f"Report synthesis node failed: {e}")
            
            # Create a fallback report
            fallback_report = self._create_fallback_report(state, str(e))
            
            return {
                "final_report": fallback_report,
                "current_phase": ResearchPhase.COMPLETE,
                "updated_at": datetime.now().isoformat(),
                "intermediate_results": {
                    **state.get("intermediate_results", {}),
                    "synthesis_error": str(e)
                }
            }
    
    def _needs_clarification(self, state: ResearchState) -> Literal["clarify", "proceed"]:
        """
        Routing function to determine if more clarification is needed.
        
        Args:
            state: Current research state
            
        Returns:
            "clarify" if more clarification needed, "proceed" otherwise
        """
        return "clarify" if state.get("clarification_needed", False) else "proceed"
    
    def _create_fallback_report(self, state: ResearchState, error_msg: str) -> str:
        """Create a fallback report when synthesis fails."""
        research_brief = state.get("research_brief", "No research brief available")
        research_notes = state.get("research_notes", [])
        
        fallback_parts = [
            "# Research Report (Generated with Limited Data)",
            "",
            "## Research Brief",
            research_brief,
            "",
            "## Findings Summary",
            "Note: Full synthesis was not available due to processing limitations.",
            ""
        ]
        
        if research_notes:
            fallback_parts.extend([
                "## Available Research Notes",
                ""
            ])
            for i, note in enumerate(research_notes[:5], 1):
                fallback_parts.append(f"{i}. {note[:200]}{'...' if len(note) > 200 else ''}")
        else:
            fallback_parts.append("No research notes were available for this report.")
        
        fallback_parts.extend([
            "",
            "## Limitations",
            f"This report was generated with limited synthesis capabilities due to: {error_msg}",
            "",
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        ])
        
        return "\n".join(fallback_parts)
    
    async def run_research(
        self,
        user_query: str,
        conversation_history: Optional[List[BaseMessage]] = None
    ) -> Dict[str, Any]:
        """
        Run the complete research workflow.
        
        Args:
            user_query: The user's research request
            conversation_history: Optional previous conversation messages
            
        Returns:
            Complete research results with final report
        """
        logger.info(f"Starting research workflow for query: {user_query[:100]}...")
        
        # Initialize research state
        session_id = f"research_{uuid.uuid4().hex[:8]}"
        messages = conversation_history or []
        messages.append(HumanMessage(content=user_query))
        
        initial_state = ResearchState(
            messages=messages,
            user_query=user_query,
            research_brief="",
            clarification_needed=False,
            current_phase=ResearchPhase.SCOPING,
            research_tasks=[],
            active_researchers=[],
            research_notes=[],
            citations=[],
            intermediate_results={},
            final_report="",
            session_id=session_id,
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
            total_iterations=0,
            token_usage={}
        )
        
        try:
            # Execute workflow
            final_state = await self.workflow.ainvoke(initial_state)
            
            logger.info(f"Research workflow completed for session: {session_id}")
            
            # Return structured results
            return {
                "session_id": session_id,
                "user_query": user_query,
                "research_brief": final_state.get("research_brief", ""),
                "final_report": final_state.get("final_report", ""),
                "research_phase": final_state.get("current_phase", ResearchPhase.COMPLETE),
                "research_notes": final_state.get("research_notes", []),
                "citations": final_state.get("citations", []),
                "total_iterations": final_state.get("total_iterations", 0),
                "token_usage": final_state.get("token_usage", {}),
                "intermediate_results": final_state.get("intermediate_results", {}),
                "created_at": final_state.get("created_at", ""),
                "completed_at": final_state.get("updated_at", ""),
                "success": True,
                "context_store_summary": self.context_store.get_summary()
            }
            
        except Exception as e:
            logger.error(f"Research workflow failed: {e}")
            return {
                "session_id": session_id,
                "user_query": user_query,
                "error": str(e),
                "success": False,
                "created_at": datetime.now().isoformat(),
                "failed_at": datetime.now().isoformat()
            }
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """Get the current status of the workflow system."""
        return {
            "agents_initialized": {
                "scoping": bool(self.scoping_agent),
                "supervisor": bool(self.supervisor_agent),
                "synthesis": bool(self.synthesis_agent)
            },
            "workflow_compiled": bool(self.workflow),
            "context_store_artifacts": len(self.context_store.artifacts),
            "api_keys_configured": list(self.api_keys.keys()),
            "model_config": self.model_config,
            "research_config": self.research_config
        }