"""
Research agent responsible for conducting thorough investigation using various tools.

This agent performs the core research work by searching the web, analyzing content,
and gathering comprehensive information on specific research topics.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from loguru import logger

from deep_research_agent.agents.base import BaseAgent
from deep_research_agent.core.state import (
    AgentType,
    ResearcherState,
    ResearchFindings
)
from deep_research_agent.utils.prompts import (
    get_system_prompt_for_agent,
    create_research_prompt
)
from deep_research_agent.utils.tools import create_default_tools


class ResearchAgent(BaseAgent):
    """
    Agent specialized in conducting thorough research using available tools.
    
    This agent is responsible for:
    1. Conducting web searches on specific topics
    2. Analyzing and extracting information from sources
    3. Tracking citations and source quality
    4. Synthesizing findings into comprehensive summaries
    5. Iteratively refining research based on discoveries
    """
    
    def __init__(
        self,
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        api_keys: Optional[Dict[str, str]] = None,
        max_iterations: int = 6,
        **kwargs
    ):
        # Initialize tools before calling parent
        tools = create_default_tools(api_keys or {})
        
        super().__init__(
            agent_type=AgentType.RESEARCHER,
            model_name=model_name,
            max_iterations=max_iterations,
            tools=tools,
            **kwargs
        )
        
        # Research-specific state tracking
        self.research_state = {
            "research_topic": "",
            "search_queries": [],
            "documents_analyzed": [],
            "citations": [],
            "raw_notes": [],
            "compressed_research": ""
        }
        
        logger.info(f"Initialized research agent: {self.agent_id} with {len(self.tools)} tools")
    
    def get_system_prompt(self) -> str:
        """Get the system prompt for the research agent."""
        return get_system_prompt_for_agent(
            "researcher",
            research_topic=self.research_state.get("research_topic", "")
        )
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Conduct research on a specific topic using available tools.
        
        Args:
            input_data: Dictionary containing:
                - research_topic: The specific topic to research
                - context_refs: Optional context artifact references
                - max_iterations: Optional override for iteration limit
                
        Returns:
            Dictionary with research findings and compressed results
        """
        self.set_status(self.state["status"].IN_PROGRESS)
        
        try:
            research_topic = input_data.get("research_topic", "")
            context_refs = input_data.get("context_refs", [])
            
            if not research_topic:
                raise ValueError("Research topic is required")
            
            # Initialize research state
            self.research_state["research_topic"] = research_topic
            
            # Get relevant context
            context_artifacts = self.get_relevant_context(
                context_refs=context_refs,
                query=research_topic
            )
            
            # Conduct iterative research
            research_result = await self._conduct_research(
                research_topic,
                context_artifacts
            )
            
            # Compress and finalize findings
            final_result = await self._finalize_research()
            
            self.set_status(self.state["status"].COMPLETED)
            
            logger.info(f"Research agent {self.agent_id} completed research on: {research_topic}")
            return final_result
            
        except Exception as e:
            logger.error(f"Research agent {self.agent_id} failed: {e}")
            self.set_status(self.state["status"].FAILED)
            raise
    
    async def _conduct_research(
        self,
        research_topic: str,
        context_artifacts: List
    ) -> Dict[str, Any]:
        """
        Conduct iterative research using available tools.
        
        Args:
            research_topic: The topic to research
            context_artifacts: Relevant context from previous research
            
        Returns:
            Dictionary with research progress and findings
        """
        logger.info(f"Starting research on: {research_topic}")
        
        # Build initial research messages
        messages = []
        
        # Add context if available
        if context_artifacts:
            context_text = self.format_context_for_prompt(context_artifacts)
            messages.append(SystemMessage(content=f"Relevant context:\n{context_text}"))
        
        # Add research directive
        research_directive = f"""
        Conduct comprehensive research on this topic: {research_topic}

        Your research approach should be:
        1. Start with broad searches to understand the landscape
        2. Drill down into specific aspects based on findings
        3. Cross-reference information from multiple sources
        4. Track all sources and citations carefully
        5. Note any conflicting information or limitations

        Use your available tools to gather thorough, well-sourced information.
        """
        
        messages.append(HumanMessage(content=research_directive))
        
        # Conduct iterative research
        iteration_count = 0
        while self.should_continue() and iteration_count < self.max_iterations:
            iteration_count += 1
            logger.debug(f"Research iteration {iteration_count} for {self.agent_id}")
            
            # Get model response (potentially with tool calls)
            response = await self.invoke_model(messages, use_tools=True)
            messages.append(response)
            
            # Execute any tool calls
            if hasattr(response, 'tool_calls') and response.tool_calls:
                tool_messages = await self.execute_tool_calls(response.tool_calls)
                messages.extend(tool_messages)
                
                # Track research activity
                await self._track_research_activity(response.tool_calls, tool_messages)
            
            # Check if research is complete (no more tool calls)
            if not (hasattr(response, 'tool_calls') and response.tool_calls):
                logger.info(f"Research completed after {iteration_count} iterations")
                break
        
        # Store research conversation
        self.research_state["raw_notes"] = [
            str(msg.content) for msg in messages
            if not isinstance(msg, SystemMessage)
        ]
        
        return {
            "research_topic": research_topic,
            "iterations_used": iteration_count,
            "messages": messages,
            "search_queries": self.research_state["search_queries"],
            "documents_analyzed": self.research_state["documents_analyzed"],
            "citations": self.research_state["citations"]
        }
    
    async def _track_research_activity(
        self,
        tool_calls: List[Dict],
        tool_messages: List[ToolMessage]
    ) -> None:
        """Track research activity for later analysis."""
        for tool_call, tool_message in zip(tool_calls, tool_messages):
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            # Track search queries
            if tool_name == "tavily_search":
                query = tool_args.get("query", "")
                if query and query not in self.research_state["search_queries"]:
                    self.research_state["search_queries"].append(query)
            
            # Track web scraping
            elif tool_name == "web_scraping":
                url = tool_args.get("url", "")
                if url and url not in self.research_state["documents_analyzed"]:
                    self.research_state["documents_analyzed"].append(url)
                    
                    # Add citation
                    self.research_state["citations"].append({
                        "url": url,
                        "accessed_at": datetime.now().isoformat(),
                        "tool_used": "web_scraping"
                    })
    
    async def _finalize_research(self) -> Dict[str, Any]:
        """
        Compress research findings and create final summary.
        
        Returns:
            Dictionary with compressed research and metadata
        """
        logger.info(f"Finalizing research for {self.agent_id}")
        
        # Create compression prompt
        compression_prompt = create_research_prompt(
            "research_compression"
        )
        
        # Add research context
        research_summary = self._create_research_summary()
        full_prompt = f"{compression_prompt}\n\nResearch Summary:\n{research_summary}"
        
        # Get compressed findings
        compression_response = await self.invoke_model(
            [HumanMessage(content=full_prompt)],
            use_tools=False
        )
        
        compressed_research = compression_response.content
        self.research_state["compressed_research"] = compressed_research
        
        # Store final research artifact
        artifact_id = self.store_context_artifact(
            artifact_type="research_findings",
            title=f"Research: {self.research_state['research_topic']}",
            content=compressed_research,
            tags=["research", "findings", "completed"],
            relevance_score=0.9
        )
        
        # Create structured findings
        findings = ResearchFindings(
            summary=compressed_research,
            key_points=self._extract_key_points(compressed_research),
            evidence=self._extract_evidence(),
            citations=self.research_state["citations"],
            confidence_score=self._assess_confidence()
        )
        
        return {
            "research_topic": self.research_state["research_topic"],
            "compressed_research": compressed_research,
            "findings": findings.model_dump(),
            "raw_notes": self.research_state["raw_notes"],
            "citations": self.research_state["citations"],
            "search_queries": self.research_state["search_queries"],
            "documents_analyzed": self.research_state["documents_analyzed"],
            "iterations_used": self.state["iterations"],
            "artifact_id": artifact_id,
            "confidence_score": findings.confidence_score,
            "research_complete": True
        }
    
    def _create_research_summary(self) -> str:
        """Create a summary of research activity and findings."""
        summary_parts = [
            f"Research Topic: {self.research_state['research_topic']}",
            f"Search Queries Used: {len(self.research_state['search_queries'])}",
            f"Documents Analyzed: {len(self.research_state['documents_analyzed'])}",
            f"Citations Collected: {len(self.research_state['citations'])}",
            f"Research Iterations: {self.state['iterations']}",
            "",
            "Key Research Activities:",
        ]
        
        # Add search queries
        if self.research_state["search_queries"]:
            summary_parts.append("Search Queries:")
            for query in self.research_state["search_queries"]:
                summary_parts.append(f"  - {query}")
            summary_parts.append("")
        
        # Add analyzed documents
        if self.research_state["documents_analyzed"]:
            summary_parts.append("Documents Analyzed:")
            for doc in self.research_state["documents_analyzed"][:5]:  # Limit to first 5
                summary_parts.append(f"  - {doc}")
            if len(self.research_state["documents_analyzed"]) > 5:
                summary_parts.append(f"  - ... and {len(self.research_state['documents_analyzed']) - 5} more")
            summary_parts.append("")
        
        # Add raw research notes (summarized)
        if self.research_state["raw_notes"]:
            summary_parts.append("Research Notes Summary:")
            total_notes = len(self.research_state["raw_notes"])
            summary_parts.append(f"  - Total research entries: {total_notes}")
            summary_parts.append("  - Key findings and analysis documented throughout research process")
        
        return "\n".join(summary_parts)
    
    def _extract_key_points(self, compressed_research: str) -> List[str]:
        """Extract key points from compressed research."""
        # Simple extraction - look for bullet points or numbered lists
        lines = compressed_research.split('\n')
        key_points = []
        
        for line in lines:
            line = line.strip()
            if line.startswith(('- ', '• ', '* ')) or (line and line[0].isdigit() and '.' in line[:5]):
                # This looks like a list item
                point = line.lstrip('- •*0123456789. ')
                if len(point) > 10:  # Filter out very short items
                    key_points.append(point)
        
        # If no structured points found, create some from content
        if not key_points:
            sentences = compressed_research.split('. ')
            key_points = [s.strip() + '.' for s in sentences[:3] if len(s.strip()) > 20]
        
        return key_points[:5]  # Limit to 5 key points
    
    def _extract_evidence(self) -> List[str]:
        """Extract evidence and supporting data from research."""
        evidence = []
        
        # Add citations as evidence
        for citation in self.research_state["citations"]:
            evidence.append(f"Source: {citation.get('url', 'Unknown source')}")
        
        # Add search query diversity as evidence of thoroughness
        if len(self.research_state["search_queries"]) > 2:
            evidence.append(f"Comprehensive search with {len(self.research_state['search_queries'])} different queries")
        
        return evidence
    
    def _assess_confidence(self) -> float:
        """Assess confidence in research findings based on various factors."""
        confidence_factors = []
        
        # Source diversity
        num_sources = len(self.research_state["documents_analyzed"])
        if num_sources >= 3:
            confidence_factors.append(0.3)
        elif num_sources >= 2:
            confidence_factors.append(0.2)
        elif num_sources >= 1:
            confidence_factors.append(0.1)
        
        # Search query diversity
        num_queries = len(self.research_state["search_queries"])
        if num_queries >= 3:
            confidence_factors.append(0.2)
        elif num_queries >= 2:
            confidence_factors.append(0.15)
        elif num_queries >= 1:
            confidence_factors.append(0.1)
        
        # Research depth (iterations used)
        iteration_ratio = self.state["iterations"] / self.max_iterations
        confidence_factors.append(min(0.3, iteration_ratio * 0.3))
        
        # Base confidence
        confidence_factors.append(0.2)
        
        return min(1.0, sum(confidence_factors))
    
    async def quick_research(
        self,
        topic: str,
        max_iterations: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Convenient method for quick research on a topic.
        
        Args:
            topic: Research topic
            max_iterations: Override default iteration limit
            
        Returns:
            Research results
        """
        if max_iterations:
            original_max = self.max_iterations
            self.max_iterations = max_iterations
            
        try:
            result = await self.process({
                "research_topic": topic
            })
            return result
            
        finally:
            if max_iterations:
                self.max_iterations = original_max
    
    def get_research_summary(self) -> Dict[str, Any]:
        """Get a summary of the research process and findings."""
        return {
            "agent_id": self.agent_id,
            "research_topic": self.research_state["research_topic"],
            "status": self.state["status"].value,
            "iterations_used": self.state["iterations"],
            "max_iterations": self.max_iterations,
            "search_queries_made": len(self.research_state["search_queries"]),
            "documents_analyzed": len(self.research_state["documents_analyzed"]),
            "citations_collected": len(self.research_state["citations"]),
            "research_compressed": bool(self.research_state["compressed_research"]),
            "tools_available": len(self.tools),
            "context_artifacts_created": len([
                a for a in self.context_store.artifacts.values()
                if a.created_by == self.agent_id
            ])
        }