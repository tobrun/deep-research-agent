"""
Scoping agent responsible for user clarification and research brief generation.

This agent handles the initial phase of research by clarifying user requirements
and generating comprehensive research briefs that guide the entire research process.
"""

import json
from typing import Dict, List, Any, Optional

from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import ValidationError
from loguru import logger

from deep_research_agent.agents.base import BaseAgent
from deep_research_agent.core.state import (
    AgentType,
    UserClarification,
    ResearchBrief
)
from deep_research_agent.utils.prompts import (
    get_system_prompt_for_agent,
    create_research_prompt
)


class ScopingAgent(BaseAgent):
    """
    Agent specialized in clarifying user research requests and generating research briefs.
    
    This agent is responsible for:
    1. Analyzing user queries for completeness and clarity
    2. Asking targeted clarifying questions when needed
    3. Generating detailed research briefs with clear objectives
    4. Identifying key research questions and areas to investigate
    """
    
    def __init__(
        self,
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        **kwargs
    ):
        super().__init__(
            agent_type=AgentType.SCOPING,
            model_name=model_name,
            max_iterations=3,  # Scoping should be quick
            **kwargs
        )
        
        logger.info(f"Initialized scoping agent: {self.agent_id}")
    
    def get_system_prompt(self) -> str:
        """Get the system prompt for the scoping agent."""
        return get_system_prompt_for_agent("scoping")
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process user input to either clarify requirements or generate research brief.
        
        Args:
            input_data: Dictionary containing:
                - messages: List of conversation messages
                - mode: Either "clarify" or "generate_brief"
                
        Returns:
            Dictionary with clarification results or research brief
        """
        self.set_status(self.state["status"].IN_PROGRESS)
        
        try:
            messages = input_data.get("messages", [])
            mode = input_data.get("mode", "clarify")
            
            if mode == "clarify":
                return await self._clarify_requirements(messages)
            elif mode == "generate_brief":
                return await self._generate_research_brief(messages)
            else:
                raise ValueError(f"Unknown mode: {mode}")
                
        except Exception as e:
            logger.error(f"Scoping agent {self.agent_id} failed: {e}")
            self.set_status(self.state["status"].FAILED)
            raise
    
    async def _clarify_requirements(
        self, 
        messages: List[BaseMessage]
    ) -> Dict[str, Any]:
        """
        Analyze messages and determine if clarification is needed.
        
        Args:
            messages: Conversation history
            
        Returns:
            Dictionary with clarification results
        """
        logger.info(f"Scoping agent {self.agent_id} analyzing requirements")
        
        # Format messages for prompt
        message_text = self._format_messages_for_prompt(messages)
        
        # Create clarification prompt
        prompt_text = create_research_prompt(
            "clarification",
            messages=message_text
        )
        
        # Get model response
        response = await self.invoke_model(
            [HumanMessage(content=prompt_text)],
            use_tools=False
        )
        
        # Parse JSON response
        try:
            clarification_data = json.loads(response.content)
            
            # Validate with Pydantic
            clarification = UserClarification(**clarification_data)
            
            # Store context artifact
            artifact_id = self.store_context_artifact(
                artifact_type="clarification",
                title="User Requirement Clarification",
                content=response.content,
                tags=["scoping", "clarification"]
            )
            
            result = {
                "need_clarification": clarification.need_clarification,
                "question": clarification.question,
                "verification": clarification.verification,
                "artifact_id": artifact_id,
                "analysis_complete": True
            }
            
            logger.info(f"Clarification result: need_clarification={clarification.need_clarification}")
            return result
            
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error(f"Failed to parse clarification response: {e}")
            logger.debug(f"Raw response: {response.content}")
            
            # Fallback - assume no clarification needed
            return {
                "need_clarification": False,
                "question": "",
                "verification": "Proceeding with research based on available information.",
                "analysis_complete": True,
                "error": f"Failed to parse response: {str(e)}"
            }
    
    async def _generate_research_brief(
        self,
        messages: List[BaseMessage]
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive research brief from conversation messages.
        
        Args:
            messages: Conversation history
            
        Returns:
            Dictionary with research brief and metadata
        """
        logger.info(f"Scoping agent {self.agent_id} generating research brief")
        
        # Format messages for prompt
        message_text = self._format_messages_for_prompt(messages)
        
        # Create research brief prompt
        prompt_text = create_research_prompt(
            "research_brief",
            messages=message_text
        )
        
        # Get model response with structured output
        response = await self.invoke_model(
            [HumanMessage(content=prompt_text)],
            use_tools=False
        )
        
        # Try to parse as structured data, fallback to text
        try:
            # Attempt to extract structured information
            brief_content = response.content
            
            # Simple parsing for research brief components
            research_brief = self._parse_research_brief(brief_content)
            
            # Store context artifact
            artifact_id = self.store_context_artifact(
                artifact_type="research_brief",
                title="Generated Research Brief",
                content=brief_content,
                tags=["scoping", "research_brief", "planning"]
            )
            
            result = {
                "research_brief": research_brief["research_brief"],
                "key_questions": research_brief["key_questions"],
                "research_areas": research_brief["research_areas"],
                "success_criteria": research_brief["success_criteria"],
                "artifact_id": artifact_id,
                "generation_complete": True
            }
            
            logger.info(f"Generated research brief with {len(research_brief['key_questions'])} key questions")
            return result
            
        except Exception as e:
            logger.error(f"Failed to parse research brief: {e}")
            logger.debug(f"Raw response: {response.content}")
            
            # Fallback - use raw content
            artifact_id = self.store_context_artifact(
                artifact_type="research_brief",
                title="Generated Research Brief (Unstructured)",
                content=response.content,
                tags=["scoping", "research_brief", "fallback"]
            )
            
            return {
                "research_brief": response.content,
                "key_questions": ["Primary research question extracted from brief"],
                "research_areas": ["General research areas"],
                "success_criteria": "Comprehensive investigation of the topic",
                "artifact_id": artifact_id,
                "generation_complete": True,
                "error": f"Used fallback parsing: {str(e)}"
            }
    
    def _format_messages_for_prompt(self, messages: List[BaseMessage]) -> str:
        """Format conversation messages for inclusion in prompts."""
        formatted_messages = []
        
        for i, message in enumerate(messages):
            if hasattr(message, 'type'):
                msg_type = message.type
            else:
                msg_type = type(message).__name__.replace('Message', '').lower()
            
            content = getattr(message, 'content', str(message))
            formatted_messages.append(f"{i+1}. [{msg_type}]: {content}")
        
        return "\n".join(formatted_messages) if formatted_messages else "No previous messages"
    
    def _parse_research_brief(self, content: str) -> Dict[str, Any]:
        """
        Parse research brief content into structured components.
        
        This is a simple text parser that looks for common patterns
        in research brief formatting.
        """
        lines = content.split('\n')
        
        result = {
            "research_brief": content,  # Full content as default
            "key_questions": [],
            "research_areas": [],
            "success_criteria": "Comprehensive research addressing all key aspects"
        }
        
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Detect sections
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in ["research objectives", "objective"]):
                current_section = "objectives"
            elif any(keyword in line_lower for keyword in ["key questions", "questions"]):
                current_section = "questions"
            elif any(keyword in line_lower for keyword in ["research areas", "areas", "topics"]):
                current_section = "areas"
            elif any(keyword in line_lower for keyword in ["success criteria", "criteria"]):
                current_section = "criteria"
            elif line.startswith(('- ', '• ', '* ')) or line[0:3].isdigit():
                # This is a list item
                item = line.lstrip('- •*0123456789. ')
                
                if current_section == "questions":
                    result["key_questions"].append(item)
                elif current_section == "areas":
                    result["research_areas"].append(item)
        
        # Ensure we have at least some default values
        if not result["key_questions"]:
            result["key_questions"] = ["What are the key aspects of this research topic?"]
        
        if not result["research_areas"]:
            result["research_areas"] = ["General research and analysis"]
        
        return result
    
    async def clarify_user_request(
        self, 
        user_query: str,
        conversation_history: Optional[List[BaseMessage]] = None
    ) -> Dict[str, Any]:
        """
        Convenient method to clarify a user research request.
        
        Args:
            user_query: The user's research request
            conversation_history: Previous conversation messages
            
        Returns:
            Clarification result
        """
        messages = conversation_history or []
        messages.append(HumanMessage(content=user_query))
        
        return await self.process({
            "messages": messages,
            "mode": "clarify"
        })
    
    async def generate_brief(
        self,
        user_query: str,
        conversation_history: Optional[List[BaseMessage]] = None
    ) -> Dict[str, Any]:
        """
        Convenient method to generate a research brief.
        
        Args:
            user_query: The user's research request
            conversation_history: Previous conversation messages
            
        Returns:
            Research brief result
        """
        messages = conversation_history or []
        messages.append(HumanMessage(content=user_query))
        
        return await self.process({
            "messages": messages,
            "mode": "generate_brief"
        })
    
    def get_scoping_summary(self) -> Dict[str, Any]:
        """Get a summary of the scoping process."""
        context_artifacts = self.context_store.search_artifacts(
            tags=["scoping"],
            limit=10
        )
        
        return {
            "agent_id": self.agent_id,
            "status": self.state["status"].value,
            "iterations_used": self.state["iterations"],
            "artifacts_created": len(context_artifacts),
            "clarifications_made": len([
                a for a in context_artifacts 
                if a.artifact_type == "clarification"
            ]),
            "briefs_generated": len([
                a for a in context_artifacts 
                if a.artifact_type == "research_brief"
            ]),
            "context_store_summary": self.context_store.get_summary()
        }