"""
Core state management system for the deep research agent.

This module defines all state objects used throughout the research workflow,
including main research state, agent states, and structured schemas.
"""

import operator
from datetime import datetime
from typing import Dict, List, Optional, Any, Sequence
from enum import Enum

from typing_extensions import TypedDict, Annotated
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


# ===== ENUMS =====

class AgentType(str, Enum):
    """Types of agents in the research system."""
    ORCHESTRATOR = "orchestrator"
    SCOPING = "scoping"
    SUPERVISOR = "supervisor"
    RESEARCHER = "researcher"
    SYNTHESIZER = "synthesizer"


class TaskStatus(str, Enum):
    """Status of research tasks."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class ResearchPhase(str, Enum):
    """Phases of the research workflow."""
    SCOPING = "scoping"
    PLANNING = "planning"
    RESEARCH = "research"
    SYNTHESIS = "synthesis"
    COMPLETE = "complete"


# ===== CORE STATE DEFINITIONS =====

class ResearchState(TypedDict):
    """
    Main state for the research workflow.
    
    This state tracks the entire research process from initial user input
    through final report generation.
    """
    # User interaction and scoping
    messages: Annotated[Sequence[BaseMessage], add_messages]
    user_query: str
    research_brief: str
    clarification_needed: bool
    
    # Research execution
    current_phase: ResearchPhase
    research_tasks: List[Dict[str, Any]]
    active_researchers: List[str]
    
    # Results and artifacts
    research_notes: Annotated[List[str], operator.add]
    citations: Annotated[List[Dict[str, str]], operator.add]
    intermediate_results: Dict[str, Any]
    final_report: str
    
    # Metadata
    session_id: str
    created_at: str
    updated_at: str
    total_iterations: int
    token_usage: Dict[str, int]


class AgentState(TypedDict):
    """
    State for individual agents within the research system.
    
    This state tracks agent-specific information including messages,
    context, and execution metadata.
    """
    agent_id: str
    agent_type: AgentType
    messages: Annotated[Sequence[BaseMessage], add_messages]
    context_refs: List[str]
    task_id: Optional[str]
    status: TaskStatus
    iterations: int
    max_iterations: int
    created_at: str
    updated_at: str


class SupervisorState(TypedDict):
    """
    State for the research supervisor agent.
    
    Manages coordination between multiple research agents and tracks
    overall research progress.
    """
    supervisor_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_brief: str
    active_tasks: Dict[str, Dict[str, Any]]
    completed_tasks: Dict[str, Dict[str, Any]]
    notes: Annotated[List[str], operator.add]
    max_concurrent_researchers: int
    research_depth: int


class ResearcherState(TypedDict):
    """
    State for individual research agents.
    
    Tracks research topic investigation, tool usage, and findings.
    """
    researcher_messages: Annotated[Sequence[BaseMessage], add_messages]
    research_topic: str
    tool_call_iterations: int
    max_tool_iterations: int
    compressed_research: str
    raw_notes: Annotated[List[str], operator.add]
    citations: Annotated[List[Dict[str, str]], operator.add]
    search_queries: List[str]
    documents_analyzed: List[str]


# ===== STRUCTURED OUTPUT SCHEMAS =====

class UserClarification(BaseModel):
    """Schema for user clarification during scoping."""
    need_clarification: bool = Field(
        description="Whether clarification is needed from the user"
    )
    question: str = Field(
        description="Clarifying question to ask the user"
    )
    verification: str = Field(
        description="Verification message when ready to proceed"
    )


class ResearchBrief(BaseModel):
    """Schema for structured research brief generation."""
    research_brief: str = Field(
        description="Detailed research brief with objectives and scope"
    )
    key_questions: List[str] = Field(
        description="Key questions to be answered during research"
    )
    research_areas: List[str] = Field(
        description="Specific areas or topics to investigate"
    )
    success_criteria: str = Field(
        description="Criteria for successful research completion"
    )


class ResearchTask(BaseModel):
    """Schema for individual research tasks."""
    task_id: str = Field(description="Unique task identifier")
    topic: str = Field(description="Research topic or subtopic")
    description: str = Field(description="Detailed task description")
    priority: int = Field(description="Task priority (1-10)")
    estimated_iterations: int = Field(description="Estimated research iterations")
    dependencies: List[str] = Field(description="Task dependencies")


class ResearchFindings(BaseModel):
    """Schema for research findings and results."""
    summary: str = Field(description="Summary of research findings")
    key_points: List[str] = Field(description="Key findings and insights")
    evidence: List[str] = Field(description="Supporting evidence and data")
    citations: List[Dict[str, str]] = Field(description="Source citations")
    confidence_score: float = Field(
        description="Confidence in findings (0.0-1.0)"
    )


class FinalReport(BaseModel):
    """Schema for final research report."""
    title: str = Field(description="Report title")
    executive_summary: str = Field(description="Executive summary")
    methodology: str = Field(description="Research methodology used")
    findings: List[ResearchFindings] = Field(description="Research findings")
    conclusions: str = Field(description="Final conclusions")
    recommendations: List[str] = Field(description="Actionable recommendations")
    limitations: str = Field(description="Research limitations")
    references: List[Dict[str, str]] = Field(description="Complete references")
    metadata: Dict[str, Any] = Field(description="Report metadata")


# ===== CONTEXT AND ARTIFACT MANAGEMENT =====

class ContextArtifact(BaseModel):
    """
    Knowledge artifact stored in the context system.
    
    Based on the orchestrator's context management pattern.
    """
    artifact_id: str = Field(description="Unique artifact identifier")
    artifact_type: str = Field(description="Type of artifact (finding, document, etc.)")
    title: str = Field(description="Artifact title")
    content: str = Field(description="Artifact content")
    source: str = Field(description="Source of the artifact")
    relevance_score: float = Field(description="Relevance score (0.0-1.0)")
    tags: List[str] = Field(description="Tags for categorization")
    created_at: str = Field(description="Creation timestamp")
    created_by: str = Field(description="Agent that created the artifact")
    references: List[str] = Field(description="References to other artifacts")


class ContextStore:
    """
    Central knowledge management system.
    
    Manages artifacts, context sharing between agents, and knowledge retrieval.
    Inspired by the orchestrator's context store pattern.
    """
    
    def __init__(self):
        self.artifacts: Dict[str, ContextArtifact] = {}
        self.artifact_counter = 0
        self.indices: Dict[str, List[str]] = {
            "by_type": {},
            "by_agent": {},
            "by_tag": {}
        }
    
    def store_artifact(
        self,
        artifact_type: str,
        title: str,
        content: str,
        source: str,
        created_by: str,
        relevance_score: float = 1.0,
        tags: Optional[List[str]] = None,
        references: Optional[List[str]] = None
    ) -> str:
        """Store a new knowledge artifact."""
        self.artifact_counter += 1
        artifact_id = f"artifact_{self.artifact_counter:04d}"
        
        artifact = ContextArtifact(
            artifact_id=artifact_id,
            artifact_type=artifact_type,
            title=title,
            content=content,
            source=source,
            relevance_score=relevance_score,
            tags=tags or [],
            created_at=datetime.now().isoformat(),
            created_by=created_by,
            references=references or []
        )
        
        self.artifacts[artifact_id] = artifact
        self._update_indices(artifact)
        return artifact_id
    
    def get_artifact(self, artifact_id: str) -> Optional[ContextArtifact]:
        """Retrieve an artifact by ID."""
        return self.artifacts.get(artifact_id)
    
    def search_artifacts(
        self,
        query: Optional[str] = None,
        artifact_type: Optional[str] = None,
        tags: Optional[List[str]] = None,
        min_relevance: float = 0.0,
        limit: int = 10
    ) -> List[ContextArtifact]:
        """Search for artifacts based on criteria."""
        results = []
        
        for artifact in self.artifacts.values():
            # Filter by type
            if artifact_type and artifact.artifact_type != artifact_type:
                continue
            
            # Filter by relevance
            if artifact.relevance_score < min_relevance:
                continue
            
            # Filter by tags
            if tags and not any(tag in artifact.tags for tag in tags):
                continue
            
            # Simple text search in title and content
            if query:
                search_text = f"{artifact.title} {artifact.content}".lower()
                if query.lower() not in search_text:
                    continue
            
            results.append(artifact)
        
        # Sort by relevance score (descending)
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results[:limit]
    
    def get_context_for_agent(
        self,
        agent_id: str,
        context_refs: List[str],
        limit: int = 5
    ) -> List[ContextArtifact]:
        """Get relevant context artifacts for an agent."""
        artifacts = []
        
        # Get explicitly referenced artifacts
        for ref in context_refs:
            if artifact := self.get_artifact(ref):
                artifacts.append(artifact)
        
        # Add recent high-relevance artifacts
        recent_artifacts = self.search_artifacts(
            min_relevance=0.7,
            limit=limit - len(artifacts)
        )
        artifacts.extend(recent_artifacts)
        
        return artifacts[:limit]
    
    def _update_indices(self, artifact: ContextArtifact):
        """Update search indices for an artifact."""
        # Index by type
        if artifact.artifact_type not in self.indices["by_type"]:
            self.indices["by_type"][artifact.artifact_type] = []
        self.indices["by_type"][artifact.artifact_type].append(artifact.artifact_id)
        
        # Index by creator
        if artifact.created_by not in self.indices["by_agent"]:
            self.indices["by_agent"][artifact.created_by] = []
        self.indices["by_agent"][artifact.created_by].append(artifact.artifact_id)
        
        # Index by tags
        for tag in artifact.tags:
            if tag not in self.indices["by_tag"]:
                self.indices["by_tag"][tag] = []
            self.indices["by_tag"][tag].append(artifact.artifact_id)
    
    def get_summary(self) -> str:
        """Get a summary of stored artifacts."""
        total = len(self.artifacts)
        by_type = {k: len(v) for k, v in self.indices["by_type"].items()}
        
        summary_lines = [
            f"Context Store Summary:",
            f"  Total artifacts: {total}",
            f"  By type: {dict(sorted(by_type.items()))}",
            f"  Recent artifacts: {total - max(0, total - 5)} of {total}"
        ]
        
        return "\n".join(summary_lines)