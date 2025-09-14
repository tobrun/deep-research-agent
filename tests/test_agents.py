"""
Test suite for research agents.

This module contains unit tests for individual agents in the deep research system.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch

from deep_research_agent.agents.scoping import ScopingAgent
from deep_research_agent.agents.researcher import ResearchAgent
from deep_research_agent.agents.supervisor import SupervisorAgent
from deep_research_agent.agents.synthesis import SynthesisAgent
from deep_research_agent.core.state import ContextStore, AgentType
from langchain_core.messages import HumanMessage


class TestScopingAgent:
    """Test cases for the ScopingAgent."""
    
    @pytest.fixture
    def scoping_agent(self):
        """Create a scoping agent for testing."""
        context_store = ContextStore()
        return ScopingAgent(context_store=context_store)
    
    @pytest.mark.asyncio
    async def test_scoping_agent_initialization(self, scoping_agent):
        """Test that scoping agent initializes properly."""
        assert scoping_agent.agent_type == AgentType.SCOPING
        assert scoping_agent.agent_id.startswith("scoping_")
        assert scoping_agent.context_store is not None
    
    @pytest.mark.asyncio
    async def test_clarify_requirements_no_clarification_needed(self, scoping_agent):
        """Test clarification when no clarification is needed."""
        messages = [HumanMessage(content="Research the latest trends in artificial intelligence")]
        
        # Mock the model response
        with patch.object(scoping_agent, 'invoke_model') as mock_invoke:
            mock_response = Mock()
            mock_response.content = """
            {
                "need_clarification": false,
                "question": "",
                "verification": "I have sufficient information to proceed with research on AI trends."
            }
            """
            mock_invoke.return_value = mock_response
            
            result = await scoping_agent._clarify_requirements(messages)
            
            assert not result["need_clarification"]
            assert result["verification"]
            assert "analysis_complete" in result
    
    @pytest.mark.asyncio
    async def test_clarify_requirements_clarification_needed(self, scoping_agent):
        """Test clarification when clarification is needed."""
        messages = [HumanMessage(content="Research AI")]
        
        # Mock the model response
        with patch.object(scoping_agent, 'invoke_model') as mock_invoke:
            mock_response = Mock()
            mock_response.content = """
            {
                "need_clarification": true,
                "question": "Could you specify what aspects of AI you'd like to research?",
                "verification": ""
            }
            """
            mock_invoke.return_value = mock_response
            
            result = await scoping_agent._clarify_requirements(messages)
            
            assert result["need_clarification"]
            assert "aspects of AI" in result["question"]
            assert result["analysis_complete"]
    
    @pytest.mark.asyncio
    async def test_generate_research_brief(self, scoping_agent):
        """Test research brief generation."""
        messages = [HumanMessage(content="Research the impact of AI on healthcare")]
        
        # Mock the model response
        with patch.object(scoping_agent, 'invoke_model') as mock_invoke:
            mock_response = Mock()
            mock_response.content = """
            **Research Objectives**: Analyze AI impact on healthcare
            
            **Key Questions**:
            - How is AI being used in medical diagnosis?
            - What are the benefits and risks?
            - What does the future hold?
            
            **Research Areas**:
            - Medical imaging AI
            - Drug discovery
            - Patient care automation
            """
            mock_invoke.return_value = mock_response
            
            result = await scoping_agent._generate_research_brief(messages)
            
            assert result["generation_complete"]
            assert "research_brief" in result
            assert "key_questions" in result
            assert len(result["key_questions"]) > 0


class TestResearchAgent:
    """Test cases for the ResearchAgent."""
    
    @pytest.fixture
    def research_agent(self):
        """Create a research agent for testing."""
        context_store = ContextStore()
        # Mock tools to avoid external dependencies
        with patch('deep_research_agent.utils.tools.create_default_tools') as mock_tools:
            mock_tools.return_value = []
            return ResearchAgent(context_store=context_store)
    
    @pytest.mark.asyncio
    async def test_research_agent_initialization(self, research_agent):
        """Test that research agent initializes properly."""
        assert research_agent.agent_type == AgentType.RESEARCHER
        assert research_agent.agent_id.startswith("researcher_")
        assert research_agent.max_iterations == 6
    
    @pytest.mark.asyncio
    async def test_process_missing_topic(self, research_agent):
        """Test processing with missing research topic."""
        with pytest.raises(ValueError, match="Research topic is required"):
            await research_agent.process({})
    
    @pytest.mark.asyncio
    async def test_finalize_research(self, research_agent):
        """Test research finalization."""
        # Set up research state
        research_agent.research_state.update({
            "research_topic": "Test Topic",
            "search_queries": ["query1", "query2"],
            "documents_analyzed": ["doc1.com", "doc2.com"],
            "citations": [{"url": "doc1.com", "accessed_at": "2023-01-01"}],
            "raw_notes": ["note1", "note2"]
        })
        
        # Mock the compression
        with patch.object(research_agent, 'invoke_model') as mock_invoke:
            mock_response = Mock()
            mock_response.content = "Compressed research findings about Test Topic"
            mock_invoke.return_value = mock_response
            
            result = await research_agent._finalize_research()
            
            assert result["research_complete"]
            assert result["research_topic"] == "Test Topic"
            assert result["compressed_research"]
            assert len(result["search_queries"]) == 2
            assert len(result["documents_analyzed"]) == 2


class TestSupervisorAgent:
    """Test cases for the SupervisorAgent."""
    
    @pytest.fixture
    def supervisor_agent(self):
        """Create a supervisor agent for testing."""
        context_store = ContextStore()
        # Mock research agents to avoid complexity
        with patch.object(SupervisorAgent, '_initialize_research_agents'):
            supervisor = SupervisorAgent(context_store=context_store)
            supervisor.research_agents = []  # Empty for testing
            return supervisor
    
    @pytest.mark.asyncio
    async def test_supervisor_agent_initialization(self, supervisor_agent):
        """Test that supervisor agent initializes properly."""
        assert supervisor_agent.agent_type == AgentType.SUPERVISOR
        assert supervisor_agent.agent_id.startswith("supervisor_")
        assert supervisor_agent.max_concurrent_researchers == 3
    
    def test_mark_research_complete(self, supervisor_agent):
        """Test marking research as complete."""
        reason = "All research objectives have been met"
        result = supervisor_agent._mark_research_complete(reason)
        
        assert supervisor_agent.supervisor_state["research_complete"]
        assert supervisor_agent.supervisor_state["completion_reason"] == reason
        assert reason in result


class TestSynthesisAgent:
    """Test cases for the SynthesisAgent."""
    
    @pytest.fixture
    def synthesis_agent(self):
        """Create a synthesis agent for testing."""
        context_store = ContextStore()
        return SynthesisAgent(context_store=context_store)
    
    @pytest.mark.asyncio
    async def test_synthesis_agent_initialization(self, synthesis_agent):
        """Test that synthesis agent initializes properly."""
        assert synthesis_agent.agent_type == AgentType.SYNTHESIZER
        assert synthesis_agent.agent_id.startswith("synthesizer_")
    
    def test_organize_findings(self, synthesis_agent):
        """Test findings organization."""
        findings = [
            {
                "research_topic": "AI in Healthcare",
                "compressed_research": "AI is transforming healthcare through...",
                "citations": [{"url": "example.com", "accessed_at": "2023-01-01"}],
                "search_queries": ["AI healthcare", "medical AI"],
                "confidence_score": 0.8
            },
            {
                "research_topic": "Machine Learning Applications",
                "compressed_research": "ML applications include...",
                "citations": [{"url": "example2.com", "accessed_at": "2023-01-02"}],
                "raw_notes": ["Note about ML applications"]
            }
        ]
        
        organized = asyncio.run(synthesis_agent._organize_findings(findings))
        
        assert "primary_findings" in organized
        assert "citations" in organized
        assert "methodology_notes" in organized
        assert len(organized["primary_findings"]) == 2
        assert len(organized["citations"]) == 2
    
    def test_assess_report_quality(self, synthesis_agent):
        """Test report quality assessment."""
        report = """
        # Executive Summary
        This report analyzes AI trends in healthcare.
        
        ## Methodology
        We conducted comprehensive research using multiple sources.
        
        ## Findings
        AI is transforming healthcare through various applications.
        
        ## Conclusions
        Therefore, AI will continue to grow in importance.
        
        Sources: http://example.com, accessed 2023-01-01
        """
        
        findings = [{"research_topic": "AI healthcare"}]
        
        assessment = asyncio.run(synthesis_agent._assess_report_quality(report, findings))
        
        assert "overall_score" in assessment
        assert "completeness_score" in assessment
        assert "structure_quality" in assessment
        assert 0 <= assessment["overall_score"] <= 1


class TestContextStore:
    """Test cases for the ContextStore."""
    
    @pytest.fixture
    def context_store(self):
        """Create a context store for testing."""
        return ContextStore()
    
    def test_store_artifact(self, context_store):
        """Test storing an artifact."""
        artifact_id = context_store.store_artifact(
            artifact_type="test",
            title="Test Artifact",
            content="Test content",
            source="test_source",
            created_by="test_agent",
            tags=["test", "artifact"]
        )
        
        assert artifact_id.startswith("artifact_")
        assert len(context_store.artifacts) == 1
        
        artifact = context_store.get_artifact(artifact_id)
        assert artifact is not None
        assert artifact.title == "Test Artifact"
        assert artifact.content == "Test content"
        assert "test" in artifact.tags
    
    def test_search_artifacts(self, context_store):
        """Test searching artifacts."""
        # Store multiple artifacts
        context_store.store_artifact(
            artifact_type="research", title="AI Research", content="AI content",
            source="test", created_by="agent1", tags=["ai", "research"]
        )
        context_store.store_artifact(
            artifact_type="finding", title="Healthcare Finding", content="Healthcare data",
            source="test", created_by="agent2", tags=["healthcare", "finding"]
        )
        
        # Search by query
        results = context_store.search_artifacts(query="ai", limit=10)
        assert len(results) == 1
        assert results[0].title == "AI Research"
        
        # Search by tags
        results = context_store.search_artifacts(tags=["healthcare"], limit=10)
        assert len(results) == 1
        assert results[0].title == "Healthcare Finding"
        
        # Search by type
        results = context_store.search_artifacts(artifact_type="research", limit=10)
        assert len(results) == 1
    
    def test_get_summary(self, context_store):
        """Test getting context store summary."""
        # Add some artifacts
        context_store.store_artifact("test", "Test 1", "Content 1", "source", "agent")
        context_store.store_artifact("research", "Test 2", "Content 2", "source", "agent")
        
        summary = context_store.get_summary()
        
        assert "Total artifacts: 2" in summary
        assert "test" in summary
        assert "research" in summary