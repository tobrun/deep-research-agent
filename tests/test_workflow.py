"""
Integration tests for the deep research workflow.

This module contains tests for the complete research workflow orchestration.
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock

from deep_research_agent.core.workflow import DeepResearchWorkflow
from deep_research_agent.core.state import ResearchPhase
from langchain_core.messages import HumanMessage


class TestDeepResearchWorkflow:
    """Test cases for the complete research workflow."""
    
    @pytest.fixture
    def workflow(self):
        """Create a workflow instance for testing."""
        # Mock external dependencies
        api_keys = {"tavily": "mock_key"}
        model_config = {
            "scoping": "mock:model",
            "supervisor": "mock:model",
            "synthesis": "mock:model"
        }
        research_config = {
            "max_concurrent_researchers": 2
        }
        
        with patch('deep_research_agent.agents.scoping.ScopingAgent') as mock_scoping, \
             patch('deep_research_agent.agents.supervisor.SupervisorAgent') as mock_supervisor, \
             patch('deep_research_agent.agents.synthesis.SynthesisAgent') as mock_synthesis:
            
            workflow = DeepResearchWorkflow(
                api_keys=api_keys,
                model_config=model_config,
                research_config=research_config
            )
            
            # Store mocks for later use
            workflow._mock_scoping = mock_scoping.return_value
            workflow._mock_supervisor = mock_supervisor.return_value
            workflow._mock_synthesis = mock_synthesis.return_value
            
            return workflow
    
    def test_workflow_initialization(self, workflow):
        """Test that workflow initializes properly."""
        assert workflow.api_keys["tavily"] == "mock_key"
        assert workflow.model_config["scoping"] == "mock:model"
        assert workflow.research_config["max_concurrent_researchers"] == 2
        assert workflow.workflow is not None
    
    def test_needs_clarification_routing(self, workflow):
        """Test the clarification routing logic."""
        # Test when clarification is needed
        state_needs_clarification = {"clarification_needed": True}
        result = workflow._needs_clarification(state_needs_clarification)
        assert result == "clarify"
        
        # Test when clarification is not needed
        state_no_clarification = {"clarification_needed": False}
        result = workflow._needs_clarification(state_no_clarification)
        assert result == "proceed"
    
    @pytest.mark.asyncio
    async def test_clarify_user_node_no_clarification(self, workflow):
        """Test clarification node when no clarification is needed."""
        state = {
            "messages": [HumanMessage(content="Research AI trends")],
            "clarification_needed": False
        }
        
        # Mock scoping agent response
        workflow._mock_scoping.process = AsyncMock(return_value={
            "need_clarification": False,
            "question": "",
            "verification": "Proceeding with AI trends research"
        })
        
        result = await workflow._clarify_user_node(state)
        
        assert result["current_phase"] == ResearchPhase.SCOPING
        assert not result["clarification_needed"]
        assert len(result["messages"]) == 1
        assert "Proceeding" in result["messages"][0].content
    
    @pytest.mark.asyncio
    async def test_clarify_user_node_needs_clarification(self, workflow):
        """Test clarification node when clarification is needed."""
        state = {
            "messages": [HumanMessage(content="Research AI")],
            "clarification_needed": True
        }
        
        # Mock scoping agent response
        workflow._mock_scoping.process = AsyncMock(return_value={
            "need_clarification": True,
            "question": "What specific aspects of AI would you like to research?",
            "verification": ""
        })
        
        result = await workflow._clarify_user_node(state)
        
        assert result["current_phase"] == ResearchPhase.SCOPING
        assert result["clarification_needed"]
        assert "specific aspects" in result["messages"][0].content
    
    @pytest.mark.asyncio
    async def test_generate_brief_node(self, workflow):
        """Test research brief generation node."""
        state = {
            "messages": [HumanMessage(content="Research climate change impacts")],
            "intermediate_results": {}
        }
        
        # Mock scoping agent response
        workflow._mock_scoping.process = AsyncMock(return_value={
            "research_brief": "Comprehensive analysis of climate change impacts on global ecosystems",
            "research_areas": ["Environmental impact", "Economic consequences"],
            "key_questions": ["How is climate changing?", "What are the impacts?"]
        })
        
        result = await workflow._generate_brief_node(state)
        
        assert result["current_phase"] == ResearchPhase.PLANNING
        assert "climate change impacts" in result["research_brief"]
        assert "research_areas" in result["intermediate_results"]
        assert len(result["intermediate_results"]["key_questions"]) == 2
    
    @pytest.mark.asyncio
    async def test_coordinate_research_node(self, workflow):
        """Test research coordination node."""
        state = {
            "research_brief": "Research AI applications in healthcare",
            "intermediate_results": {},
            "total_iterations": 0
        }
        
        # Mock supervisor agent response
        mock_findings = [
            {
                "topic": "Medical AI",
                "finding": {"compressed_research": "AI is revolutionizing medical diagnosis"}
            }
        ]
        
        workflow._mock_supervisor.process = AsyncMock(return_value={
            "all_findings": mock_findings,
            "research_notes": ["Note about medical AI"],
            "tasks_completed": 3,
            "iterations_used": 5
        })
        
        result = await workflow._coordinate_research_node(state)
        
        assert result["current_phase"] == ResearchPhase.RESEARCH
        assert len(result["research_notes"]) == 1
        assert result["intermediate_results"]["findings_count"] == 1
        assert result["intermediate_results"]["research_tasks_completed"] == 3
        assert result["total_iterations"] == 5
    
    @pytest.mark.asyncio
    async def test_synthesize_report_node(self, workflow):
        """Test report synthesis node."""
        mock_findings = [
            {
                "topic": "AI Healthcare",
                "finding": {"compressed_research": "AI transforms healthcare"}
            }
        ]
        
        state = {
            "research_brief": "AI in healthcare research",
            "research_notes": ["Research note 1"],
            "intermediate_results": {
                "coordination_result": {
                    "all_findings": mock_findings
                }
            },
            "total_iterations": 5
        }
        
        # Mock synthesis agent response
        workflow._mock_synthesis.process = AsyncMock(return_value={
            "final_report": "# AI in Healthcare Report\n\nAI is transforming healthcare...",
            "quality_assessment": {"overall_score": 0.85},
            "synthesis_complete": True
        })
        
        result = await workflow._synthesize_report_node(state)
        
        assert result["current_phase"] == ResearchPhase.COMPLETE
        assert "AI in Healthcare Report" in result["final_report"]
        assert result["intermediate_results"]["report_quality_score"] == 0.85
        assert "final_report_tokens" in result["token_usage"]
    
    @pytest.mark.asyncio
    async def test_run_research_success(self, workflow):
        """Test successful end-to-end research workflow."""
        query = "What are the latest developments in quantum computing?"
        
        # Mock all agent responses
        workflow._mock_scoping.process = AsyncMock(side_effect=[
            {
                "need_clarification": False,
                "question": "",
                "verification": "Proceeding with quantum computing research"
            },
            {
                "research_brief": "Comprehensive analysis of quantum computing developments",
                "research_areas": ["Hardware advances", "Software developments"],
                "key_questions": ["What are the latest breakthroughs?"]
            }
        ])
        
        workflow._mock_supervisor.process = AsyncMock(return_value={
            "all_findings": [
                {
                    "topic": "Quantum Hardware",
                    "finding": {"compressed_research": "New quantum processors developed"}
                }
            ],
            "research_notes": ["Quantum computing is advancing rapidly"],
            "tasks_completed": 2,
            "iterations_used": 4
        })
        
        workflow._mock_synthesis.process = AsyncMock(return_value={
            "final_report": "# Quantum Computing Report\n\nQuantum computing is evolving...",
            "quality_assessment": {"overall_score": 0.9},
            "synthesis_complete": True
        })
        
        result = await workflow.run_research(query)
        
        assert result["success"]
        assert result["user_query"] == query
        assert "Quantum Computing Report" in result["final_report"]
        assert result["research_phase"] == ResearchPhase.COMPLETE
        assert result["total_iterations"] == 4
        assert "session_id" in result
        assert result["session_id"].startswith("research_")
    
    @pytest.mark.asyncio
    async def test_run_research_with_error(self, workflow):
        """Test workflow with error handling."""
        query = "Research AI"
        
        # Mock scoping agent to raise an error
        workflow._mock_scoping.process = AsyncMock(side_effect=Exception("Model unavailable"))
        
        result = await workflow.run_research(query)
        
        assert not result["success"]
        assert "error" in result
        assert "Model unavailable" in result["error"]
        assert result["user_query"] == query
        assert "session_id" in result
    
    def test_create_fallback_report(self, workflow):
        """Test fallback report creation."""
        state = {
            "research_brief": "Test research brief",
            "research_notes": ["Note 1", "Note 2"],
            "total_iterations": 3
        }
        
        fallback_report = workflow._create_fallback_report(state, "Test error")
        
        assert "Research Report (Generated with Limited Data)" in fallback_report
        assert "Test research brief" in fallback_report
        assert "Test error" in fallback_report
        assert "Available Research Notes" in fallback_report
    
    def test_get_workflow_status(self, workflow):
        """Test workflow status reporting."""
        status = workflow.get_workflow_status()
        
        assert "agents_initialized" in status
        assert "workflow_compiled" in status
        assert "context_store_artifacts" in status
        assert status["agents_initialized"]["scoping"]
        assert status["agents_initialized"]["supervisor"]
        assert status["agents_initialized"]["synthesis"]


class TestWorkflowErrorHandling:
    """Test error handling in the workflow."""
    
    @pytest.fixture
    def workflow_with_errors(self):
        """Create a workflow that will generate errors."""
        # Don't mock agents to test real error conditions
        return DeepResearchWorkflow()
    
    @pytest.mark.asyncio
    async def test_clarify_user_node_error_handling(self, workflow_with_errors):
        """Test error handling in clarification node."""
        state = {
            "messages": [HumanMessage(content="Test query")]
        }
        
        # This should handle the error gracefully
        result = await workflow_with_errors._clarify_user_node(state)
        
        assert result["current_phase"] == ResearchPhase.SCOPING
        assert not result["clarification_needed"]
        assert "available information" in result["messages"][0].content
    
    @pytest.mark.asyncio
    async def test_generate_brief_node_error_handling(self, workflow_with_errors):
        """Test error handling in brief generation node."""
        state = {
            "messages": [HumanMessage(content="Test query")],
            "user_query": "Test topic",
            "intermediate_results": {}
        }
        
        # This should create a fallback brief
        result = await workflow_with_errors._generate_brief_node(state)
        
        assert result["current_phase"] == ResearchPhase.PLANNING
        assert "Test topic" in result["research_brief"]
        assert "brief_generation_error" in result["intermediate_results"]