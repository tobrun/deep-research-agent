"""
Synthesis agent responsible for creating comprehensive final reports.

This agent takes research findings from multiple sources and synthesizes them
into well-structured, comprehensive reports with proper analysis and conclusions.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from loguru import logger

from deep_research_agent.agents.base import BaseAgent
from deep_research_agent.core.state import (
    AgentType,
    FinalReport,
    ResearchFindings
)
from deep_research_agent.utils.prompts import (
    get_system_prompt_for_agent,
    create_research_prompt
)


class SynthesisAgent(BaseAgent):
    """
    Agent specialized in synthesizing research findings into comprehensive reports.
    
    This agent is responsible for:
    1. Analyzing findings from multiple research streams
    2. Resolving conflicts and contradictions in information
    3. Creating coherent, well-structured reports
    4. Ensuring proper citation and source attribution
    5. Assessing overall research quality and completeness
    """
    
    def __init__(
        self,
        model_name: str = "openai:gpt-4.1",  # Use GPT-4 for synthesis
        max_tokens: int = 32000,
        **kwargs
    ):
        super().__init__(
            agent_type=AgentType.SYNTHESIZER,
            model_name=model_name,
            max_iterations=3,  # Synthesis should be focused
            max_tokens=max_tokens,
            **kwargs
        )
        
        # Synthesis-specific state
        self.synthesis_state = {
            "research_brief": "",
            "findings_analyzed": [],
            "conflicts_identified": [],
            "final_report": "",
            "quality_assessment": {},
            "synthesis_complete": False
        }
        
        logger.info(f"Initialized synthesis agent: {self.agent_id}")
    
    def get_system_prompt(self) -> str:
        """Get the system prompt for the synthesis agent."""
        return get_system_prompt_for_agent("synthesizer")
    
    async def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Synthesize research findings into a comprehensive final report.
        
        Args:
            input_data: Dictionary containing:
                - research_brief: Original research brief
                - findings: List of research findings to synthesize
                - metadata: Optional metadata about the research process
                
        Returns:
            Dictionary with final report and synthesis metadata
        """
        self.set_status(self.state["status"].IN_PROGRESS)
        
        try:
            research_brief = input_data.get("research_brief", "")
            findings = input_data.get("findings", [])
            metadata = input_data.get("metadata", {})
            
            if not research_brief:
                raise ValueError("Research brief is required for synthesis")
            
            if not findings:
                raise ValueError("Research findings are required for synthesis")
            
            # Store input data in synthesis state
            self.synthesis_state["research_brief"] = research_brief
            self.synthesis_state["findings_analyzed"] = findings
            
            # Perform synthesis
            synthesis_result = await self._synthesize_findings(
                research_brief, findings, metadata
            )
            
            self.set_status(self.state["status"].COMPLETED)
            
            logger.info(f"Synthesis agent {self.agent_id} completed report synthesis")
            return synthesis_result
            
        except Exception as e:
            logger.error(f"Synthesis agent {self.agent_id} failed: {e}")
            self.set_status(self.state["status"].FAILED)
            raise
    
    async def _synthesize_findings(
        self,
        research_brief: str,
        findings: List[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Synthesize research findings into a comprehensive report.
        
        Args:
            research_brief: Original research brief
            findings: Research findings from multiple sources
            metadata: Research process metadata
            
        Returns:
            Dictionary with synthesized report and analysis
        """
        logger.info(f"Starting synthesis of {len(findings)} research findings")
        
        # Step 1: Analyze and organize findings
        organized_findings = await self._organize_findings(findings)
        
        # Step 2: Identify conflicts and contradictions
        conflicts = await self._identify_conflicts(organized_findings)
        self.synthesis_state["conflicts_identified"] = conflicts
        
        # Step 3: Generate comprehensive final report
        final_report = await self._generate_final_report(
            research_brief, organized_findings, conflicts, metadata
        )
        
        # Step 4: Assess report quality
        quality_assessment = await self._assess_report_quality(final_report, findings)
        self.synthesis_state["quality_assessment"] = quality_assessment
        
        # Store synthesis artifact
        artifact_id = self.store_context_artifact(
            artifact_type="final_report",
            title="Synthesized Research Report",
            content=final_report,
            tags=["synthesis", "final_report", "complete"],
            relevance_score=1.0
        )
        
        self.synthesis_state["final_report"] = final_report
        self.synthesis_state["synthesis_complete"] = True
        
        return {
            "final_report": final_report,
            "organized_findings": organized_findings,
            "conflicts_identified": conflicts,
            "quality_assessment": quality_assessment,
            "synthesis_metadata": {
                "findings_processed": len(findings),
                "conflicts_found": len(conflicts),
                "report_length": len(final_report),
                "synthesis_date": datetime.now().isoformat()
            },
            "artifact_id": artifact_id,
            "synthesis_complete": True
        }
    
    async def _organize_findings(self, findings: List[Dict[str, Any]]) -> Dict[str, List[Dict]]:
        """
        Organize findings by themes and topics.
        
        Args:
            findings: Raw research findings
            
        Returns:
            Dictionary with organized findings by theme
        """
        logger.debug("Organizing research findings by themes")
        
        organized = {
            "primary_findings": [],
            "supporting_evidence": [],
            "methodology_notes": [],
            "citations": [],
            "metadata": []
        }
        
        for finding in findings:
            if isinstance(finding, dict):
                # Extract different types of information
                if "compressed_research" in finding:
                    organized["primary_findings"].append({
                        "topic": finding.get("research_topic", "Unknown"),
                        "content": finding["compressed_research"],
                        "confidence": finding.get("confidence_score", 0.5),
                        "source": finding.get("agent_id", "Unknown")
                    })
                
                if "citations" in finding:
                    organized["citations"].extend(finding["citations"])
                
                if "search_queries" in finding:
                    organized["methodology_notes"].append({
                        "type": "search_methodology",
                        "queries": finding["search_queries"],
                        "documents_analyzed": finding.get("documents_analyzed", [])
                    })
                
                # Extract raw notes as supporting evidence
                if "raw_notes" in finding:
                    for note in finding["raw_notes"]:
                        if len(note) > 50:  # Filter out very short notes
                            organized["supporting_evidence"].append({
                                "content": note[:500],  # Limit length
                                "source": finding.get("research_topic", "Unknown")
                            })
        
        logger.info(f"Organized findings: {len(organized['primary_findings'])} primary findings, "
                   f"{len(organized['citations'])} citations")
        
        return organized
    
    async def _identify_conflicts(self, organized_findings: Dict[str, List[Dict]]) -> List[Dict[str, Any]]:
        """
        Identify potential conflicts and contradictions in findings.
        
        Args:
            organized_findings: Organized research findings
            
        Returns:
            List of identified conflicts
        """
        logger.debug("Identifying conflicts in research findings")
        
        conflicts = []
        primary_findings = organized_findings.get("primary_findings", [])
        
        # Simple conflict detection based on topic similarity and content differences
        for i, finding1 in enumerate(primary_findings):
            for j, finding2 in enumerate(primary_findings[i+1:], i+1):
                # Check if findings are on similar topics
                topic1 = finding1.get("topic", "").lower()
                topic2 = finding2.get("topic", "").lower()
                
                # Simple similarity check (could be enhanced with NLP)
                if any(word in topic2 for word in topic1.split() if len(word) > 3):
                    content1 = finding1.get("content", "").lower()
                    content2 = finding2.get("content", "").lower()
                    
                    # Look for contradictory language patterns
                    contradictory_patterns = [
                        ("increase", "decrease"),
                        ("positive", "negative"),
                        ("effective", "ineffective"),
                        ("successful", "unsuccessful"),
                        ("agree", "disagree"),
                        ("support", "oppose")
                    ]
                    
                    for pattern1, pattern2 in contradictory_patterns:
                        if pattern1 in content1 and pattern2 in content2:
                            conflicts.append({
                                "type": "content_contradiction",
                                "finding1": finding1,
                                "finding2": finding2,
                                "pattern": f"{pattern1} vs {pattern2}",
                                "severity": "medium"
                            })
                            break
        
        if conflicts:
            logger.info(f"Identified {len(conflicts)} potential conflicts in findings")
        
        return conflicts
    
    async def _generate_final_report(
        self,
        research_brief: str,
        organized_findings: Dict[str, List[Dict]],
        conflicts: List[Dict[str, Any]],
        metadata: Dict[str, Any]
    ) -> str:
        """
        Generate the comprehensive final report.
        
        Args:
            research_brief: Original research brief
            organized_findings: Organized research findings
            conflicts: Identified conflicts
            metadata: Research process metadata
            
        Returns:
            Final synthesized report
        """
        logger.info("Generating comprehensive final report")
        
        # Prepare findings summary for prompt
        findings_summary = self._format_findings_for_prompt(organized_findings, conflicts)
        
        # Create final report prompt
        report_prompt = create_research_prompt(
            "final_report",
            research_brief=research_brief,
            findings=findings_summary
        )
        
        # Generate report with multiple iterations if needed
        report_content = await self._iterative_report_generation(report_prompt)
        
        return report_content
    
    async def _iterative_report_generation(self, initial_prompt: str) -> str:
        """
        Generate report through iterative refinement.
        
        Args:
            initial_prompt: Initial report generation prompt
            
        Returns:
            Refined final report
        """
        # First iteration: Generate initial report
        response = await self.invoke_model(
            [HumanMessage(content=initial_prompt)],
            use_tools=False
        )
        
        report_draft = response.content
        
        # Optional refinement iterations could be added here
        # For now, return the initial draft
        
        return report_draft
    
    def _format_findings_for_prompt(
        self,
        organized_findings: Dict[str, List[Dict]],
        conflicts: List[Dict[str, Any]]
    ) -> str:
        """Format organized findings for inclusion in prompts."""
        formatted_parts = []
        
        # Primary findings
        primary_findings = organized_findings.get("primary_findings", [])
        if primary_findings:
            formatted_parts.append("## Primary Research Findings")
            for finding in primary_findings:
                formatted_parts.extend([
                    f"**Topic**: {finding.get('topic', 'Unknown')}",
                    f"**Content**: {finding.get('content', 'No content')}",
                    f"**Confidence**: {finding.get('confidence', 0.5):.2f}",
                    f"**Source**: {finding.get('source', 'Unknown')}",
                    ""
                ])
        
        # Citations
        citations = organized_findings.get("citations", [])
        if citations:
            formatted_parts.append("## Sources and Citations")
            for citation in citations[:10]:  # Limit to first 10
                url = citation.get("url", "Unknown source")
                accessed = citation.get("accessed_at", "Unknown date")
                formatted_parts.append(f"- {url} (accessed: {accessed})")
            if len(citations) > 10:
                formatted_parts.append(f"... and {len(citations) - 10} more sources")
            formatted_parts.append("")
        
        # Methodology notes
        methodology = organized_findings.get("methodology_notes", [])
        if methodology:
            formatted_parts.append("## Research Methodology")
            for method in methodology:
                if method.get("type") == "search_methodology":
                    queries = method.get("queries", [])
                    docs = len(method.get("documents_analyzed", []))
                    formatted_parts.extend([
                        f"**Search Queries**: {', '.join(queries[:3])}{'...' if len(queries) > 3 else ''}",
                        f"**Documents Analyzed**: {docs}",
                        ""
                    ])
        
        # Conflicts
        if conflicts:
            formatted_parts.append("## Identified Conflicts and Contradictions")
            for conflict in conflicts:
                pattern = conflict.get("pattern", "Unknown pattern")
                severity = conflict.get("severity", "Unknown")
                formatted_parts.extend([
                    f"**Conflict**: {pattern} (Severity: {severity})",
                    f"**Finding 1**: {conflict.get('finding1', {}).get('topic', 'Unknown')}",
                    f"**Finding 2**: {conflict.get('finding2', {}).get('topic', 'Unknown')}",
                    ""
                ])
        
        return "\n".join(formatted_parts)
    
    async def _assess_report_quality(
        self,
        final_report: str,
        original_findings: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Assess the quality of the generated report.
        
        Args:
            final_report: The generated final report
            original_findings: Original research findings
            
        Returns:
            Quality assessment metrics
        """
        logger.debug("Assessing report quality")
        
        assessment = {
            "completeness_score": 0.0,
            "coherence_score": 0.0,
            "citation_coverage": 0.0,
            "length_adequacy": 0.0,
            "structure_quality": 0.0,
            "overall_score": 0.0
        }
        
        # Length adequacy (target: 1000-5000 words)
        word_count = len(final_report.split())
        if 1000 <= word_count <= 5000:
            assessment["length_adequacy"] = 1.0
        elif 500 <= word_count < 1000 or 5000 < word_count <= 7000:
            assessment["length_adequacy"] = 0.7
        else:
            assessment["length_adequacy"] = 0.4
        
        # Structure quality (check for standard sections)
        expected_sections = ["executive summary", "methodology", "findings", "conclusions"]
        sections_found = sum(1 for section in expected_sections 
                           if section in final_report.lower())
        assessment["structure_quality"] = sections_found / len(expected_sections)
        
        # Citation coverage (rough estimate)
        citation_indicators = ["source:", "http", "url:", "reference", "accessed"]
        citations_found = sum(1 for indicator in citation_indicators 
                             if indicator in final_report.lower())
        assessment["citation_coverage"] = min(1.0, citations_found / 5)  # Expect at least 5 citation indicators
        
        # Completeness (based on addressing original findings)
        findings_addressed = 0
        for finding in original_findings:
            topic = finding.get("research_topic", "")
            if topic and len(topic) > 5:
                # Simple check if topic is mentioned in report
                if topic.lower() in final_report.lower():
                    findings_addressed += 1
        
        if original_findings:
            assessment["completeness_score"] = findings_addressed / len(original_findings)
        
        # Coherence (simple check for transition words and structure)
        transition_words = ["however", "furthermore", "additionally", "moreover", "therefore", "consequently"]
        transitions_found = sum(1 for word in transition_words 
                               if word in final_report.lower())
        assessment["coherence_score"] = min(1.0, transitions_found / 3)  # Expect at least 3 transitions
        
        # Overall score (weighted average)
        weights = {
            "completeness_score": 0.3,
            "coherence_score": 0.2,
            "citation_coverage": 0.2,
            "length_adequacy": 0.15,
            "structure_quality": 0.15
        }
        
        assessment["overall_score"] = sum(
            assessment[metric] * weight 
            for metric, weight in weights.items()
        )
        
        logger.info(f"Report quality assessment: {assessment['overall_score']:.2f} overall score")
        
        return assessment
    
    async def synthesize_research(
        self,
        research_brief: str,
        findings: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Convenient method to synthesize research findings.
        
        Args:
            research_brief: Original research brief
            findings: Research findings to synthesize
            metadata: Optional research metadata
            
        Returns:
            Synthesis results with final report
        """
        return await self.process({
            "research_brief": research_brief,
            "findings": findings,
            "metadata": metadata or {}
        })
    
    def get_synthesis_summary(self) -> Dict[str, Any]:
        """Get a summary of the synthesis process."""
        return {
            "agent_id": self.agent_id,
            "status": self.state["status"].value,
            "synthesis_complete": self.synthesis_state["synthesis_complete"],
            "findings_processed": len(self.synthesis_state["findings_analyzed"]),
            "conflicts_identified": len(self.synthesis_state["conflicts_identified"]),
            "report_generated": bool(self.synthesis_state["final_report"]),
            "report_length": len(self.synthesis_state["final_report"]) if self.synthesis_state["final_report"] else 0,
            "quality_score": self.synthesis_state["quality_assessment"].get("overall_score", 0.0),
            "iterations_used": self.state["iterations"]
        }