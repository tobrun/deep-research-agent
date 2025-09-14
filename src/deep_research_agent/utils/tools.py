"""
Common tools used across research agents.

This module provides tools for web search, content extraction,
and research utilities based on the patterns from the deep research course.
"""

import asyncio
import aiohttp
from datetime import datetime
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from loguru import logger

try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False
    logger.warning("Tavily not available. Web search will be limited.")

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False
    logger.warning("BeautifulSoup not available. HTML parsing will be limited.")


# ===== SEARCH TOOLS =====

class TavilySearchInput(BaseModel):
    """Input schema for Tavily search tool."""
    query: str = Field(description="Search query")
    max_results: int = Field(default=5, description="Maximum number of results")
    include_domains: Optional[List[str]] = Field(
        default=None, description="Domains to include in search"
    )
    exclude_domains: Optional[List[str]] = Field(
        default=None, description="Domains to exclude from search"
    )


class TavilySearchTool(BaseTool):
    """Web search tool using Tavily API."""

    name: str = "tavily_search"
    description: str = (
        "Search the web for current information on any topic. "
        "Returns relevant web pages with titles, URLs, and content snippets."
    )
    args_schema: type[BaseModel] = TavilySearchInput
    client: Any = Field(default=None, exclude=True)

    def __init__(self, api_key: Optional[str] = None, **kwargs):
        if not TAVILY_AVAILABLE:
            raise ImportError("Tavily not available. Install with: pip install tavily-python")

        client = TavilyClient(api_key=api_key)
        super().__init__(client=client, **kwargs)
    
    def _run(self, query: str, max_results: int = 5, **kwargs) -> str:
        """Execute search synchronously."""
        try:
            results = self.client.search(
                query=query,
                max_results=max_results,
                include_domains=kwargs.get("include_domains"),
                exclude_domains=kwargs.get("exclude_domains")
            )
            
            return self._format_results(results)
            
        except Exception as e:
            logger.error(f"Tavily search failed for query '{query}': {e}")
            return f"Search failed: {str(e)}"
    
    async def _arun(self, query: str, max_results: int = 5, **kwargs) -> str:
        """Execute search asynchronously."""
        return self._run(query, max_results, **kwargs)
    
    def _format_results(self, results: Dict[str, Any]) -> str:
        """Format search results for agent consumption."""
        if not results or "results" not in results:
            return "No search results found."
        
        formatted_results = ["=== SEARCH RESULTS ===\n"]
        
        for i, result in enumerate(results["results"], 1):
            title = result.get("title", "No Title")
            url = result.get("url", "No URL")
            content = result.get("content", "No content available")
            
            formatted_results.extend([
                f"{i}. **{title}**",
                f"   URL: {url}",
                f"   Content: {content[:300]}{'...' if len(content) > 300 else ''}",
                ""
            ])
        
        query_used = results.get("query", "Unknown query")
        formatted_results.append(f"Search query: {query_used}")
        
        return "\n".join(formatted_results)


# ===== CONTENT EXTRACTION TOOLS =====

class WebScrapingInput(BaseModel):
    """Input schema for web scraping tool."""
    url: str = Field(description="URL to scrape")
    extract_text_only: bool = Field(
        default=True, description="Whether to extract only text content"
    )


class WebScrapingTool(BaseTool):
    """Tool for extracting content from web pages."""

    name: str = "web_scraping"
    description: str = (
        "Extract content from a specific web page URL. "
        "Returns clean text content from the page."
    )
    args_schema: type[BaseModel] = WebScrapingInput
    
    async def _arun(self, url: str, extract_text_only: bool = True) -> str:
        """Extract content from URL asynchronously."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=30)) as response:
                    if response.status != 200:
                        return f"Failed to fetch {url}: HTTP {response.status}"
                    
                    content = await response.text()
                    
                    if extract_text_only and BS4_AVAILABLE:
                        soup = BeautifulSoup(content, 'html.parser')
                        
                        # Remove script and style elements
                        for script in soup(["script", "style"]):
                            script.decompose()
                        
                        # Extract text
                        text = soup.get_text()
                        
                        # Clean up whitespace
                        lines = (line.strip() for line in text.splitlines())
                        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                        text = ' '.join(chunk for chunk in chunks if chunk)
                        
                        return text[:2000] + "..." if len(text) > 2000 else text
                    
                    return content[:2000] + "..." if len(content) > 2000 else content
                    
        except Exception as e:
            logger.error(f"Web scraping failed for {url}: {e}")
            return f"Failed to scrape {url}: {str(e)}"
    
    def _run(self, url: str, extract_text_only: bool = True) -> str:
        """Execute scraping synchronously."""
        return asyncio.run(self._arun(url, extract_text_only))


# ===== ANALYSIS TOOLS =====

class ThinkInput(BaseModel):
    """Input schema for think tool."""
    thought: str = Field(description="Thought or reasoning to record")


class ThinkTool(BaseTool):
    """Tool for recording thoughts and reasoning during research."""

    name: str = "think"
    description: str = (
        "Record your thoughts, reasoning, or analysis. Use this to think through "
        "complex problems, plan next steps, or reflect on findings."
    )
    args_schema: type[BaseModel] = ThinkInput
    
    def _run(self, thought: str) -> str:
        """Record a thought."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        logger.debug(f"Think tool used: {thought[:100]}...")
        return f"[{timestamp}] Recorded thought: {thought}"
    
    async def _arun(self, thought: str) -> str:
        """Record a thought asynchronously."""
        return self._run(thought)


class SummarizeInput(BaseModel):
    """Input schema for summarization tool."""
    content: str = Field(description="Content to summarize")
    max_length: int = Field(default=200, description="Maximum summary length")
    focus: Optional[str] = Field(
        default=None, description="Specific aspect to focus on"
    )


class SummarizeTool(BaseTool):
    """Tool for summarizing content."""

    name: str = "summarize"
    description: str = (
        "Summarize long content into key points. Useful for processing "
        "lengthy documents or research findings."
    )
    args_schema: type[BaseModel] = SummarizeInput
    
    def _run(self, content: str, max_length: int = 200, focus: Optional[str] = None) -> str:
        """Summarize content."""
        if len(content) <= max_length:
            return content
        
        # Simple extractive summarization
        sentences = content.split('. ')
        
        if focus:
            # Filter sentences containing focus keywords
            focus_words = focus.lower().split()
            relevant_sentences = [
                s for s in sentences 
                if any(word in s.lower() for word in focus_words)
            ]
            sentences = relevant_sentences if relevant_sentences else sentences
        
        # Take first few sentences up to max_length
        summary_parts = []
        current_length = 0
        
        for sentence in sentences:
            if current_length + len(sentence) > max_length:
                break
            summary_parts.append(sentence)
            current_length += len(sentence)
        
        summary = '. '.join(summary_parts)
        if summary and not summary.endswith('.'):
            summary += '.'
        
        return summary or content[:max_length] + "..."
    
    async def _arun(self, content: str, max_length: int = 200, focus: Optional[str] = None) -> str:
        """Summarize content asynchronously."""
        return self._run(content, max_length, focus)


# ===== UTILITY FUNCTIONS =====

def get_today_str() -> str:
    """Get today's date as a string."""
    return datetime.now().strftime("%Y-%m-%d")


def create_default_tools(api_keys: Optional[Dict[str, str]] = None) -> List[BaseTool]:
    """Create a standard set of research tools."""
    api_keys = api_keys or {}
    tools = []
    
    # Add search tool if available
    if TAVILY_AVAILABLE:
        try:
            tavily_tool = TavilySearchTool(api_key=api_keys.get("tavily"))
            tools.append(tavily_tool)
        except Exception as e:
            logger.warning(f"Could not initialize Tavily search: {e}")
    
    # Add content extraction tools
    tools.extend([
        WebScrapingTool(),
        ThinkTool(),
        SummarizeTool()
    ])
    
    return tools


def validate_url(url: str) -> bool:
    """Validate if a string is a proper URL."""
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except Exception:
        return False


def extract_domain(url: str) -> Optional[str]:
    """Extract domain from URL."""
    try:
        return urlparse(url).netloc
    except Exception:
        return None


def clean_text(text: str, max_length: Optional[int] = None) -> str:
    """Clean and normalize text content."""
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Truncate if needed
    if max_length and len(text) > max_length:
        text = text[:max_length].rsplit(' ', 1)[0] + "..."
    
    return text