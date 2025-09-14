"""
Configuration management for the deep research agent.

This module provides utilities for loading and managing configuration
from various sources including environment variables, config files, and defaults.
"""

import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class ModelConfig:
    """Configuration for language models."""
    scoping: str = "openai:gpt-4.1-mini-2025-04-14"
    supervisor: str = "openai:gpt-4.1-mini-2025-04-14"
    synthesis: str = "openai:gpt-4.1-mini-2025-04-14"
    researcher: str = "openai:gpt-4.1-mini-2025-04-14"
    
    # Model parameters
    max_tokens: int = 32000
    temperature: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "scoping": self.scoping,
            "supervisor": self.supervisor,
            "synthesis": self.synthesis,
            "researcher": self.researcher,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature
        }


@dataclass
class ResearchConfig:
    """Configuration for research process."""
    max_concurrent_researchers: int = 3
    max_research_iterations: int = 6
    research_timeout_minutes: int = 10
    enable_parallel_research: bool = True
    
    # Quality controls
    min_sources_required: int = 2
    min_confidence_threshold: float = 0.5
    citation_required: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_concurrent_researchers": self.max_concurrent_researchers,
            "max_research_iterations": self.max_research_iterations,
            "research_timeout_minutes": self.research_timeout_minutes,
            "enable_parallel_research": self.enable_parallel_research,
            "min_sources_required": self.min_sources_required,
            "min_confidence_threshold": self.min_confidence_threshold,
            "citation_required": self.citation_required
        }


@dataclass
class OutputConfig:
    """Configuration for output formatting."""
    default_format: str = "markdown"
    save_intermediate_results: bool = True
    enable_citations: bool = True
    include_metadata: bool = True
    
    # File handling
    output_directory: str = "./research_outputs"
    auto_save_reports: bool = False
    report_filename_pattern: str = "research_report_{session_id}_{timestamp}"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "default_format": self.default_format,
            "save_intermediate_results": self.save_intermediate_results,
            "enable_citations": self.enable_citations,
            "include_metadata": self.include_metadata,
            "output_directory": self.output_directory,
            "auto_save_reports": self.auto_save_reports,
            "report_filename_pattern": self.report_filename_pattern
        }


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    log_to_file: bool = True
    log_file_path: str = "./logs/deep_research.log"
    enable_tracing: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "level": self.level,
            "log_to_file": self.log_to_file,
            "log_file_path": self.log_file_path,
            "enable_tracing": self.enable_tracing
        }


@dataclass
class DeepResearchConfig:
    """Main configuration class for the deep research agent."""
    api_keys: Dict[str, str] = field(default_factory=dict)
    models: ModelConfig = field(default_factory=ModelConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    # Development settings
    debug: bool = False
    development_mode: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert entire configuration to dictionary."""
        return {
            "api_keys": self.api_keys,
            "models": self.models.to_dict(),
            "research": self.research.to_dict(),
            "output": self.output.to_dict(),
            "logging": self.logging.to_dict(),
            "debug": self.debug,
            "development_mode": self.development_mode
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DeepResearchConfig':
        """Create configuration from dictionary."""
        config = cls()
        
        # Load API keys
        if "api_keys" in data:
            config.api_keys = data["api_keys"]
        
        # Load model config
        if "models" in data:
            model_data = data["models"]
            config.models = ModelConfig(
                scoping=model_data.get("scoping", config.models.scoping),
                supervisor=model_data.get("supervisor", config.models.supervisor),
                synthesis=model_data.get("synthesis", config.models.synthesis),
                researcher=model_data.get("researcher", config.models.researcher),
                max_tokens=model_data.get("max_tokens", config.models.max_tokens),
                temperature=model_data.get("temperature", config.models.temperature)
            )
        
        # Load research config
        if "research" in data:
            research_data = data["research"]
            config.research = ResearchConfig(
                max_concurrent_researchers=research_data.get("max_concurrent_researchers", config.research.max_concurrent_researchers),
                max_research_iterations=research_data.get("max_research_iterations", config.research.max_research_iterations),
                research_timeout_minutes=research_data.get("research_timeout_minutes", config.research.research_timeout_minutes),
                enable_parallel_research=research_data.get("enable_parallel_research", config.research.enable_parallel_research),
                min_sources_required=research_data.get("min_sources_required", config.research.min_sources_required),
                min_confidence_threshold=research_data.get("min_confidence_threshold", config.research.min_confidence_threshold),
                citation_required=research_data.get("citation_required", config.research.citation_required)
            )
        
        # Load output config
        if "output" in data:
            output_data = data["output"]
            config.output = OutputConfig(
                default_format=output_data.get("default_format", config.output.default_format),
                save_intermediate_results=output_data.get("save_intermediate_results", config.output.save_intermediate_results),
                enable_citations=output_data.get("enable_citations", config.output.enable_citations),
                include_metadata=output_data.get("include_metadata", config.output.include_metadata),
                output_directory=output_data.get("output_directory", config.output.output_directory),
                auto_save_reports=output_data.get("auto_save_reports", config.output.auto_save_reports),
                report_filename_pattern=output_data.get("report_filename_pattern", config.output.report_filename_pattern)
            )
        
        # Load logging config
        if "logging" in data:
            logging_data = data["logging"]
            config.logging = LoggingConfig(
                level=logging_data.get("level", config.logging.level),
                log_to_file=logging_data.get("log_to_file", config.logging.log_to_file),
                log_file_path=logging_data.get("log_file_path", config.logging.log_file_path),
                enable_tracing=logging_data.get("enable_tracing", config.logging.enable_tracing)
            )
        
        # Load development settings
        config.debug = data.get("debug", config.debug)
        config.development_mode = data.get("development_mode", config.development_mode)
        
        return config


class ConfigManager:
    """Manager for loading and saving configuration."""
    
    def __init__(self, config_file: Optional[Union[str, Path]] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_file: Path to configuration file
        """
        self.config_file = Path(config_file) if config_file else None
        self.config = DeepResearchConfig()
    
    def load_from_env(self) -> None:
        """Load configuration from environment variables."""
        logger.debug("Loading configuration from environment variables")
        
        # API Keys
        if openai_key := os.getenv("OPENAI_API_KEY"):
            self.config.api_keys["openai"] = openai_key
        
        if anthropic_key := os.getenv("ANTHROPIC_API_KEY"):
            self.config.api_keys["anthropic"] = anthropic_key
        
        if tavily_key := os.getenv("TAVILY_API_KEY"):
            self.config.api_keys["tavily"] = tavily_key
        
        # Model configuration - use MASTER_MODEL as fallback for all agents
        master_model = os.getenv("MASTER_MODEL", "openai:gpt-4.1-mini-2025-04-14")

        # Apply master model to all agents first, then check for specific overrides
        self.config.models.scoping = os.getenv("SCOPING_MODEL", master_model)
        self.config.models.supervisor = os.getenv("SUPERVISOR_MODEL", master_model)
        self.config.models.synthesis = os.getenv("SYNTHESIS_MODEL", master_model)
        self.config.models.researcher = os.getenv("RESEARCHER_MODEL", master_model)
        
        # Research configuration
        if max_concurrent := os.getenv("MAX_CONCURRENT_RESEARCHERS"):
            try:
                self.config.research.max_concurrent_researchers = int(max_concurrent)
            except ValueError:
                logger.warning(f"Invalid MAX_CONCURRENT_RESEARCHERS value: {max_concurrent}")
        
        if max_iterations := os.getenv("MAX_RESEARCH_ITERATIONS"):
            try:
                self.config.research.max_research_iterations = int(max_iterations)
            except ValueError:
                logger.warning(f"Invalid MAX_RESEARCH_ITERATIONS value: {max_iterations}")
        
        # Output configuration
        if output_format := os.getenv("OUTPUT_FORMAT"):
            self.config.output.default_format = output_format
        
        if enable_citations := os.getenv("ENABLE_CITATIONS"):
            self.config.output.enable_citations = enable_citations.lower() == "true"
        
        # Logging configuration
        if log_level := os.getenv("LOG_LEVEL"):
            self.config.logging.level = log_level
        
        if log_to_file := os.getenv("LOG_TO_FILE"):
            self.config.logging.log_to_file = log_to_file.lower() == "true"
        
        if log_file_path := os.getenv("LOG_FILE_PATH"):
            self.config.logging.log_file_path = log_file_path
        
        # Development settings
        if debug := os.getenv("DEBUG"):
            self.config.debug = debug.lower() == "true"
        
        if enable_tracing := os.getenv("ENABLE_TRACING"):
            self.config.logging.enable_tracing = enable_tracing.lower() == "true"
    
    def load_from_file(self, file_path: Optional[Union[str, Path]] = None) -> None:
        """
        Load configuration from file.
        
        Args:
            file_path: Path to configuration file (uses self.config_file if not provided)
        """
        if file_path:
            config_path = Path(file_path)
        elif self.config_file:
            config_path = self.config_file
        else:
            logger.debug("No configuration file specified")
            return
        
        if not config_path.exists():
            logger.debug(f"Configuration file not found: {config_path}")
            return
        
        logger.debug(f"Loading configuration from: {config_path}")
        
        try:
            with open(config_path, 'r') as f:
                if config_path.suffix.lower() in ['.yaml', '.yml']:
                    data = yaml.safe_load(f)
                elif config_path.suffix.lower() == '.json':
                    data = json.load(f)
                else:
                    logger.warning(f"Unsupported config file format: {config_path.suffix}")
                    return
            
            self.config = DeepResearchConfig.from_dict(data)
            logger.info(f"Configuration loaded from: {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration from {config_path}: {e}")
    
    def save_to_file(self, file_path: Optional[Union[str, Path]] = None) -> None:
        """
        Save configuration to file.
        
        Args:
            file_path: Path to save configuration file (uses self.config_file if not provided)
        """
        if file_path:
            config_path = Path(file_path)
        elif self.config_file:
            config_path = self.config_file
        else:
            raise ValueError("No configuration file path specified")
        
        # Ensure directory exists
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.debug(f"Saving configuration to: {config_path}")
        
        try:
            data = self.config.to_dict()
            
            with open(config_path, 'w') as f:
                if config_path.suffix.lower() in ['.yaml', '.yml']:
                    yaml.dump(data, f, default_flow_style=False, indent=2)
                elif config_path.suffix.lower() == '.json':
                    json.dump(data, f, indent=2)
                else:
                    # Default to JSON
                    json.dump(data, f, indent=2)
            
            logger.info(f"Configuration saved to: {config_path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration to {config_path}: {e}")
    
    def get_config(self) -> DeepResearchConfig:
        """Get the current configuration."""
        return self.config
    
    def set_config(self, config: DeepResearchConfig) -> None:
        """Set the configuration."""
        self.config = config


def load_config(
    config_file: Optional[Union[str, Path]] = None,
    load_from_env: bool = True
) -> DeepResearchConfig:
    """
    Load configuration from multiple sources.
    
    Args:
        config_file: Optional path to configuration file
        load_from_env: Whether to load from environment variables
        
    Returns:
        Loaded configuration
    """
    manager = ConfigManager(config_file)
    
    # Load from environment first (as defaults)
    if load_from_env:
        manager.load_from_env()
    
    # Load from file (overrides environment)
    if config_file:
        manager.load_from_file()
    
    return manager.get_config()


def create_default_config_file(file_path: Union[str, Path]) -> None:
    """
    Create a default configuration file.
    
    Args:
        file_path: Path where to create the configuration file
    """
    config = DeepResearchConfig()
    manager = ConfigManager(file_path)
    manager.set_config(config)
    manager.save_to_file()
    
    logger.info(f"Default configuration file created at: {file_path}")


def validate_config(config: DeepResearchConfig) -> List[str]:
    """
    Validate configuration and return list of issues.
    
    Args:
        config: Configuration to validate
        
    Returns:
        List of validation issues (empty if valid)
    """
    issues = []
    
    # Check API keys
    if not config.api_keys:
        issues.append("No API keys configured")
    
    required_keys = ["openai"]
    missing_keys = [key for key in required_keys if key not in config.api_keys]
    if missing_keys:
        issues.append(f"Missing API keys: {', '.join(missing_keys)}")
    
    # Validate research configuration
    if config.research.max_concurrent_researchers < 1:
        issues.append("max_concurrent_researchers must be at least 1")
    
    if config.research.max_research_iterations < 1:
        issues.append("max_research_iterations must be at least 1")
    
    if config.research.research_timeout_minutes < 1:
        issues.append("research_timeout_minutes must be at least 1")
    
    if not (0.0 <= config.research.min_confidence_threshold <= 1.0):
        issues.append("min_confidence_threshold must be between 0.0 and 1.0")
    
    # Validate output configuration
    valid_formats = ["markdown", "json", "text"]
    if config.output.default_format not in valid_formats:
        issues.append(f"default_format must be one of: {', '.join(valid_formats)}")
    
    # Validate logging configuration
    valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    if config.logging.level.upper() not in valid_levels:
        issues.append(f"logging level must be one of: {', '.join(valid_levels)}")
    
    return issues