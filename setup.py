from setuptools import setup, find_packages

setup(
    name="deep-research-agent",
    version="0.1.0",
    description="A multi-agent deep research system using LangGraph",
    author="Deep Research Team",
    author_email="research@example.com",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "langgraph>=0.2.50",
        "langchain>=0.3.0",
        "langchain-core>=0.3.0",
        "langchain-community>=0.3.0",
        "langchain-openai>=0.2.0",
        "langchain-anthropic>=0.2.0",
        "tavily-python>=0.5.0",
        "requests>=2.32.0",
        "beautifulsoup4>=4.12.0",
        "aiohttp>=3.10.0",
        "pydantic>=2.9.0",
        "typing-extensions>=4.12.0",
        "nest-asyncio>=1.6.0",
        "python-dotenv>=1.0.0",
        "pyyaml>=6.0.0",
        "loguru>=0.7.0",
        "click>=8.1.0",
        "rich>=13.8.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.3.0",
            "pytest-asyncio>=0.24.0",
            "pytest-mock>=3.14.0",
            "jupyter>=1.1.0",
            "ipykernel>=6.29.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "deep-research=deep_research_agent.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
)