# AGENTS.md - Coding Agent Guidelines for glm-ocr

This document provides guidelines for AI coding agents working in this repository.

## Project Overview

`glm-ocr` is a Python-based OCR pipeline that processes documents with mixed Chinese/English text.
It uses LLMs (via Azure OpenAI/OpenAI APIs) for intelligent text separation, chunking, and image extraction.

**Key Technologies:** Python 3.12+, Pydantic, `instructor` library, Azure OpenAI / OpenAI APIs, PyTorch with CUDA 11.8

## Build Commands

### Package Manager: uv

```bash
uv sync                        # Install dependencies
uv add <package-name>          # Add a new dependency
uv add --dev <package-name>    # Add a dev dependency
uv run python <script.py>      # Run a Python script
uv run python main.py          # Run the main entry point
```

### Environment Setup

Create a `.env` file with:
```
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_ENDPOINT=your-endpoint
AZURE_OPENAI_API_VERSION=2024-02-01
MODEL_NAME=gpt-4o
# Alternative: OPENAI_API_KEY and OPENAI_API_BASE_URL
```

## Testing

**Note:** No formal test framework configured. If adding tests, use pytest:

```bash
uv add --dev pytest pytest-asyncio     # Install pytest
uv run pytest                           # Run all tests
uv run pytest tests/test_separator.py  # Run a single test file
uv run pytest tests/test_separator.py::test_detect_language  # Single test function
uv run pytest -v                        # Verbose output
uv run pytest -k "separator"            # Tests matching pattern
```

Jupyter notebooks in `notebooks/` serve as informal tests and experimentation space.

## Linting and Formatting

**Note:** No linting/formatting tools configured. Recommended setup:

```bash
uv add --dev ruff              # Install ruff
uv run ruff check .            # Run linter
uv run ruff format .           # Run formatter
uv run ruff check --fix .      # Check and fix
```

## Code Style Guidelines

### Import Order
1. Standard library imports
2. Third-party imports  
3. Local imports (use relative imports within `src/pipeline`)

```python
import os, re
from typing import Literal
from pydantic import BaseModel, Field
from .openai_client import client
```

### Naming Conventions
| Element | Convention | Example |
|---------|------------|---------|
| Classes | PascalCase | `TextSegment`, `Separator` |
| Functions/Methods | snake_case | `detect_language`, `get_client` |
| Private methods | _snake_case | `_extract_images`, `_char_type` |
| Constants | UPPER_SNAKE_CASE | `SYSTEM`, `MODEL_NAME` |

### Type Hints
Always use type hints. Use `Literal` for restricted string types:
```python
def detect_language(self, text: str) -> str: ...
language: Literal["zh", "en", "other"]
```

### Pydantic Models
Use `BaseModel` for structured data and LLM response parsing:
```python
class TextSegment(BaseModel):
    language: Literal["zh", "en", "other"]
    text: str

class TextChunk(BaseModel):
    text: str
    partial: bool = Field(description="Whether chunk needs additional context")
```

### Callable Classes Pattern
Use `__call__` to make processing classes callable:
```python
class Separator:
    def __init__(self, system_prompt: str | None = None):
        self.system_prompt = system_prompt or DEFAULT_PROMPT
    
    def __call__(self, text: str) -> SeparatorOutput:
        ...
```

### Error Handling
Try-except with default values on failure; raise for validation errors:
```python
try:
    return client.chat.completions.create(...)
except Exception as e:
    print("Error:", e)
    return SeparatedText(segments=[])

if total_count == 0:
    raise ValueError("No valid characters found")
```

### Environment Variables
Use `python-dotenv` at module entry points; validate before client creation:
```python
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)
```

### Async Patterns
Use `asyncio.gather()` for concurrent API calls; `ThreadPoolExecutor` for CPU-bound work:
```python
results = await asyncio.gather(*(process(item) for item in items))
```

### Docstrings
Use Args/Returns sections for public methods:
```python
def __call__(self, text: str) -> tuple[list[ImageChunk], str]:
    """Extract images and descriptions.
    
    Args:
        text: The original markdown text
    Returns:
        Tuple of (ImageChunk list, cleaned text)
    """
```

## Project Structure

```
glm-ocr/
├── main.py                    # Async entry point
├── src/pipeline/
│   ├── openai_client.py       # Azure OpenAI client with instructor
│   ├── separator.py           # Chinese/English text separation
│   ├── chunker.py             # Semantic text chunking
│   └── image_extractor.py     # Image extraction from markdown
├── notebooks/                 # Jupyter experimentation
└── pyproject.toml             # Project configuration (uv)
```

## Common Patterns

### LLM API Calls with Structured Output
```python
response = client.chat.completions.create(
    model=os.getenv("MODEL_NAME"),
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Input: {text}\nOutput:"},
    ],
    temperature=0.0,
    response_model=MyPydanticModel,
)
```

### Regex for Markdown Processing
```python
pattern = r"!\[.*?\]\(.*?\)"           # Match markdown images
images = re.findall(pattern, text)
cleaned = re.sub(pattern, "", text)
sections = re.split(r"(?=^#+\s)", text, flags=re.MULTILINE)  # Split by headers
```
