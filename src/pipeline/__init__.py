"""
Semantic chunking pipeline for bilingual artifact-description documents.

Converts OpenOCR markdown output into a three-level document hierarchy
(Section → Paragraph → Sentence) suitable for multi-granularity RAG indexing.

Quick start::

    from src.pipeline import SemanticChunker

    chunker = SemanticChunker()
    sections, images = chunker.process_page(markdown_text)

    doc = chunker.build_document("document.pdf", page_markdowns)

Components
----------
SemanticChunker
    Top-down hierarchical chunker.  Entry point for all processing.
ProcessedDocument / Section / Paragraph / Sentence
    Immutable data models representing the document hierarchy.
ImageExtractor
    Extracts ``<img>`` blocks and their captions from OpenOCR markdown.
Separator
    Chinese / English text separation via LLM.
"""

from .document import Paragraph, ProcessedDocument, Section, Sentence
from .image_extractor import ImageChunk, ImageExtractor
from .retriever import SearchResult, search
from .semantic_chunker import SemanticChunker
from .separator import Separator, SeparatedText, TextSegment

__all__ = [
    # Main entry point
    "SemanticChunker",
    # Document hierarchy models
    "ProcessedDocument",
    "Section",
    "Paragraph",
    "Sentence",
    # Image
    "ImageChunk",
    "ImageExtractor",
    # Language separation
    "Separator",
    "SeparatedText",
    "TextSegment",
    # Retrieval
    "search",
    "SearchResult",
]
