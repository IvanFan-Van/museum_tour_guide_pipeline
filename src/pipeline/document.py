"""
Hierarchical document data models for semantic chunking.

Provides a three-level hierarchy designed for multi-granularity RAG indexing:

    ProcessedDocument
    └── Section          (one artifact entry or thematic block)
        ├── Paragraph    (one discrete point of description)
        │   └── Sentence (leaf node, split by zh / en independently)
        └── images       (ImageChunks from the same source page)

Each level exposes a ``text`` property that assembles the full content
from its children, so callers can retrieve content at any granularity
without manual traversal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

from .image_extractor import ImageChunk


class Sentence(BaseModel):
    """
    Leaf node of the document hierarchy.

    Holds the bilingual content of a single sentence.  Either field may be
    empty when the source text is monolingual or when the two languages do not
    align 1-to-1 (each language is split independently at the Paragraph level).
    """

    zh: str = Field(default="", description="Pure Chinese content of the sentence")
    en: str = Field(default="", description="Pure English content of the sentence")

    @property
    def text(self) -> str:
        """Return non-empty language parts joined by a newline."""
        parts = [p for p in (self.zh, self.en) if p.strip()]
        return "\n".join(parts)


class Paragraph(BaseModel):
    """
    Mid-level node representing one discrete descriptive point.

    Contains an ordered list of :class:`Sentence` objects.  Chinese and
    English sentences are stored independently; a sentence may carry content
    in only one language.
    """

    sentences: list[Sentence] = Field(default_factory=list)

    @property
    def text(self) -> str:
        """Return the full paragraph text assembled from all sentences."""
        return "\n".join(s.text for s in self.sentences if s.text.strip())

    @property
    def zh(self) -> str:
        """Return all Chinese content in this paragraph."""
        return "\n".join(s.zh for s in self.sentences if s.zh.strip())

    @property
    def en(self) -> str:
        """Return all English content in this paragraph."""
        return "\n".join(s.en for s in self.sentences if s.en.strip())


class Section(BaseModel):
    """
    Top-level semantic unit corresponding to one complete artifact entry or
    thematic block (e.g. preface, introduction).

    Associates an ordered list of :class:`Paragraph` objects with the
    :class:`~image_extractor.ImageChunk` objects extracted from the same
    source page(s).

    Metadata fields (stamped by :class:`~semantic_chunker.SemanticChunker`):

    * ``page_idx``    — 0-based index of the source page within the document.
    * ``doc_name``    — PDF filename without extension (matches
                        :attr:`ProcessedDocument.name <ProcessedDocument.name>`).
    * ``section_idx`` — 0-based index of this section across the whole document.
    * ``language``    — computed property; one of ``"zh"``, ``"en"``,
                        ``"bilingual"``, or ``"unknown"``.
    """

    title: str = Field(default="", description="Section heading, may be empty")
    paragraphs: list[Paragraph] = Field(default_factory=list)
    images: list[ImageChunk] = Field(
        default_factory=list,
        description="ImageChunks extracted from the same source page as this section",
    )

    # --- Metadata (stamped by SemanticChunker) ---
    page_idx: int = Field(
        default=0, description="0-based page index within the document"
    )
    doc_name: str = Field(default="", description="PDF filename without extension")
    section_idx: int = Field(
        default=0, description="0-based section index across the whole document"
    )

    @property
    def text(self) -> str:
        """Return the full section text assembled from all paragraphs."""
        return "\n\n".join(p.text for p in self.paragraphs if p.text.strip())

    @property
    def zh(self) -> str:
        """Return all Chinese content in this section."""
        return "\n\n".join(p.zh for p in self.paragraphs if p.zh.strip())

    @property
    def en(self) -> str:
        """Return all English content in this section."""
        return "\n\n".join(p.en for p in self.paragraphs if p.en.strip())

    @property
    def language(self) -> Literal["zh", "en", "bilingual", "unknown"]:
        """Infer dominant language from content.

        Returns:
            ``"bilingual"`` if both zh and en content are non-empty,
            ``"zh"`` / ``"en"`` if only one language is present,
            ``"unknown"`` if the section has no text content at all.
        """
        has_zh = bool(self.zh.strip())
        has_en = bool(self.en.strip())
        if has_zh and has_en:
            return "bilingual"
        if has_zh:
            return "zh"
        if has_en:
            return "en"
        return "unknown"


class ProcessedDocument(BaseModel):
    """
    Container for a fully processed PDF document.

    Stores document-level metadata alongside the hierarchical content
    (sections → paragraphs → sentences) and a flat list of all extracted
    images for convenience.

    Usage example::

        doc = chunker.build_document(pdf_path, page_markdowns)
        for section in doc.sections:
            print(section.title)
            print(section.text)          # full bilingual text
            for img in section.images:
                print(img.image_path)
    """

    # --- Metadata ---
    name: str = Field(description="PDF filename without extension")
    path: str = Field(description="Absolute local path to the PDF file")
    page_count: int = Field(description="Total number of pages in the PDF")
    file_size_bytes: int = Field(description="File size in bytes")
    description: str | None = Field(
        default=None, description="Optional summary description of the document"
    )

    # --- Content ---
    sections: list[Section] = Field(default_factory=list)
    images: list[ImageChunk] = Field(
        default_factory=list,
        description="Flat list of all ImageChunks across every page",
    )

    # --- Convenience constructors ---

    @classmethod
    def from_pdf_path(
        cls,
        pdf_path: str | Path,
        description: str | None = None,
    ) -> "ProcessedDocument":
        """
        Create an empty ProcessedDocument pre-filled with file metadata.

        Args:
            pdf_path: Path to the source PDF.
            description: Optional summary description.

        Returns:
            A new ProcessedDocument with metadata populated and empty
            ``sections`` / ``images`` lists ready to be filled.
        """
        p = Path(pdf_path).resolve()
        return cls(
            name=p.stem,
            path=str(p),
            page_count=0,  # caller should update after PDF parsing
            file_size_bytes=p.stat().st_size if p.exists() else 0,
            description=description,
        )

    # --- Aggregation helpers ---

    @property
    def text(self) -> str:
        """Return the full document text assembled from all sections."""
        return "\n\n".join(s.text for s in self.sections if s.text.strip())

    @property
    def zh(self) -> str:
        """Return all Chinese content across all sections."""
        return "\n\n".join(s.zh for s in self.sections if s.zh.strip())

    @property
    def en(self) -> str:
        """Return all English content across all sections."""
        return "\n\n".join(s.en for s in self.sections if s.en.strip())
