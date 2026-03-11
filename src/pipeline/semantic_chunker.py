"""
Semantic chunker for bilingual artifact-description documents.

Orchestrates a top-down, three-level decomposition of OpenOCR markdown output:

    Page markdown
      └─ Step 1  ImageExtractor.extract_from_markdown()
                 → extract ImageChunks, obtain cleaned text
      └─ Step 2  Separator.separate()
                 → split cleaned text into pure zh / pure en
      └─ Step 3  LLM: split zh text → Section texts
                 LLM: split en text → Section texts   (concurrent)
      └─ Step 4  LLM: split each Section zh text → Paragraph texts
                 LLM: split each Section en text → Paragraph texts (concurrent)
      └─ Step 5  Rule-based sentence splitter applied to each Paragraph
                 → zh and en split independently, producing Sentence objects

The results for each page are assembled into the document hierarchy defined
in :mod:`document`.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .document import Paragraph, ProcessedDocument, Section, Sentence
from .image_extractor import ImageChunk, ImageExtractor
from .openai_client import client
from .separator import Separator


# ---------------------------------------------------------------------------
# LLM response schemas
# ---------------------------------------------------------------------------


class _SectionItem(BaseModel):
    title: str = Field(default="", description="Section heading, may be empty")
    text: str = Field(description="Full text of this section")


class _SectionSplitResponse(BaseModel):
    sections: list[_SectionItem]


class _ParagraphItem(BaseModel):
    text: str = Field(description="Full text of this paragraph")


class _ParagraphSplitResponse(BaseModel):
    paragraphs: list[_ParagraphItem]


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

_SECTION_SPLIT_PROMPT = """\
你是一位专注于文物展览文献分析的专家。给定一段单语言的文物介绍文本，请将其划分为若干 Section。

划分规则：
- 每个 Section 对应一件完整的文物描述，或一个独立的主题段落（如序言 preface、导论 introduction、结语等）。
- 同一件文物的所有描述文字必须归入同一个 Section，不可跨 Section 拆分。
- 若文本本身只描述一件文物或一个主题，则输出只含一个 Section。
- title 字段：若文本中有明确标题或文物名称，填入；否则留空字符串。
- text 字段：该 Section 的完整文本内容，保留原文，不得删减或改写。

输出严格为 JSON，格式如下（不要添加任何解释）：
{"sections": [{"title": "...", "text": "..."}, ...]}
"""

_PARAGRAPH_SPLIT_PROMPT = """\
你是一位文本结构分析专家。给定一段单语言文本，请将其划分为若干 Paragraph。

划分规则：
- 每个 Paragraph 包含一个独立的论述点或描述单元（例如：材质描述、历史背景、产地信息、收藏信息等）。
- 必须在句子边界处切割，严禁在句子中间断开。
- 若文本只有一个论述点，则输出只含一个 Paragraph。
- text 字段：该 Paragraph 的完整文本，保留原文，不得删减或改写。

输出严格为 JSON，格式如下（不要添加任何解释）：
{"paragraphs": [{"text": "..."}, ...]}
"""


# ---------------------------------------------------------------------------
# Sentence splitting — rule-based, no LLM
# ---------------------------------------------------------------------------

# Chinese sentence terminators (including ellipsis variants)
_ZH_SENT_RE = re.compile(r"(?<=[。！？…；\n])\s*")
# English sentence terminators: period/!/? followed by space + uppercase, or end
_EN_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"\'])")


def _split_zh_sentences(text: str) -> list[str]:
    """Split a Chinese text into individual sentences using punctuation rules."""
    if not text.strip():
        return []
    parts = _ZH_SENT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _split_en_sentences(text: str) -> list[str]:
    """Split an English text into individual sentences using punctuation rules."""
    if not text.strip():
        return []
    parts = _EN_SENT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _build_sentences(zh_text: str, en_text: str) -> list[Sentence]:
    """
    Build Sentence objects from a paragraph's zh and en text.

    Chinese and English are split independently; a Sentence may carry content
    in only one language.  The resulting list interleaves zh-only and en-only
    sentences in the order: all zh sentences first, then all en sentences.
    For RAG retrieval this ordering is irrelevant — each Sentence is indexed
    individually.

    Args:
        zh_text: Pure Chinese paragraph text.
        en_text: Pure English paragraph text.

    Returns:
        List of Sentence objects (may be zh-only or en-only each).
    """
    sentences: list[Sentence] = []
    for zh in _split_zh_sentences(zh_text):
        sentences.append(Sentence(zh=zh, en=""))
    for en in _split_en_sentences(en_text):
        sentences.append(Sentence(zh="", en=en))
    return sentences


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------


def _llm_split_sections(text: str) -> list[_SectionItem]:
    """Call the LLM to split ``text`` into Section items."""
    if not text.strip():
        return []
    try:
        response = client.chat.completions.create(
            model=os.getenv("MODEL_NAME", "gpt-4o"),
            messages=[
                {"role": "system", "content": _SECTION_SPLIT_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            response_model=_SectionSplitResponse,
        )
        return response.sections
    except Exception as exc:
        print(f"[SemanticChunker] section split error: {exc}")
        # Fallback: treat entire text as one section
        return [_SectionItem(title="", text=text)]


def _llm_split_paragraphs(text: str) -> list[_ParagraphItem]:
    """Call the LLM to split ``text`` into Paragraph items."""
    if not text.strip():
        return []
    try:
        response = client.chat.completions.create(
            model=os.getenv("MODEL_NAME", "gpt-4o"),
            messages=[
                {"role": "system", "content": _PARAGRAPH_SPLIT_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            response_model=_ParagraphSplitResponse,
        )
        return response.paragraphs
    except Exception as exc:
        print(f"[SemanticChunker] paragraph split error: {exc}")
        return [_ParagraphItem(text=text)]


# ---------------------------------------------------------------------------
# Core assembler helpers
# ---------------------------------------------------------------------------


def _build_paragraph(zh_text: str, en_text: str) -> Paragraph:
    """Assemble a Paragraph from a pair of monolingual paragraph texts."""
    sentences = _build_sentences(zh_text, en_text)
    if not sentences:
        # Neither language has any content — return an empty paragraph
        return Paragraph(sentences=[])
    return Paragraph(sentences=sentences)


def _zip_section_items(
    zh_items: list[_SectionItem],
    en_items: list[_SectionItem],
) -> list[tuple[_SectionItem, _SectionItem]]:
    """
    Align zh and en section items by index.

    When the two language splits produce different numbers of sections, the
    shorter list is padded with empty items so that no content is lost.
    """
    n = max(len(zh_items), len(en_items))
    empty = _SectionItem(title="", text="")
    zh_padded = list(zh_items) + [empty] * (n - len(zh_items))
    en_padded = list(en_items) + [empty] * (n - len(en_items))
    return list(zip(zh_padded, en_padded))


def _zip_paragraph_items(
    zh_items: list[_ParagraphItem],
    en_items: list[_ParagraphItem],
) -> list[tuple[_ParagraphItem, _ParagraphItem]]:
    """Align zh and en paragraph items by index, padding as needed."""
    n = max(len(zh_items), len(en_items))
    empty = _ParagraphItem(text="")
    zh_padded = list(zh_items) + [empty] * (n - len(zh_items))
    en_padded = list(en_items) + [empty] * (n - len(en_items))
    return list(zip(zh_padded, en_padded))


# ---------------------------------------------------------------------------
# SemanticChunker
# ---------------------------------------------------------------------------


class SemanticChunker:
    """
    Top-down semantic chunker for bilingual artifact-description documents.

    Converts per-page OpenOCR markdown into the three-level hierarchy:
    Section → Paragraph → Sentence, while associating extracted images with
    their parent Section.

    Args:
        separator: :class:`~separator.Separator` instance for zh/en separation.
                   A new instance is created if not provided.
        image_extractor: :class:`~image_extractor.ImageExtractor` instance.
                         A new instance is created if not provided.
        max_workers: Maximum threads for concurrent LLM paragraph-split calls
                     within a single page.  Defaults to 4.
    """

    def __init__(
        self,
        separator: Separator | None = None,
        image_extractor: ImageExtractor | None = None,
        max_workers: int = 4,
    ) -> None:
        self.separator = separator or Separator()
        self.image_extractor = image_extractor or ImageExtractor(
            separator=self.separator
        )
        self.max_workers = max_workers

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_page(
        self,
        markdown: str,
        page_idx: int = 0,
    ) -> tuple[list[Section], list[ImageChunk]]:
        """
        Process a single page's markdown into Sections and ImageChunks.

        Steps:
        1. Extract images and obtain cleaned text.
        2. Separate cleaned text into zh / en.
        3. Split zh and en independently into Section texts (LLM, concurrent).
        4. For each Section, split its zh / en texts into Paragraph texts
           (LLM, concurrent across sections).
        5. Rule-based sentence splitting per Paragraph.
        6. Associate all page images with the produced Sections.
        7. Stamp ``page_idx`` and ``image_idx`` on every ImageChunk; stamp
           ``page_idx`` on every Section.

        Args:
            markdown: Raw OpenOCR markdown for one page.
            page_idx: 0-based index of this page within the document.
                      Defaults to 0.

        Returns:
            Tuple of (list[Section], list[ImageChunk]) for this page.
        """
        # Step 1 — extract images
        page_images, cleaned_text = self.image_extractor.extract_from_markdown(markdown)

        # Step 7a — stamp page_idx + image_idx on every ImageChunk
        for img_i, img in enumerate(page_images):
            img.page_idx = page_idx
            img.image_idx = img_i

        if not cleaned_text.strip():
            return [], page_images

        # Step 2 — language separation
        separated = self.separator.separate(cleaned_text)
        zh_text = separated.chinese.strip()
        en_text = separated.english.strip()

        # Step 3 — Section-level split (zh and en concurrently)
        with ThreadPoolExecutor(max_workers=2) as pool:
            zh_sec_future = pool.submit(_llm_split_sections, zh_text)
            en_sec_future = pool.submit(_llm_split_sections, en_text)
            zh_sec_items = zh_sec_future.result()
            en_sec_items = en_sec_future.result()

        section_pairs = _zip_section_items(zh_sec_items, en_sec_items)

        # Step 4 & 5 — Paragraph split then sentence split, per Section
        sections = self._build_sections(section_pairs)

        # Step 7b — stamp page_idx on every Section
        for sec in sections:
            sec.page_idx = page_idx

        # Step 6 — associate page images with sections
        self._assign_images(sections, page_images)

        return sections, page_images

    def build_document(
        self,
        pdf_path: str | Path,
        page_markdowns: list[str],
        description: str | None = None,
    ) -> ProcessedDocument:
        """
        Process all pages of a document and return a :class:`ProcessedDocument`.

        After all pages are processed a final pass stamps every
        :class:`~document.Section` with a document-level ``section_idx``
        (0-based, monotonically increasing) and sets ``doc_name`` on both
        sections and images.

        Args:
            pdf_path: Path to the source PDF file (used for metadata).
            page_markdowns: List of per-page markdown strings produced by
                            OpenOCR, one entry per page in order.
            description: Optional human-written summary of the document.

        Returns:
            A fully populated :class:`ProcessedDocument`.
        """
        pdf_path = Path(pdf_path)
        doc = ProcessedDocument.from_pdf_path(pdf_path, description=description)
        doc.page_count = len(page_markdowns)

        for page_idx, markdown in enumerate(page_markdowns):
            print(
                f"  [SemanticChunker] processing page {page_idx + 1}/{len(page_markdowns)}"
            )
            sections, images = self.process_page(markdown, page_idx=page_idx)
            doc.sections.extend(sections)
            doc.images.extend(images)

        # Final pass — stamp document-level section_idx and doc_name
        for sec_idx, sec in enumerate(doc.sections):
            sec.section_idx = sec_idx
            sec.doc_name = doc.name
            for img in sec.images:
                img.doc_name = doc.name
        # Also stamp doc_name on images that ended up in the flat list but not
        # inside any section (images from pages that produced no sections).
        for img in doc.images:
            if not img.doc_name:
                img.doc_name = doc.name

        return doc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_sections(
        self,
        section_pairs: list[tuple[_SectionItem, _SectionItem]],
    ) -> list[Section]:
        """
        Build :class:`Section` objects from aligned zh/en section pairs.

        Paragraph-level splits are dispatched concurrently across all sections
        (up to ``self.max_workers`` threads).
        """
        # Collect all (section_idx, zh_text, en_text) work items
        work: list[tuple[int, str, str]] = []
        titles: list[str] = []
        for idx, (zh_item, en_item) in enumerate(section_pairs):
            title = zh_item.title or en_item.title
            titles.append(title)
            work.append((idx, zh_item.text, en_item.text))

        # Dispatch paragraph splits concurrently
        # results[idx] = list[Paragraph]
        results: dict[int, list[Paragraph]] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            future_map = {
                pool.submit(self._split_section_to_paragraphs, zh_t, en_t): idx
                for idx, zh_t, en_t in work
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    results[idx] = future.result()
                except Exception as exc:
                    print(
                        f"[SemanticChunker] paragraph build error (section {idx}): {exc}"
                    )
                    results[idx] = []

        sections: list[Section] = []
        for idx in range(len(section_pairs)):
            sections.append(
                Section(
                    title=titles[idx],
                    paragraphs=results.get(idx, []),
                )
            )
        return sections

    def _split_section_to_paragraphs(
        self, zh_text: str, en_text: str
    ) -> list[Paragraph]:
        """
        Split a Section's zh and en texts into Paragraphs concurrently,
        then zip-align and build :class:`Paragraph` objects.
        """
        with ThreadPoolExecutor(max_workers=2) as pool:
            zh_para_future = pool.submit(_llm_split_paragraphs, zh_text)
            en_para_future = pool.submit(_llm_split_paragraphs, en_text)
            zh_para_items = zh_para_future.result()
            en_para_items = en_para_future.result()

        para_pairs = _zip_paragraph_items(zh_para_items, en_para_items)

        paragraphs: list[Paragraph] = []
        for zh_item, en_item in para_pairs:
            para = _build_paragraph(zh_item.text, en_item.text)
            # Only append paragraphs that actually contain text
            if para.sentences:
                paragraphs.append(para)

        return paragraphs

    @staticmethod
    def _assign_images(
        sections: list[Section],
        images: list[ImageChunk],
    ) -> None:
        """
        Assign page-level images to sections in-place.

        Strategy (no positional information available):
        - If there is only one section on the page, all images go to it.
        - If there are multiple sections, all images go to the *first* section.
          (Artifact-description documents conventionally place the image before
          the descriptive text, so the first section is the most natural owner.)
        - If there are no sections, images are left unassigned (the caller keeps
          them in the flat ``ProcessedDocument.images`` list).

        Args:
            sections: Sections produced from the current page.
            images: ImageChunks extracted from the current page.
        """
        if not sections or not images:
            return
        sections[0].images.extend(images)
