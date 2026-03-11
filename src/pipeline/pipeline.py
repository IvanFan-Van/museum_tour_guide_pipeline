"""
End-to-end OCR pipeline for bilingual artifact-description PDFs.

:class:`Pipeline` is the single public entry point that orchestrates:

1. PDF → per-page PNG images (PyMuPDF at 150 dpi)
2. Per-page image → markdown (OpenOCR ``task='doc'``)
3. Markdown → semantic document hierarchy (:class:`~semantic_chunker.SemanticChunker`)
4. Text embeddings for Sections and Paragraphs (Qwen3-Embedding-0.6B)
5. Image embeddings for ImageChunks (DINOv2-base CLS token)
6. Bulk upsert to Supabase / PostgreSQL (:class:`~db.SupabaseStore`)

Usage::

    from src.pipeline import Pipeline

    pipeline = Pipeline()
    doc = pipeline("catalogue_2024.pdf", output_folder="./output/catalogue_2024")

    # Second run with cached OCR output (skip re-running OpenOCR):
    pipeline_cached = Pipeline(reuse_cache=True)
    doc = pipeline_cached("catalogue_2024.pdf", output_folder="./output/catalogue_2024")

Output folder layout produced by the pipeline::

    output_folder/
    ├── images/
    │   ├── page_0.png
    │   ├── page_1.png
    │   └── …
    ├── page_0/
    │   ├── page_0.md
    │   ├── page_0.json
    │   ├── page_0_vis.jpg
    │   └── imgs/
    │       └── img_in_image_box_*.jpg
    ├── page_1/
    │   └── …
    └── …

Environment variables required:

* ``AZURE_OPENAI_API_KEY`` / ``AZURE_OPENAI_ENDPOINT`` / ``AZURE_OPENAI_API_VERSION``
  / ``MODEL_NAME``           — Azure OpenAI (for :class:`~semantic_chunker.SemanticChunker`)
* ``SUPABASE_URL``           — Supabase project URL
* ``SUPABASE_PUBLISHABLE_KEY`` — Supabase anon key
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from .db import SupabaseStore, encode_image_file
from .document import ProcessedDocument
from .embedder import ImageEmbedder, TextEmbedder
from .image_extractor import ImageChunk
from .semantic_chunker import SemanticChunker

load_dotenv(find_dotenv(), override=True)

logger = logging.getLogger(__name__)

# DPI used when rendering PDF pages to PNG images.
# 150 dpi gives ~1240 × 1754 px for an A4 page — sufficient for OpenOCR.
_RENDER_DPI: int = 300


class OutputFolderNotEmptyError(Exception):
    """Raised when the output folder is non-empty and ``reuse_cache=False``.

    Pass ``reuse_cache=True`` to the :class:`Pipeline` constructor to skip
    OCR for pages whose markdown already exists in the output folder.

    Example::

        try:
            doc = pipeline(pdf_path, output_folder="./output/my_doc")
        except OutputFolderNotEmptyError as e:
            print(e)
            # Option A: remove the folder and retry
            # Option B: use Pipeline(reuse_cache=True)
    """


class Pipeline:
    """
    End-to-end OCR + embedding + database pipeline.

    Args:
        reuse_cache: If ``True``, existing markdown files in the output
                     folder are reused and their pages are not re-processed
                     by OpenOCR.  If ``False`` (default) and the output
                     folder is non-empty, :class:`OutputFolderNotEmptyError`
                     is raised so the user can decide whether to clean it.
        chunker: :class:`~semantic_chunker.SemanticChunker` instance.  A
                 new one is created if not provided.
        store: :class:`~db.SupabaseStore` instance.  A new one is created
               from environment variables if not provided.
        text_embedder: :class:`~embedder.TextEmbedder` instance.  A new
                       one is created if not provided.
        image_embedder: :class:`~embedder.ImageEmbedder` instance.  A new
                        one is created if not provided.
        ocr_use_gpu: Passed to ``OpenOCR(use_gpu=…)``.  ``"auto"`` (default)
                     lets OpenOCR decide based on available hardware.
    """

    def __init__(
        self,
        reuse_cache: bool = False,
        chunker: SemanticChunker | None = None,
        store: SupabaseStore | None = None,
        text_embedder: TextEmbedder | None = None,
        image_embedder: ImageEmbedder | None = None,
        ocr_use_gpu: str = "auto",
    ) -> None:
        self.reuse_cache = reuse_cache
        self._chunker = chunker
        self._store = store
        self._text_embedder = text_embedder
        self._image_embedder = image_embedder
        self._ocr_use_gpu = ocr_use_gpu
        # OpenOCR instance is created lazily (heavy to load)
        self._ocr: Any = None

    # ------------------------------------------------------------------
    # Lazy component accessors
    # ------------------------------------------------------------------

    @property
    def chunker(self) -> SemanticChunker:
        if self._chunker is None:
            self._chunker = SemanticChunker()
        return self._chunker

    @property
    def store(self) -> SupabaseStore:
        if self._store is None:
            self._store = SupabaseStore()
        return self._store

    @property
    def text_embedder(self) -> TextEmbedder:
        if self._text_embedder is None:
            self._text_embedder = TextEmbedder()
        return self._text_embedder

    @property
    def image_embedder(self) -> ImageEmbedder:
        if self._image_embedder is None:
            self._image_embedder = ImageEmbedder()
        return self._image_embedder

    def _get_ocr(self) -> Any:
        if self._ocr is None:
            from openocr import OpenOCR

            logger.info("[Pipeline] loading OpenOCR (task='doc') …")
            self._ocr = OpenOCR(
                task="doc",
                use_gpu=self._ocr_use_gpu,
                auto_download=True,
            )
            logger.info("[Pipeline] OpenOCR ready.")
        return self._ocr

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def __call__(
        self,
        pdf_path: str | Path,
        output_folder: str | Path | None = None,
        description: str | None = None,
    ) -> ProcessedDocument:
        """Process a PDF end-to-end and return a :class:`~document.ProcessedDocument`.

        The document is also upserted to Supabase.

        Args:
            pdf_path: Path to the source PDF file.
            output_folder: Directory where page images and OpenOCR markdown
                           files are written.  Defaults to a folder named
                           after the PDF stem, created alongside the PDF.
            description: Optional human-written summary stored in the
                         :class:`~document.ProcessedDocument` metadata.

        Returns:
            Fully populated :class:`~document.ProcessedDocument`.

        Raises:
            OutputFolderNotEmptyError: If ``output_folder`` is non-empty and
                                       ``reuse_cache=False``.
            FileNotFoundError: If ``pdf_path`` does not exist.
        """
        pdf_path = Path(pdf_path).resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        # Resolve output folder
        if output_folder is None:
            out_dir = pdf_path.parent / pdf_path.stem
        else:
            out_dir = Path(output_folder).resolve()

        # Guard against non-empty output folder
        self._check_output_folder(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        logger.info("[Pipeline] processing '%s' → '%s'", pdf_path.name, out_dir)

        # Step 1 + 2: render pages → PNG → markdown
        page_markdowns, page_image_dirs = self._run_ocr(pdf_path, out_dir)

        # Step 3: semantic chunking
        logger.info("[Pipeline] running SemanticChunker …")
        doc = self.chunker.build_document(pdf_path, page_markdowns, description)

        # Step 4: text embeddings
        logger.info("[Pipeline] computing text embeddings …")
        section_rows, paragraph_rows = self._build_text_rows(doc)

        # Step 5: image embeddings
        logger.info("[Pipeline] computing image embeddings …")
        image_rows = self._build_image_rows(doc, out_dir)

        # Step 6: upsert to Supabase
        logger.info("[Pipeline] upserting to Supabase …")
        self.store.upsert_sections(section_rows)
        self.store.upsert_paragraphs(paragraph_rows)
        self.store.upsert_images(image_rows)

        logger.info(
            "[Pipeline] done. %d sections, %d paragraphs, %d images.",
            len(section_rows),
            len(paragraph_rows),
            len(image_rows),
        )
        return doc

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _check_output_folder(self, out_dir: Path) -> None:
        """Raise OutputFolderNotEmptyError if folder exists and is non-empty."""
        if out_dir.exists() and any(out_dir.iterdir()):
            if not self.reuse_cache:
                raise OutputFolderNotEmptyError(
                    f"Output folder is not empty: {out_dir}\n"
                    "To reuse existing OCR output, pass reuse_cache=True to Pipeline.\n"
                    "To start fresh, remove or empty the folder first."
                )
            logger.info(
                "[Pipeline] reuse_cache=True — will reuse existing markdown files."
            )

    def _run_ocr(
        self,
        pdf_path: Path,
        out_dir: Path,
    ) -> tuple[list[str], list[Path]]:
        """Render PDF pages to images and run OpenOCR on each.

        Returns:
            Tuple of (page_markdowns, page_image_dirs) where:
            - ``page_markdowns[i]`` is the markdown string for page i
            - ``page_image_dirs[i]`` is ``out_dir / "page_{i}"``
        """
        import fitz  # PyMuPDF

        images_dir = out_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)

        pdf_doc = fitz.open(str(pdf_path))
        n_pages = len(pdf_doc)
        logger.info("[Pipeline] PDF has %d page(s).", n_pages)

        page_markdowns: list[str] = []
        page_dirs: list[Path] = []

        for page_num in range(n_pages):
            img_path = images_dir / f"page_{page_num}.png"
            page_dir = out_dir / f"page_{page_num}"
            md_path = page_dir / f"page_{page_num}.md"
            page_dirs.append(page_dir)

            # --- Render page to PNG (skip if cache exists) ---
            if self.reuse_cache and img_path.exists():
                logger.debug("[Pipeline] reusing page image: %s", img_path)
            else:
                page = pdf_doc[page_num]
                # mat = fitz.Matrix(_RENDER_DPI / 72, _RENDER_DPI / 72)
                # pix = page.get_pixmap(matrix=mat)
                pix = page.get_pixmap(dpi=_RENDER_DPI)
                pix.save(str(img_path))
                logger.debug("[Pipeline] rendered page %d → %s", page_num, img_path)

            # --- Run OpenOCR (skip if markdown cache exists) ---
            if self.reuse_cache and md_path.exists():
                logger.debug("[Pipeline] reusing cached markdown: %s", md_path)
                markdown = md_path.read_text(encoding="utf-8")
            else:
                markdown = self._ocr_one_page(img_path, out_dir, page_num)

            page_markdowns.append(markdown)

        pdf_doc.close()
        return page_markdowns, page_dirs

    def _ocr_one_page(
        self,
        img_path: Path,
        out_dir: Path,
        page_num: int,
    ) -> str:
        """Run OpenOCR on a single page image and return the markdown string.

        On failure, logs a warning and returns an empty string so the pipeline
        continues with the remaining pages.
        """
        ocr = self._get_ocr()
        md_path = out_dir / f"page_{page_num}" / f"page_{page_num}.md"
        try:
            logger.info("[Pipeline] OCR page %d …", page_num)
            result = ocr(image_path=str(img_path))
            ocr.save_to_markdown(result, str(out_dir))
            if md_path.exists():
                return md_path.read_text(encoding="utf-8")
            # OpenOCR sometimes names the subfolder after the image stem
            alt_md = out_dir / img_path.stem / f"{img_path.stem}.md"
            if alt_md.exists():
                return alt_md.read_text(encoding="utf-8")
            logger.warning(
                "[Pipeline] markdown not found after OCR for page %d", page_num
            )
            return ""
        except Exception as exc:
            logger.warning("[Pipeline] OCR failed for page %d: %s", page_num, exc)
            return ""

    # ------------------------------------------------------------------
    # Row builders
    # ------------------------------------------------------------------

    def _build_text_rows(
        self,
        doc: ProcessedDocument,
    ) -> tuple[list[dict], list[dict]]:
        """Build section and paragraph DB rows with embeddings.

        Returns:
            (section_rows, paragraph_rows)
        """
        # --- Sections ---
        section_texts = [sec.text for sec in doc.sections]
        section_embeddings = self.text_embedder.embed(section_texts)

        section_rows: list[dict] = []
        for sec, emb in zip(doc.sections, section_embeddings):
            section_rows.append(
                {
                    "doc_name": sec.doc_name,
                    "section_idx": sec.section_idx,
                    "page_idx": sec.page_idx,
                    "title": sec.title,
                    "language": sec.language,
                    "zh_text": sec.zh,
                    "en_text": sec.en,
                    "full_text": sec.text,
                    "embedding": emb,
                }
            )

        # --- Paragraphs ---
        # Flatten all paragraphs, keeping section_idx and para_idx
        para_records: list[
            tuple[int, int, int, Any]
        ] = []  # (section_idx, para_idx, page_idx, para)
        for sec in doc.sections:
            for p_idx, para in enumerate(sec.paragraphs):
                para_records.append((sec.section_idx, p_idx, sec.page_idx, para))

        para_texts = [para.text for _, _, _, para in para_records]
        para_embeddings = self.text_embedder.embed(para_texts)

        paragraph_rows: list[dict] = []
        for (sec_idx, p_idx, page_idx, para), emb in zip(para_records, para_embeddings):
            paragraph_rows.append(
                {
                    "doc_name": doc.name,
                    "section_idx": sec_idx,
                    "paragraph_idx": p_idx,
                    "page_idx": page_idx,
                    "zh_text": para.zh,
                    "en_text": para.en,
                    "full_text": para.text,
                    "embedding": emb,
                }
            )

        return section_rows, paragraph_rows

    def _build_image_rows(
        self,
        doc: ProcessedDocument,
        out_dir: Path,
    ) -> list[dict]:
        """Build image DB rows with embeddings and base64-encoded bytes."""
        all_images = doc.images
        if not all_images:
            return []

        # Resolve absolute paths for each ImageChunk
        abs_paths = [_resolve_image_path(img, out_dir) for img in all_images]

        image_embeddings = self.image_embedder.embed(abs_paths)

        image_rows: list[dict] = []
        for img, abs_path, emb in zip(all_images, abs_paths, image_embeddings):
            image_rows.append(
                {
                    "doc_name": img.doc_name,
                    "page_idx": img.page_idx,
                    "image_idx": img.image_idx,
                    "image_path": img.image_path,
                    "image_data": encode_image_file(abs_path),
                    "zh_description": img.chinese_description,
                    "en_description": img.english_description,
                    "embedding": emb,
                }
            )

        return image_rows


# ---------------------------------------------------------------------------
# Module-level helper
# ---------------------------------------------------------------------------


def _resolve_image_path(img: ImageChunk, out_dir: Path) -> str:
    """Resolve an ImageChunk's image_path to an absolute filesystem path.

    OpenOCR saves cropped images to::

        {out_dir}/page_{N}/imgs/img_in_image_box_*.jpg

    The ``image_path`` stored in :class:`~image_extractor.ImageChunk` is the
    relative path produced by OpenOCR's markdown writer, e.g.::

        imgs/img_in_image_box_1_4_2481_3189.jpg

    This function resolves it against the correct page subfolder using the
    chunk's ``page_idx``.

    Args:
        img: The :class:`~image_extractor.ImageChunk` to resolve.
        out_dir: Root output folder for the document.

    Returns:
        Absolute path string.  Returns the original ``image_path`` unchanged
        if it is already absolute and exists.
    """
    p = Path(img.image_path)
    if p.is_absolute() and p.exists():
        return str(p)

    # Relative path: resolve against the page subfolder
    candidate = out_dir / f"page_{img.page_idx}" / p
    if candidate.exists():
        return str(candidate)

    # Fallback: return as-is (will produce a zero vector in ImageEmbedder)
    logger.warning("[_resolve_image_path] could not resolve: %s", img.image_path)
    return str(p)
