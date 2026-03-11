"""
Image extraction module for OpenOCR markdown output.

Parses the HTML ``<img>`` blocks that OpenOCR embeds in its markdown output,
extracts the image path and the description that follows, and performs
Chinese/English language separation on the description text.
"""

import re

from pydantic import BaseModel, Field

from .separator import Separator, SeparatedText, TextSegment


class ImageChunk(BaseModel):
    """
    An extracted image together with its bilingual description.

    ``description`` holds the language-separated caption produced by
    :class:`~separator.Separator`.  Convenience properties ``chinese_description``
    and ``english_description`` are available for quick access to each language.

    Metadata fields (stamped by :class:`~semantic_chunker.SemanticChunker`):

    * ``page_idx``  — 0-based index of the source page within the document.
    * ``doc_name``  — PDF filename without extension (matches
                      :attr:`ProcessedDocument.name <document.ProcessedDocument.name>`).
    * ``image_idx`` — 0-based index of this image among all images on its page.
    """

    image_path: str = Field(description="Relative or absolute path to the image file")
    description: SeparatedText = Field(
        description="Image description separated by language"
    )

    # --- Metadata (stamped by SemanticChunker) ---
    page_idx: int = Field(
        default=0, description="0-based page index within the document"
    )
    doc_name: str = Field(default="", description="PDF filename without extension")
    image_idx: int = Field(
        default=0, description="0-based index of this image on its page"
    )

    @property
    def chinese_description(self) -> str:
        """Pure Chinese caption text."""
        return self.description.chinese

    @property
    def english_description(self) -> str:
        """Pure English caption text."""
        return self.description.english


class ImageExtractor:
    """
    Extracts images and their descriptions from OpenOCR-generated markdown.

    OpenOCR encodes each image as a single line of the form::

        <img src="path/to/img.jpg" alt="Image" width="26%" />\\n\\nCaption text here

    where ``\\n\\n`` is the *literal* two-character sequence backslash-n backslash-n,
    not a real newline.

    Args:
        separator: :class:`~separator.Separator` instance used for language
                   detection and separation.  A new instance is created when
                   not provided.
    """

    # Matches one OpenOCR image entry anywhere in a line:
    #   <img src="..." ... />\n\n<description>
    # The \n\n separator and description are optional so that a bare <img .../> is
    # also matched.  The desc group stops before the next <img tag so that
    # chained images on one line (e.g. <img1/>\n\n<img2/>\n\n<img3/>\n\n) are
    # each matched independently with empty descriptions.
    _IMG_LINE_RE = re.compile(
        r'<img\s+src="(?P<src>[^"]+)"[^/]*/>'
        r"(?:\\n\\n(?P<desc>(?:(?!<img).)*))?"
    )

    def __init__(self, separator: Separator | None = None) -> None:
        self.separator = separator or Separator()

    def extract_from_markdown(self, markdown: str) -> tuple[list[ImageChunk], str]:
        """Extract image links and descriptions from OpenOCR-generated markdown.

        Iterates over lines, matches the OpenOCR image pattern, builds
        :class:`ImageChunk` objects (with language-separated descriptions), and
        returns a cleaned copy of the markdown with all image lines removed.

        The original ``markdown`` string is never mutated.

        Args:
            markdown: Raw markdown text produced by OpenOCR for one page.

        Returns:
            ``(chunks, cleaned_text)`` where

            * ``chunks`` — list of :class:`ImageChunk` in document order.
            * ``cleaned_text`` — markdown with every image line stripped out
              and leading/trailing blank lines trimmed.
        """
        chunks: list[ImageChunk] = []
        image_lines: set[str] = set()

        for line in markdown.splitlines():
            matches = list(self._IMG_LINE_RE.finditer(line))
            if not matches:
                continue

            for m in matches:
                image_path = m.group("src")
                desc_text = (m.group("desc") or "").strip()

                description = (
                    self._separate_description(desc_text)
                    if desc_text
                    else SeparatedText(segments=[])
                )

                chunks.append(
                    ImageChunk(image_path=image_path, description=description)
                )

            image_lines.add(line)

        cleaned_lines = [ln for ln in markdown.splitlines() if ln not in image_lines]
        cleaned_text = "\n".join(cleaned_lines).strip()

        return chunks, cleaned_text

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _separate_description(self, text: str) -> SeparatedText:
        """Run language separation on a description string.

        Uses heuristic language detection first to avoid an unnecessary LLM
        call for purely monolingual descriptions.

        Args:
            text: Raw description text (may be mixed Chinese/English).

        Returns:
            :class:`~separator.SeparatedText` with language-tagged segments.
        """
        try:
            language = self.separator.detect_language(text)
            if language == "mixed":
                return self.separator.separate(text)
            if language in ("zh", "en"):
                return SeparatedText(
                    segments=[TextSegment(language=language, text=text)]
                )
            # "other" / "unknown"
            return SeparatedText(segments=[TextSegment(language="other", text=text)])
        except Exception as exc:
            print(f"[ImageExtractor] description separation error: {exc}")
            return SeparatedText(segments=[TextSegment(language="other", text=text)])
