"""
Embedding models for the glm-ocr pipeline.

Provides two lazy-loading embedder classes:

* :class:`TextEmbedder` — sentence-level text embeddings via
  ``Qwen/Qwen3-Embedding-0.6B`` (output dim: 1024), using the
  ``sentence_transformers`` library.

* :class:`ImageEmbedder` — image embeddings via ``facebook/dinov2-base``
  (output dim: 768, CLS token), using the ``transformers`` library exactly
  as demonstrated in ``notebooks/test_supabase.ipynb``.

Both classes load their models lazily on the first ``embed*()`` call to avoid
GPU/CPU memory allocation until the models are actually needed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer as _ST
    from transformers import AutoModel as _AM
    from transformers import AutoProcessor as _AP

logger = logging.getLogger(__name__)

# Output dimensions — kept as module-level constants so callers can use them
# when defining database schemas or validating vector sizes.
TEXT_EMBEDDING_DIM: int = 1024  # Qwen3-Embedding-0.6B
IMAGE_EMBEDDING_DIM: int = 768  # DINOv2-base CLS token


def _auto_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# TextEmbedder
# ---------------------------------------------------------------------------


class TextEmbedder:
    """
    Text embedder using ``Qwen/Qwen3-Embedding-0.6B`` via
    ``sentence_transformers``.

    The model is loaded lazily on the first :meth:`embed` call.

    Args:
        model_name: HuggingFace model identifier.  Defaults to
                    ``"Qwen/Qwen3-Embedding-0.6B"``.
        device: Torch device string (``"cuda"``, ``"cpu"``, …).  ``None``
                means auto-select: ``"cuda"`` if available, else ``"cpu"``.
        batch_size: Number of texts to embed per forward pass.  Larger
                    values are faster but require more VRAM.

    Example::

        embedder = TextEmbedder()
        vecs = embedder.embed(["青铜鼎，西周晚期。", "Bronze ding, late Western Zhou."])
        # vecs: list[list[float]], each inner list has length 1024
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device or _auto_device()
        self.batch_size = batch_size
        self._model: _ST | None = None

    # ------------------------------------------------------------------
    # Lazy loader
    # ------------------------------------------------------------------

    def _load(self) -> _ST:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "[TextEmbedder] loading %s on %s …", self.model_name, self.device
            )
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
            )
            logger.info("[TextEmbedder] model loaded.")
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts using the document prompt.

        Empty strings receive a zero vector rather than being sent to the
        model (the model may produce degenerate outputs for empty input).

        Args:
            texts: Strings to embed.  May contain empty strings.

        Returns:
            List of float lists, one per input text.  Each inner list has
            length :data:`TEXT_EMBEDDING_DIM` (1024).  L2-normalised.
        """
        if not texts:
            return []

        model = self._load()

        # Split into non-empty and empty; track original positions
        non_empty_indices: list[int] = []
        non_empty_texts: list[str] = []
        for i, t in enumerate(texts):
            if t.strip():
                non_empty_indices.append(i)
                non_empty_texts.append(t)

        zero = [0.0] * TEXT_EMBEDDING_DIM
        results: list[list[float]] = [zero[:] for _ in texts]

        if non_empty_texts:
            try:
                # prompt_name="document" — indexing context (not retrieval query)
                vecs = model.encode(
                    non_empty_texts,
                    prompt_name="document",
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                for idx, vec in zip(non_empty_indices, vecs):
                    results[idx] = vec.tolist()
            except Exception as exc:
                logger.warning(
                    "[TextEmbedder] embed failed: %s — returning zero vectors", exc
                )

        return results


# ---------------------------------------------------------------------------
# ImageEmbedder
# ---------------------------------------------------------------------------


class ImageEmbedder:
    """
    Image embedder using ``facebook/dinov2-base`` via ``transformers``.

    Exactly mirrors the calling pattern from ``notebooks/test_supabase.ipynb``:

    .. code-block:: python

        processor = AutoProcessor.from_pretrained(model)
        model     = AutoModel.from_pretrained(model)
        inputs    = processor(images=image, return_tensors="pt")
        outputs   = model(**inputs)
        # CLS token: outputs.last_hidden_state[:, 0, :]  shape [1, 768]

    The model is loaded lazily on the first :meth:`embed` call.

    Args:
        model_name: HuggingFace model identifier.  Defaults to
                    ``"facebook/dinov2-base"``.
        device: Torch device string.  ``None`` means auto-select.

    Example::

        embedder = ImageEmbedder()
        vecs = embedder.embed(["output/page_1/imgs/img_in_image_box_1.jpg"])
        # vecs: list[list[float]], each inner list has length 768
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-base",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or _auto_device()
        self._processor: _AP | None = None
        self._model: _AM | None = None

    # ------------------------------------------------------------------
    # Lazy loader
    # ------------------------------------------------------------------

    def _load(self) -> tuple[_AP, _AM]:
        if self._processor is None or self._model is None:
            from transformers import AutoModel, AutoProcessor

            logger.info(
                "[ImageEmbedder] loading %s on %s …", self.model_name, self.device
            )
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model = self._model.to(self.device)
            self._model.eval()
            logger.info("[ImageEmbedder] model loaded.")
        return self._processor, self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, image_paths: list[str]) -> list[list[float]]:
        """Embed a list of image file paths using the DINOv2 CLS token.

        Images are processed one at a time (matching the notebook pattern).
        Missing or unreadable images receive a zero vector so that the
        pipeline never crashes on a corrupt file.

        Args:
            image_paths: Absolute or relative paths to image files.

        Returns:
            List of float lists, one per input path.  Each inner list has
            length :data:`IMAGE_EMBEDDING_DIM` (768).
        """
        if not image_paths:
            return []

        from PIL import Image

        processor, model = self._load()
        zero = [0.0] * IMAGE_EMBEDDING_DIM
        results: list[list[float]] = []

        with torch.no_grad():
            for path in image_paths:
                try:
                    p = Path(path)
                    if not p.exists():
                        logger.warning(
                            "[ImageEmbedder] file not found: %s — using zero vector",
                            path,
                        )
                        results.append(zero[:])
                        continue

                    image = Image.open(p).convert("RGB")
                    inputs = processor(images=image, return_tensors="pt")
                    # Move inputs to same device as model
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    outputs = model(**inputs)
                    # CLS token: first position of last_hidden_state
                    # shape: [1, 257, 768] → [768]
                    cls_vec = outputs.last_hidden_state[:, 0, :].squeeze(0)
                    results.append(cls_vec.cpu().tolist())

                except Exception as exc:
                    logger.warning(
                        "[ImageEmbedder] failed to embed %s: %s — using zero vector",
                        path,
                        exc,
                    )
                    results.append(zero[:])

        return results
