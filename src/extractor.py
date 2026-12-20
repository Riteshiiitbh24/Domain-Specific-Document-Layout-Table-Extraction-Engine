"""Decoupled page rendering and OCR extraction interface.

Swap out `TesseractExtractor` (or update `get_extractor()`) to plug in a
fine-tuned model such as LayoutLMv3, Donut, or Florence-2 without modifying
`src/api.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path
from typing import Any, Union

import pymupdf as fitz  # PyMuPDF
from PIL import Image, UnidentifiedImageError
import pytesseract

from src.preprocess import normalize_image

DEFAULT_DPI = 200
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
SUPPORTED_EXTS = IMAGE_EXTS | {".pdf"}

FileInput = Union[bytes, str, Path]


class UnsupportedFileTypeError(ValueError):
    """Raised when an input file is not a supported PDF or image."""


class EmptyFileError(ValueError):
    """Raised when an input file or byte payload is empty."""


class BaseExtractor(ABC):
    """Abstract interface for page-level OCR / extraction backends."""

    @abstractmethod
    def extract(self, page_image: Image.Image) -> dict[str, Any]:
        """Extract text and word-level layout metadata from a single page image.

        Expected return keys:
            - full_text (str)
            - word_count (int)
            - char_count (int)
            - avg_confidence (float | None)
            - words (list[dict]) with text, conf, left, top, width, height
        """


class TesseractExtractor(BaseExtractor):
    """Baseline OCR backend powered by local Tesseract."""

    def __init__(self, lang: str = "eng", config: str = "") -> None:
        self.lang = lang
        self.config = config

    def extract(self, page_image: Image.Image) -> dict[str, Any]:
        text = pytesseract.image_to_string(
            page_image,
            lang=self.lang,
            config=self.config,
        )
        tsv_data = pytesseract.image_to_data(
            page_image,
            lang=self.lang,
            config=self.config,
            output_type=pytesseract.Output.DICT,
        )

        words: list[dict[str, Any]] = []
        valid_confs: list[float] = []
        n = len(tsv_data["text"])

        for i in range(n):
            token = (tsv_data["text"][i] or "").strip()
            if not token:
                continue

            conf_raw = tsv_data["conf"][i]
            try:
                conf = float(conf_raw)
            except (ValueError, TypeError):
                conf = -1.0

            if conf >= 0:
                valid_confs.append(conf)

            words.append(
                {
                    "text": token,
                    "conf": conf,
                    "left": int(tsv_data["left"][i]),
                    "top": int(tsv_data["top"][i]),
                    "width": int(tsv_data["width"][i]),
                    "height": int(tsv_data["height"][i]),
                    "block_num": int(tsv_data["block_num"][i]),
                    "par_num": int(tsv_data["par_num"][i]),
                    "line_num": int(tsv_data["line_num"][i]),
                }
            )

        avg_conf = round(sum(valid_confs) / len(valid_confs), 2) if valid_confs else None

        return {
            "engine": "tesseract",
            "full_text": text,
            "word_count": len(words),
            "char_count": len(text),
            "avg_confidence": avg_conf,
            "words": words,
        }


_DEFAULT_EXTRACTOR: BaseExtractor | None = None


def get_extractor() -> BaseExtractor:
    """Return the active extractor backend.

    To swap in a fine-tuned model later, instantiate your `BaseExtractor`
    subclass here (or call `set_extractor(...)`).
    """
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = TesseractExtractor()
    return _DEFAULT_EXTRACTOR


def set_extractor(extractor: BaseExtractor) -> None:
    """Override the active extractor backend (useful for models or tests)."""
    global _DEFAULT_EXTRACTOR
    _DEFAULT_EXTRACTOR = extractor


def _is_pdf_bytes(data: bytes) -> bool:
    return data.lstrip()[:5] == b"%PDF-"


def _render_pdf_document(
    doc: fitz.Document,
    *,
    dpi: int,
    grayscale: bool,
    enhance_contrast: bool,
) -> list[Image.Image]:
    pages: list[Image.Image] = []
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for page in doc:
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img = normalize_image(
            img,
            grayscale=grayscale,
            enhance_contrast=enhance_contrast,
        )
        pages.append(img)

    return pages


def render_input_to_pages(
    file_bytes_or_path: FileInput,
    *,
    filename: str | None = None,
    dpi: int = DEFAULT_DPI,
    grayscale: bool = False,
    enhance_contrast: bool = False,
) -> list[Image.Image]:
    """Render a PDF or image input into normalized RGB PIL page images.

    Args:
        file_bytes_or_path: Raw file bytes, string path, or `Path`.
        filename: Optional original filename (used to inspect extension for bytes).
        dpi: Rendering resolution for PDF pages (default 200 DPI).
        grayscale: Forwarded to `normalize_image`.
        enhance_contrast: Forwarded to `normalize_image`.

    Returns:
        List of normalized RGB `PIL.Image.Image` objects, one per page.
    """
    if isinstance(file_bytes_or_path, (bytes, bytearray)):
        data = bytes(file_bytes_or_path)
        if not data:
            raise EmptyFileError("Uploaded file is empty.")

        suffix = Path(filename).suffix.lower() if filename else ""
        if suffix and suffix not in SUPPORTED_EXTS:
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTS)}"
            )

        if suffix == ".pdf" or (not suffix and _is_pdf_bytes(data)):
            try:
                with fitz.open(stream=data, filetype="pdf") as doc:
                    return _render_pdf_document(
                        doc,
                        dpi=dpi,
                        grayscale=grayscale,
                        enhance_contrast=enhance_contrast,
                    )
            except fitz.FileDataError as exc:
                raise UnsupportedFileTypeError("Invalid or corrupted PDF file.") from exc

        try:
            with Image.open(BytesIO(data)) as raw_img:
                img = normalize_image(
                    raw_img,
                    grayscale=grayscale,
                    enhance_contrast=enhance_contrast,
                )
                return [img]
        except (UnidentifiedImageError, OSError) as exc:
            raise UnsupportedFileTypeError(
                "Could not decode input as a supported PDF or image."
            ) from exc

    path = Path(file_bytes_or_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.stat().st_size == 0:
        raise EmptyFileError(f"Input file is empty: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTS)}"
        )

    if suffix == ".pdf":
        with fitz.open(path) as doc:
            return _render_pdf_document(
                doc,
                dpi=dpi,
                grayscale=grayscale,
                enhance_contrast=enhance_contrast,
            )

    with Image.open(path) as raw_img:
        img = normalize_image(
            raw_img,
            grayscale=grayscale,
            enhance_contrast=enhance_contrast,
        )
        return [img]


def save_page_images(
    pages: list[Image.Image],
    stem: str,
    output_dir: Path,
) -> list[Path]:
    """Persist normalized page images as PNG files and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for page_idx, page_img in enumerate(pages, start=1):
        out_path = output_dir / f"{stem}_page_{page_idx}.png"
        page_img.save(out_path, format="PNG")
        saved_paths.append(out_path)
    return saved_paths


def extract_ocr(
    page_image: Image.Image,
    *,
    extractor: BaseExtractor | None = None,
) -> dict[str, Any]:
    """Run OCR on a single normalized page image.

    Returns a dictionary containing `full_text`, `word_count`, `char_count`,
    `avg_confidence`, and word-level bounding boxes with confidence scores.
    """
    active = extractor or get_extractor()
    return active.extract(page_image)
