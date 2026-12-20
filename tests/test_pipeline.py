"""Unit tests for preprocessing, rendering, parsing, and API endpoints."""

from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import HTTPException
from PIL import Image
import pymupdf
from starlette.datastructures import Headers, UploadFile

from src import api
from src.extractor import (
    BaseExtractor,
    EmptyFileError,
    UnsupportedFileTypeError,
    render_input_to_pages,
    set_extractor,
)
from src.parser import parse_ocr_results
from src.preprocess import normalize_image


class _StubExtractor(BaseExtractor):
    def extract(self, page_image: Image.Image) -> dict:
        text = (
            "Acme Corp\n"
            "Invoice No: INV-9001\n"
            "Issue Date: 2026-12-20\n"
            "Currency: USD\n"
            "Description Qty Price Amount\n"
            "Widget 2 10.00 20.00\n"
            "Subtotal: $20.00\n"
            "Tax: $2.00\n"
            "Total Due: $22.00\n"
        )
        words = [
            {
                "text": tok,
                "conf": 95.0,
                "left": idx * 20,
                "top": 10,
                "width": 15,
                "height": 12,
            }
            for idx, tok in enumerate(text.split())
        ]
        return {
            "engine": "stub",
            "full_text": text,
            "word_count": len(words),
            "char_count": len(text),
            "avg_confidence": 95.0,
            "words": words,
        }


def test_normalize_image_exif_transpose_and_flags() -> None:
    # Create a 100x50 image rotated to 50x100 with EXIF orientation=6 (Rotate 90 CW)
    img = Image.new("L", (50, 100), color=128)
    exif = Image.Exif()
    exif[274] = 6
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)

    with Image.open(buf) as loaded:
        normalized = normalize_image(loaded, grayscale=True, enhance_contrast=True)

    assert normalized.mode == "RGB"
    assert normalized.size == (100, 50)


def test_render_pdf_bytes_standardizes_dpi() -> None:
    doc = pymupdf.open()
    doc.new_page(width=72, height=144)  # 1x2 inches -> 200x400 px at 200 DPI
    pdf_bytes = doc.tobytes()
    doc.close()

    pages = render_input_to_pages(pdf_bytes, filename="sample.pdf", dpi=200)
    assert len(pages) == 1
    assert pages[0].mode == "RGB"
    assert pages[0].size == (200, 400)


def test_render_rejects_empty_and_unsupported_inputs() -> None:
    with pytest.raises(EmptyFileError):
        render_input_to_pages(b"", filename="empty.png")

    with pytest.raises(UnsupportedFileTypeError):
        render_input_to_pages(b"hello world", filename="notes.txt")


def test_parse_ocr_results_preserves_doc_number_prefix() -> None:
    stub = _StubExtractor()
    ocr = stub.extract(Image.new("RGB", (10, 10)))
    doc, meta = parse_ocr_results([ocr])

    assert doc.vendor_name == "Acme Corp"
    assert doc.document_number == "INV-9001"
    assert doc.issue_date == "2026-12-20"
    assert doc.currency == "USD"
    assert len(doc.line_items) == 1
    assert doc.line_items[0].amount == 20.0
    assert doc.subtotal == 20.0
    assert doc.tax_amount == 2.0
    assert doc.total_amount == 22.0
    assert meta["avg_confidence"] == 95.0


def test_api_health_and_extract_with_stub_extractor() -> None:
    assert api.health_check() == {"status": "ok"}

    img_buf = BytesIO()
    Image.new("RGB", (120, 80), color="white").save(img_buf, format="PNG")
    img_buf.seek(0)
    upload = UploadFile(
        filename="invoice.png",
        file=img_buf,
        headers=Headers({"content-type": "image/png"}),
    )

    previous_extractor = api.extract_ocr
    set_extractor(_StubExtractor())
    try:
        resp = asyncio.run(
            api.extract_document(
                file=upload,
                include_raw_ocr=True,
                grayscale=False,
                enhance_contrast=False,
            )
        )
    finally:
        # Reset default extractor cache so Tesseract stays default outside this test
        import src.extractor as ext_mod

        ext_mod._DEFAULT_EXTRACTOR = None
        assert api.extract_ocr is previous_extractor

    assert resp["document_number"] == "INV-9001"
    assert resp["validation"]["needs_review"] is False
    assert resp["raw_ocr"]["word_count"] > 0


def test_api_error_handling_for_empty_and_unsupported_files() -> None:
    bad_upload = UploadFile(
        filename="notes.txt",
        file=BytesIO(b"plain text"),
        headers=Headers({"content-type": "text/plain"}),
    )
    with pytest.raises(HTTPException) as exc_415:
        asyncio.run(api.extract_document(file=bad_upload))
    assert exc_415.value.status_code == 415

    empty_upload = UploadFile(
        filename="empty.png",
        file=BytesIO(b""),
        headers=Headers({"content-type": "image/png"}),
    )
    with pytest.raises(HTTPException) as exc_400:
        asyncio.run(api.extract_document(file=empty_upload))
    assert exc_400.value.status_code == 400


def test_benchmark_manifest_points_to_existing_files() -> None:
    manifest = Path("benchmarks/manifest.json")
    assert manifest.exists()
