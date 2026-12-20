"""FastAPI service for local-first document layout and table extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.extractor import (
    SUPPORTED_EXTS,
    EmptyFileError,
    UnsupportedFileTypeError,
    extract_ocr,
    render_input_to_pages,
)
from src.parser import parse_ocr_results
from src.validators import validate_document

app = FastAPI(
    title="Document Layout & Table Extraction Engine",
    version="0.1.0",
    description="Local-first OCR, heuristic parsing, and deterministic validation API.",
)

_SUPPORTED_CONTENT_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/tiff",
    "application/octet-stream",
}


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.post("/extract")
async def extract_document(
    file: UploadFile = File(...),
    include_raw_ocr: bool = Query(
        False,
        description="Include raw OCR text, metadata, and word boxes in the response.",
    ),
    grayscale: bool = Query(
        False,
        description="Convert page images to grayscale during preprocessing.",
    ),
    enhance_contrast: bool = Query(
        False,
        description="Apply autocontrast and contrast boost during preprocessing.",
    ),
) -> dict[str, Any]:
    """Run render -> preprocess -> extract -> parse -> validate on an uploaded document."""
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    if suffix and suffix not in SUPPORTED_EXTS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file extension '{suffix}'. "
                f"Supported: {sorted(SUPPORTED_EXTS)}"
            ),
        )

    if file.content_type and file.content_type.lower() not in _SUPPORTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content type '{file.content_type}'.",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        pages = render_input_to_pages(
            payload,
            filename=filename or None,
            grayscale=grayscale,
            enhance_contrast=enhance_contrast,
        )
    except EmptyFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    if not pages:
        raise HTTPException(status_code=400, detail="No pages could be rendered from file.")

    page_ocr_results = [extract_ocr(page_img) for page_img in pages]
    parsed_doc, raw_ocr_metadata = parse_ocr_results(page_ocr_results)
    validated_doc = validate_document(
        parsed_doc,
        avg_confidence=raw_ocr_metadata.get("avg_confidence"),
        words=raw_ocr_metadata.get("words"),
    )

    response = validated_doc.model_dump(mode="json")
    if include_raw_ocr:
        response["raw_ocr"] = raw_ocr_metadata
    return response
