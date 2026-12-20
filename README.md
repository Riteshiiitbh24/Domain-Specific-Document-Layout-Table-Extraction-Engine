# Document Layout & Table Extraction Engine

Local-first pipeline for rendering PDFs/images, running OCR, heuristically parsing structured fields, and deterministically validating document totals.

## Architecture & Folder Tree

Pipeline flow:

`PDF / Image -> render (PyMuPDF @ 200 DPI) -> preprocess (Pillow) -> extract (Tesseract) -> parse (regex heuristics) -> validate (math/completeness/confidence)`

```text
doc-layout-extractor/
├── schema.json                # Target output JSON contract
├── requirements.txt           # Python dependencies
├── .gitignore
├── README.md
├── samples/                   # Drop input PDFs or images here
├── outputs/                   # Generated page PNGs and OCR dumps (gitignored)
│   ├── pages/
│   └── baseline_ocr/
├── src/
│   ├── __init__.py
│   ├── schemas.py             # Pydantic v2 models matching schema.json
│   ├── preprocess.py          # EXIF transpose, RGB normalization, optional grayscale/contrast
│   ├── extractor.py           # Decoupled page renderer & OCR backend wrapper
│   ├── parser.py              # Heuristic regex baseline parser
│   ├── validators.py          # Deterministic math, completeness & confidence checks
│   ├── api.py                 # FastAPI service (/health, /extract)
│   └── phase1_baseline.py     # Batch CLI runner over samples/
└── tests/
    └── test_validators.py     # Unit tests for validation logic
```

## Setup

System requirement: `tesseract-ocr` installed (e.g. `sudo apt install tesseract-ocr`).

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Locally

### 1. Batch baseline OCR CLI

Place PDFs or images in `samples/`, then run:

```bash
python -m src.phase1_baseline
```

Outputs are saved to `outputs/pages/` (rendered PNGs) and `outputs/baseline_ocr/` (`.txt` and `.json` word-box dumps).

### 2. FastAPI server

```bash
uvicorn src.api:app --reload
```

Interactive docs are served at `http://127.0.0.1:8000/docs`.

Example requests:

```bash
# Health check
curl http://127.0.0.1:8000/health

# Extract structured JSON (add ?include_raw_ocr=true for debug OCR output)
curl -X POST "http://127.0.0.1:8000/extract?include_raw_ocr=true" \
  -F "file=@samples/your_invoice.pdf"
```

Optional query parameters on `POST /extract`:
- `include_raw_ocr=true` — include raw OCR text, word boxes, and confidence metadata
- `grayscale=true` — desaturate pages before OCR
- `enhance_contrast=true` — apply autocontrast and contrast boost before OCR

### 3. Tests

```bash
pytest
```

## Phase 1 Failure Log

Track baseline OCR/parser failures here to guide preprocessing tweaks and future model fine-tuning.

| Sample File | Page | Failure Type (jumbled columns / broken table / misread digits / missed field) | Expected | Observed | Notes / Next Step |
| ----------- | ---- | ------------------------------------------------------------------------------ | -------- | -------- | ----------------- |
|             |      |                                                                                |          |          |                   |

## Swapping in a Future Fine-Tuned Model

`src/api.py` only depends on `render_input_to_pages(...)` and `extract_ocr(...)` in `src/extractor.py`. To replace Tesseract with a fine-tuned model (e.g., LayoutLMv3, Donut, or Florence-2):

1. Subclass `BaseExtractor` in `src/extractor.py` and implement `extract(self, page_image: Image.Image) -> dict`:
   ```python
   class LayoutLMv3Extractor(BaseExtractor):
       def __init__(self, model_path: str) -> None:
           ...

       def extract(self, page_image: Image.Image) -> dict:
           return {
               "engine": "layoutlmv3",
               "full_text": "...",
               "word_count": ...,
               "char_count": ...,
               "avg_confidence": ...,
               "words": [...],  # text, conf, left, top, width, height
           }
   ```
2. Return your new backend from `get_extractor()` in `src/extractor.py` (or call `set_extractor(LayoutLMv3Extractor(...))` at startup). No changes are required in `src/api.py`.
3. For end-to-end image-to-JSON models (like Donut or Florence-2), you can optionally bypass heuristic regexes in `src/parser.py` while keeping `src/validators.py` unchanged.
