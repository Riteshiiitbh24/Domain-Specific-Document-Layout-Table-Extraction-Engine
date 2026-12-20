# Document Layout & Table Extraction Engine

Local-first pipeline for rendering PDFs/images, running OCR, heuristically parsing structured fields, deterministically validating document totals, and benchmarking baseline OCR failure modes.

## Key Capabilities

- **Multi-stage ingestion & baseline OCR**: Renders PDFs via PyMuPDF (standardized to 200 DPI) and normalizes image orientation/channels via Pillow (EXIF transpose, RGB conversion, optional grayscale/contrast enhancement), dumping `.txt` and word-level bounding-box + confidence `.json` outputs.
- **Structured schema & deterministic validation**: Pydantic v2 models (`DocumentType`, `LineItem`, `ValidationResult`, `ExtractedDocument`) matching `schema.json`, with exact `Decimal` subtotal, tax, and total reconciliation checks plus completeness and OCR-confidence review flags.
- **Reproducible OCR benchmarking & failure logging**: Synthetic benchmark suite (`src/generate_samples.py` + `src/benchmark.py`) spanning clean scans, a vector PDF, an EXIF-rotated receipt, a noisy/skewed scan, and a multi-column bordered statement to quantify field accuracy and log reading-order, table-merging, and digit-recognition failure modes.

## Architecture & Folder Tree

Pipeline flow:

`PDF / Image -> render (PyMuPDF @ 200 DPI) -> preprocess (Pillow) -> extract (Tesseract) -> parse (regex heuristics) -> validate (math/completeness/confidence)`

```text
doc-layout-extractor/
├── schema.json                # Target output JSON contract
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Pytest configuration
├── .gitignore
├── README.md
├── benchmarks/
│   ├── manifest.json          # Benchmark sample registry (category + paths)
│   └── ground_truth/          # Expected ExtractedDocument JSON labels
├── samples/                   # Synthetic + user-added input PDFs or images
├── outputs/                   # Generated PNGs, OCR dumps & benchmark reports (gitignored)
│   ├── pages/
│   ├── baseline_ocr/
│   ├── benchmark_report.json
│   └── benchmark_report.md
├── src/
│   ├── __init__.py
│   ├── schemas.py             # Pydantic v2 models matching schema.json
│   ├── preprocess.py          # EXIF transpose, RGB normalization, optional grayscale/contrast
│   ├── extractor.py           # Decoupled page renderer & OCR backend wrapper
│   ├── parser.py              # Heuristic regex baseline parser
│   ├── validators.py          # Deterministic math, completeness & confidence checks
│   ├── api.py                 # FastAPI service (/health, /extract)
│   ├── phase1_baseline.py     # Batch CLI runner over samples/
│   ├── generate_samples.py    # Generates clean, noisy, rotated & multi-column samples
│   └── benchmark.py           # Evaluates baseline OCR against ground truth
└── tests/
    ├── test_validators.py     # Unit tests for validation & reconciliation logic
    └── test_pipeline.py       # Unit tests for preprocessing, rendering, parser & API
```

## Setup

System requirement: `tesseract-ocr` installed (e.g. `sudo apt install tesseract-ocr`).

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Running Locally

### 1. Generate benchmark samples & run the Phase 1 benchmark

```bash
python -m src.generate_samples
python -m src.benchmark
```

Writes page PNGs to `outputs/pages/`, OCR dumps to `outputs/baseline_ocr/`, and benchmark summaries to `outputs/benchmark_report.json` and `outputs/benchmark_report.md`.

### 2. Batch baseline OCR CLI

Place PDFs or images in `samples/`, then run:

```bash
python -m src.phase1_baseline
```

Outputs are saved to `outputs/pages/` (rendered PNGs) and `outputs/baseline_ocr/` (`.txt` and `.json` word-box dumps).

### 3. FastAPI server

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
  -F "file=@samples/clean_invoice_01.png"
```

Optional query parameters on `POST /extract`:
- `include_raw_ocr=true` — include raw OCR text, word boxes, and confidence metadata
- `grayscale=true` — desaturate pages before OCR
- `enhance_contrast=true` — apply autocontrast and contrast boost before OCR

### 4. Tests

```bash
pytest -v
```

## Phase 1 Benchmark Summary (Tesseract 5.3.4 Baseline)

Measured via `python -m src.benchmark` across 5 samples (`clean_scan`, `clean_pdf`, `noisy_scan`, `multicolumn`, `orientation_exif`):

- **Scalar field accuracy:** `40/40` (`100.0%`)
- **Line-item amount recall:** `11/14` (`78.6%`)
- **Mean OCR confidence:** `94.55`
- **Flagged `needs_review`:** `1/5` (`multicolumn_statement_01.png`)

| Sample | Category | Words | Avg Conf | Fields Matched | Line Items | Needs Review | Latency (ms) |
| ------ | -------- | ----- | -------- | -------------- | ---------- | ------------ | ------------ |
| `clean_invoice_01.png` | clean_scan | 40 | 95.38 | 8/8 (100%) | 3/3 | False | 1041.5 |
| `clean_invoice_02.pdf` | clean_pdf | 43 | 95.4 | 8/8 (100%) | 3/3 | False | 1429.7 |
| `noisy_scan_01.png` | noisy_scan | 44 | 92.77 | 8/8 (100%) | 3/3 | False | 828.5 |
| `multicolumn_statement_01.png` | multicolumn | 86 | 94.55 | 8/8 (100%) | 0/3 | True | 1960.5 |
| `rotated_receipt_01.jpg` | orientation_exif | 32 | 94.66 | 8/8 (100%) | 2/2 | False | 831.3 |

## Phase 1 Failure Log

Baseline OCR/parser failures logged from `python -m src.benchmark` to guide preprocessing, layout reconstruction, and model fine-tuning (append real-world scans here as you test them).

| Sample File | Page | Failure Type | Expected | Observed | Notes / Next Step |
| ----------- | ---- | ------------ | -------- | -------- | ----------------- |
| `noisy_scan_01.png` | 1 | digit_recognition | `line_item[1].quantity=5.0` | `line_item[1].quantity=2.0` | Skew (3.2°), blur & speckle noise caused `5 -> 2`; add deskew + denoising + `qty * unit_price == amount` validation check. |
| `noisy_scan_01.png` | 1 | digit_recognition | `Steel Bolt Pack M8` | `Steel Bolt Pack Ms` | Noise/blur turned `8 -> s`; test adaptive thresholding or stronger OCR backend. |
| `multicolumn_statement_01.png` | 1 | table_merging | 3 line items | 0 line items extracted | Bordered table with wrapped descriptions broke regex row parser; correctly flagged `needs_review=True`. |
| `multicolumn_statement_01.png` | 1 | reading_order | Row-wise table order (`SKU -> Description -> Qty -> Unit Price -> Amount`) | Column-wise split (`Unit Price Amount` separated 7 lines after `SKU / Description`) | Flat Tesseract text detached numeric columns from descriptions; use bbox row/column clustering or a table/layout model. |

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
