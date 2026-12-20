"""Phase 1 batch runner for baseline OCR over files in `samples/`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly as `python src/phase1_baseline.py` or `python -m src.phase1_baseline`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extractor import (
    SUPPORTED_EXTS,
    extract_ocr,
    render_input_to_pages,
    save_page_images,
)

SAMPLES_DIR = Path("samples")
PAGES_DIR = Path("outputs/pages")
OCR_DIR = Path("outputs/baseline_ocr")


def main() -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    OCR_DIR.mkdir(parents=True, exist_ok=True)

    if not SAMPLES_DIR.exists():
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Created '{SAMPLES_DIR}'. Add sample PDFs or images and re-run.")
        return

    input_files = sorted(
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )

    if not input_files:
        print(f"No PDFs or images found in '{SAMPLES_DIR}'.")
        return

    summary: list[dict[str, object]] = []
    for file_path in input_files:
        page_images = render_input_to_pages(file_path)
        page_paths = save_page_images(page_images, file_path.stem, PAGES_DIR)

        for page_img, page_path in zip(page_images, page_paths):
            ocr_result = extract_ocr(page_img)
            ocr_result["page_image"] = str(page_path)

            out_json = OCR_DIR / f"{page_path.stem}.json"
            out_txt = OCR_DIR / f"{page_path.stem}.txt"

            out_txt.write_text(ocr_result["full_text"], encoding="utf-8")
            out_json.write_text(json.dumps(ocr_result, indent=2), encoding="utf-8")

            summary.append(
                {
                    "source": file_path.name,
                    "page": page_path.name,
                    "words": ocr_result["word_count"],
                    "avg_confidence": ocr_result["avg_confidence"],
                    "txt_output": str(out_txt),
                }
            )

    print(f"Processed {len(summary)} page(s):")
    for item in summary:
        print(
            f"  - {item['page']}: {item['words']} words "
            f"(avg conf={item['avg_confidence']}) -> {item['txt_output']}"
        )


if __name__ == "__main__":
    main()
