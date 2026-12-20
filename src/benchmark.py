"""Benchmark baseline OCR, parsing, and validation against ground-truth labels.

Runs `render_input_to_pages -> extract_ocr -> parse_ocr_results -> validate_document`
on each entry in `benchmarks/manifest.json` (plus any extra files dropped in
`samples/`), writes `.txt`/`.json` dumps to `outputs/baseline_ocr/`, and emits
a structured summary to `outputs/benchmark_report.json` and
`outputs/benchmark_report.md`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extractor import extract_ocr, render_input_to_pages, save_page_images
from src.parser import parse_ocr_results
from src.validators import validate_document

MANIFEST_PATH = Path("benchmarks/manifest.json")
PAGES_DIR = Path("outputs/pages")
OCR_DIR = Path("outputs/baseline_ocr")
REPORT_JSON_PATH = Path("outputs/benchmark_report.json")
REPORT_MD_PATH = Path("outputs/benchmark_report.md")

SCALAR_FIELDS = (
    "document_type",
    "vendor_name",
    "document_number",
    "issue_date",
    "currency",
    "subtotal",
    "tax_amount",
    "total_amount",
)
NUMERIC_FIELDS = {"subtotal", "tax_amount", "total_amount"}


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _field_matches(field: str, expected: Any, observed: Any, tol: float = 0.01) -> bool:
    if expected is None and observed is None:
        return True
    if expected is None or observed is None:
        return False
    if field in NUMERIC_FIELDS:
        return abs(float(expected) - float(observed)) <= tol
    return _normalize_text(expected) == _normalize_text(observed)


def _classify_failures(
    *,
    category: str,
    gt: dict[str, Any],
    pred: dict[str, Any],
    field_results: dict[str, dict[str, Any]],
    avg_confidence: Optional[float],
    low_conf_ratio: float,
    full_text: str,
) -> list[dict[str, str]]:
    """Heuristically tag failure modes for the Phase 1 failure log."""
    failures: list[dict[str, str]] = []

    if avg_confidence is not None and avg_confidence < 65.0 or low_conf_ratio > 0.20:
        failures.append(
            {
                "type": "low_confidence",
                "expected": "avg_conf >= 65 and low_conf_ratio <= 20%",
                "observed": f"avg_conf={avg_confidence}, low_conf_ratio={low_conf_ratio:.0%}",
            }
        )

    for field in SCALAR_FIELDS:
        res = field_results[field]
        if res["match"]:
            continue
        exp = res["expected"]
        obs = res["observed"]
        if obs is None:
            ftype = "missing_field"
        elif field in NUMERIC_FIELDS:
            ftype = "digit_recognition"
        elif category == "multicolumn" and field in {"vendor_name", "document_number"}:
            ftype = "reading_order"
        else:
            ftype = "digit_recognition" if any(c.isdigit() for c in str(exp)) else "field_mismatch"
        failures.append(
            {
                "type": ftype,
                "expected": f"{field}={exp}",
                "observed": f"{field}={obs}",
            }
        )

    gt_items = gt.get("line_items") or []
    pred_items = pred.get("line_items") or []
    if len(pred_items) != len(gt_items):
        ftype = "table_merging" if category == "multicolumn" or pred_items else "broken_table"
        failures.append(
            {
                "type": ftype,
                "expected": f"{len(gt_items)} line items",
                "observed": f"{len(pred_items)} line items extracted",
            }
        )
    else:
        for idx, (g_item, p_item) in enumerate(zip(gt_items, pred_items), start=1):
            for num_key in ("quantity", "unit_price", "amount"):
                g_val = g_item.get(num_key)
                p_val = p_item.get(num_key)
                if g_val is not None and (p_val is None or abs(float(g_val) - float(p_val)) > 0.01):
                    failures.append(
                        {
                            "type": "digit_recognition",
                            "expected": f"line_item[{idx}].{num_key}={g_val}",
                            "observed": f"line_item[{idx}].{num_key}={p_val}",
                        }
                    )
            if _normalize_text(g_item.get("description")) != _normalize_text(p_item.get("description")):
                g_desc = str(g_item.get("description") or "")
                p_desc = str(p_item.get("description") or "")
                # Single-character alphanumeric confusion (e.g., M8 -> Ms) indicates OCR char/digit error
                is_char_confusion = (
                    len(g_desc) == len(p_desc)
                    and sum(1 for a, b in zip(g_desc, p_desc) if a != b) <= 2
                    and any(a.isdigit() != b.isdigit() for a, b in zip(g_desc, p_desc))
                )
                failures.append(
                    {
                        "type": (
                            "table_merging"
                            if category == "multicolumn"
                            else "digit_recognition"
                            if is_char_confusion
                            else "field_mismatch"
                        ),
                        "expected": f"line_item[{idx}].description={g_desc}",
                        "observed": f"line_item[{idx}].description={p_desc}",
                    }
                )

    # Detect detached column blocks or side-by-side interleaving in multi-column OCR text
    if category == "multicolumn":
        lines = [ln.strip() for ln in full_text.splitlines() if ln.strip()]
        if any(("Vertex" in ln or "Industrial" in ln) and ("STATEMENT" in ln or "STMT" in ln) for ln in lines):
            failures.append(
                {
                    "type": "reading_order",
                    "expected": "Separate left vendor block and right statement metadata block",
                    "observed": "Flat OCR merged left and right columns onto the same line",
                }
            )
        desc_idx = next((i for i, ln in enumerate(lines) if "SKU" in ln and "Description" in ln), None)
        price_idx = next((i for i, ln in enumerate(lines) if "Unit Price" in ln or "Amount" in ln), None)
        if desc_idx is not None and price_idx is not None and price_idx - desc_idx > 2:
            failures.append(
                {
                    "type": "reading_order",
                    "expected": "Row-wise table reading order (SKU -> Description -> Qty -> Unit Price -> Amount)",
                    "observed": (
                        f"Column-wise split: header '{lines[price_idx]}' separated "
                        f"{price_idx - desc_idx} lines after '{lines[desc_idx]}'"
                    ),
                }
            )

    return failures


def run_benchmark(
    manifest_path: Path = MANIFEST_PATH,
    *,
    grayscale: bool = False,
    enhance_contrast: bool = False,
) -> dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at '{manifest_path}'. Run `python -m src.generate_samples` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    OCR_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    total_fields = 0
    matched_fields = 0
    total_gt_items = 0
    exact_item_amount_hits = 0

    for entry in manifest:
        sample_path = Path(entry["sample_file"])
        gt_path = Path(entry["ground_truth"])
        category = entry.get("category", "unknown")
        gt = json.loads(gt_path.read_text(encoding="utf-8"))

        t0 = time.perf_counter()
        pages = render_input_to_pages(
            sample_path,
            grayscale=grayscale,
            enhance_contrast=enhance_contrast,
        )
        saved_pages = save_page_images(pages, sample_path.stem, PAGES_DIR)

        page_ocr_results = []
        for page_img, page_path in zip(pages, saved_pages):
            ocr = extract_ocr(page_img)
            ocr["page_image"] = str(page_path)
            (OCR_DIR / f"{page_path.stem}.txt").write_text(ocr["full_text"], encoding="utf-8")
            (OCR_DIR / f"{page_path.stem}.json").write_text(json.dumps(ocr, indent=2), encoding="utf-8")
            page_ocr_results.append(ocr)

        parsed_doc, raw_meta = parse_ocr_results(page_ocr_results)
        validated_doc = validate_document(
            parsed_doc,
            avg_confidence=raw_meta.get("avg_confidence"),
            words=raw_meta.get("words"),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        pred = validated_doc.model_dump(mode="json")
        field_results: dict[str, dict[str, Any]] = {}
        doc_matched = 0
        for field in SCALAR_FIELDS:
            ok = _field_matches(field, gt.get(field), pred.get(field))
            field_results[field] = {
                "expected": gt.get(field),
                "observed": pred.get(field),
                "match": ok,
            }
            total_fields += 1
            if ok:
                matched_fields += 1
                doc_matched += 1

        words = raw_meta.get("words") or []
        valid_confs = [
            float(w["conf"])
            for w in words
            if isinstance(w.get("conf"), (int, float)) and float(w["conf"]) >= 0
        ]
        low_conf_count = sum(1 for c in valid_confs if c < 60.0)
        low_conf_ratio = (low_conf_count / len(valid_confs)) if valid_confs else 0.0

        gt_items = gt.get("line_items") or []
        pred_items = pred.get("line_items") or []
        total_gt_items += len(gt_items)
        gt_amounts = [round(float(i["amount"]), 2) for i in gt_items if i.get("amount") is not None]
        pred_amounts = [round(float(i["amount"]), 2) for i in pred_items if i.get("amount") is not None]
        for amt in gt_amounts:
            if amt in pred_amounts:
                exact_item_amount_hits += 1
                pred_amounts.remove(amt)

        failures = _classify_failures(
            category=category,
            gt=gt,
            pred=pred,
            field_results=field_results,
            avg_confidence=raw_meta.get("avg_confidence"),
            low_conf_ratio=low_conf_ratio,
            full_text=raw_meta.get("full_text") or "",
        )

        results.append(
            {
                "sample": sample_path.name,
                "category": category,
                "pages": len(pages),
                "word_count": raw_meta["word_count"],
                "avg_confidence": raw_meta["avg_confidence"],
                "low_conf_word_ratio": round(low_conf_ratio, 4),
                "latency_ms": latency_ms,
                "field_accuracy": round(doc_matched / len(SCALAR_FIELDS), 4),
                "fields_matched": f"{doc_matched}/{len(SCALAR_FIELDS)}",
                "line_items_expected": len(gt_items),
                "line_items_extracted": len(pred_items),
                "validation": pred["validation"],
                "field_results": field_results,
                "failures": failures,
            }
        )

    valid_avg_confs = [r["avg_confidence"] for r in results if r["avg_confidence"] is not None]
    report = {
        "summary": {
            "documents_tested": len(results),
            "field_accuracy": round(matched_fields / total_fields, 4) if total_fields else 0.0,
            "fields_matched": f"{matched_fields}/{total_fields}",
            "line_item_amount_recall": (
                round(exact_item_amount_hits / total_gt_items, 4) if total_gt_items else 0.0
            ),
            "line_item_amounts_matched": f"{exact_item_amount_hits}/{total_gt_items}",
            "mean_avg_confidence": (
                round(sum(valid_avg_confs) / len(valid_avg_confs), 2) if valid_avg_confs else None
            ),
            "needs_review_count": sum(1 for r in results if r["validation"]["needs_review"]),
            "total_logged_failures": sum(len(r["failures"]) for r in results),
            "preprocessing": {"grayscale": grayscale, "enhance_contrast": enhance_contrast},
        },
        "documents": results,
    }

    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    REPORT_MD_PATH.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# Phase 1 Baseline OCR Benchmark Report",
        "",
        f"- **Documents tested:** {s['documents_tested']}",
        f"- **Scalar field accuracy:** {s['fields_matched']} ({s['field_accuracy']:.1%})",
        f"- **Line-item amount recall:** {s['line_item_amounts_matched']} ({s['line_item_amount_recall']:.1%})",
        f"- **Mean OCR confidence:** {s['mean_avg_confidence']}",
        f"- **Flagged `needs_review`:** {s['needs_review_count']}/{s['documents_tested']}",
        f"- **Logged failure instances:** {s['total_logged_failures']}",
        "",
        "## Per-Document Results",
        "",
        "| Sample | Category | Words | Avg Conf | Fields Matched | Line Items | Needs Review | Latency (ms) |",
        "| ------ | -------- | ----- | -------- | -------------- | ---------- | ------------ | ------------ |",
    ]
    for doc in report["documents"]:
        lines.append(
            f"| `{doc['sample']}` | {doc['category']} | {doc['word_count']} | "
            f"{doc['avg_confidence']} | {doc['fields_matched']} ({doc['field_accuracy']:.0%}) | "
            f"{doc['line_items_extracted']}/{doc['line_items_expected']} | "
            f"{doc['validation']['needs_review']} | {doc['latency_ms']} |"
        )

    lines.extend(
        [
            "",
            "## Failure Log",
            "",
            "| Sample | Failure Type | Expected | Observed |",
            "| ------ | ------------ | -------- | -------- |",
        ]
    )
    for doc in report["documents"]:
        for fail in doc["failures"]:
            exp = fail["expected"].replace("|", "/")
            obs = fail["observed"].replace("|", "/")
            lines.append(f"| `{doc['sample']}` | {fail['type']} | {exp} | {obs} |")

    return "\n".join(lines) + "\n"


def main() -> None:
    report = run_benchmark()
    s = report["summary"]
    print("Phase 1 Benchmark Summary:")
    print(f"  Documents tested:         {s['documents_tested']}")
    print(f"  Scalar field accuracy:    {s['fields_matched']} ({s['field_accuracy']:.1%})")
    print(f"  Line-item amount recall:  {s['line_item_amounts_matched']} ({s['line_item_amount_recall']:.1%})")
    print(f"  Mean OCR confidence:      {s['mean_avg_confidence']}")
    print(f"  Flagged needs_review:     {s['needs_review_count']}/{s['documents_tested']}")
    print(f"  Logged failure instances: {s['total_logged_failures']}")
    print(f"\nReports saved to:\n  - {REPORT_JSON_PATH}\n  - {REPORT_MD_PATH}")


if __name__ == "__main__":
    main()
