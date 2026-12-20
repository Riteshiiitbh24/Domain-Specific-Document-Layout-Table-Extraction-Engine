"""Lightweight heuristic baseline parser from raw OCR output to ExtractedDocument."""

from __future__ import annotations

import re
from typing import Any, Optional

from src.schemas import DocumentType, ExtractedDocument, LineItem

_CURRENCY_SYMBOL_MAP = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "₹": "INR",
    "¥": "JPY",
}

_CURRENCY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|INR|CAD|AUD|JPY|CHF|SGD)\b", re.IGNORECASE)
_CURRENCY_SYMBOL_RE = re.compile(r"([$€£₹¥])")

_AMOUNT_PATTERN = r"[-]?[$€£₹¥]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})|\d+(?:\.\d{2}))"
_GENERIC_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"

_DOC_NUMBER_PATTERNS = [
    re.compile(
        r"\b(?:invoice|inv|receipt|statement|document|doc|order)\s*(?:no\.?|number|#)\s*:?\s*([A-Z0-9][A-Z0-9\-/]{2,})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:invoice|inv|receipt|statement|document|doc|order)\s*:\s*([A-Z0-9][A-Z0-9\-/]{2,})",
        re.IGNORECASE,
    ),
    re.compile(r"\b((?:INV|RCPT|STMT|DOC)[-#]?\d{3,}[A-Z0-9\-]*)\b", re.IGNORECASE),
]

_LABELED_DATE_RE = re.compile(
    r"\b(?:issue\s*date|invoice\s*date|date\s*issued|date)\s*[:#]?\s*"
    r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})",
    re.IGNORECASE,
)

_FALLBACK_DATE_PATTERNS = [
    re.compile(r"\b(\d{4}-\d{2}-\d{2})\b"),
    re.compile(r"\b(\d{1,2}[/\-]\d{1,2}[/\-]\d{4})\b"),
    re.compile(r"\b([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b"),
]

_SUBTOTAL_RE = re.compile(
    rf"\bsub[\s\-]?total\b[^0-9\-\n]{{0,20}}{_AMOUNT_PATTERN}",
    re.IGNORECASE,
)
_TAX_RE = re.compile(
    rf"\b(?:sales\s*tax|tax|vat|gst)\b(?:\s*\(?[\d.]+\s*%\)?)?[^0-9\-\n]{{0,20}}{_AMOUNT_PATTERN}",
    re.IGNORECASE,
)
_TOTAL_PATTERNS = [
    re.compile(
        rf"\b(?:grand\s*total|total\s*due|amount\s*due|balance\s*due|total\s*amount)\b[^0-9\-\n]{{0,20}}{_AMOUNT_PATTERN}",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?<!sub)(?<!sub\s)(?<!sub\-)\btotal\b[^0-9\-\n]{{0,20}}{_AMOUNT_PATTERN}",
        re.IGNORECASE,
    ),
]

_HEADER_LINE_RE = re.compile(
    r"\b(?:description|item|service|product)\b.*\b(?:qty|quantity|rate|price|amount|total)\b",
    re.IGNORECASE,
)
_SUMMARY_LINE_RE = re.compile(
    r"\b(?:sub[\s\-]?total|sales\s*tax|tax|vat|gst|grand\s*total|total\s*due|amount\s*due|balance\s*due|total|discount|shipping|payment)\b",
    re.IGNORECASE,
)
_NON_VENDOR_RE = re.compile(
    r"^(?:invoice|tax\s+invoice|receipt|statement|bill\s+to|ship\s+to|sold\s+to|date|page\s+\d+|http|www\.|\d)",
    re.IGNORECASE,
)

# Line item: "<description> <qty> [x|@] <unit_price> <amount>"
_LINE_ITEM_FULL_RE = re.compile(
    rf"^(?P<desc>.+?)\s+(?P<qty>{_GENERIC_NUM})\s*(?:[xX×@]\s*)?"
    rf"[$€£₹¥]?(?P<unit>{_GENERIC_NUM})\s+[$€£₹¥]?(?P<amount>\d{{1,3}}(?:,\d{{3}})*(?:\.\d{{2}})|\d+\.\d{{2}})\s*$"
)

# Fallback line item: "<description> <amount>"
_LINE_ITEM_SIMPLE_RE = re.compile(
    r"^(?P<desc>[A-Za-z].{2,}?)\s+[$€£₹¥]?(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d{2})|\d+\.\d{2})\s*$"
)


def parse_amount(raw: Optional[str]) -> Optional[float]:
    """Parse a currency/numeric string into a float, returning None on failure."""
    if raw is None:
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", raw.replace(",", ""))
    if not cleaned or cleaned in {"-", ".", "-."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _infer_document_type(text: str) -> DocumentType:
    lower = text.lower()
    if "invoice" in lower:
        return DocumentType.INVOICE
    if "receipt" in lower:
        return DocumentType.RECEIPT
    if "statement" in lower:
        return DocumentType.STATEMENT
    return DocumentType.OTHER


def _extract_vendor_name(lines: list[str]) -> Optional[str]:
    for line in lines[:8]:
        candidate = line.strip()
        if len(candidate) < 2 or len(candidate) > 80:
            continue
        if _NON_VENDOR_RE.match(candidate):
            continue
        if re.fullmatch(r"[\W\d_]+", candidate):
            continue
        return candidate
    return None


def _extract_document_number(text: str) -> Optional[str]:
    for pattern in _DOC_NUMBER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    return None


def _extract_issue_date(text: str) -> Optional[str]:
    labeled = _LABELED_DATE_RE.search(text)
    if labeled:
        return labeled.group(1).strip()
    for pattern in _FALLBACK_DATE_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip()
    return None


def _extract_currency(text: str) -> Optional[str]:
    code_match = _CURRENCY_CODE_RE.search(text)
    if code_match:
        return code_match.group(1).upper()
    sym_match = _CURRENCY_SYMBOL_RE.search(text)
    if sym_match:
        return _CURRENCY_SYMBOL_MAP.get(sym_match.group(1))
    return None


def _extract_labeled_amount(text: str, patterns: list[re.Pattern[str]]) -> Optional[float]:
    for pattern in patterns:
        matches = list(pattern.finditer(text))
        if matches:
            return parse_amount(matches[-1].group(1))
    return None


def _extract_line_items(lines: list[str]) -> list[LineItem]:
    header_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        if _HEADER_LINE_RE.search(line):
            header_idx = idx
            break

    candidate_lines = lines[header_idx + 1 :] if header_idx is not None else lines
    items: list[LineItem] = []

    for raw_line in candidate_lines:
        line = raw_line.strip()
        if not line:
            continue
        if header_idx is not None and _SUMMARY_LINE_RE.match(line):
            break
        if _SUMMARY_LINE_RE.search(line) and re.search(r"\d+\.\d{2}", line):
            continue
        if _HEADER_LINE_RE.search(line):
            continue

        full_match = _LINE_ITEM_FULL_RE.match(line)
        if full_match:
            desc = full_match.group("desc").strip(" -:")
            qty = parse_amount(full_match.group("qty"))
            unit_price = parse_amount(full_match.group("unit"))
            amount = parse_amount(full_match.group("amount"))
            if desc and amount is not None:
                items.append(
                    LineItem(
                        description=desc,
                        quantity=qty,
                        unit_price=unit_price,
                        amount=amount,
                    )
                )
                continue

        if header_idx is not None:
            simple_match = _LINE_ITEM_SIMPLE_RE.match(line)
            if simple_match:
                desc = simple_match.group("desc").strip(" -:")
                amount = parse_amount(simple_match.group("amount"))
                if desc and amount is not None:
                    items.append(
                        LineItem(
                            description=desc,
                            quantity=None,
                            unit_price=None,
                            amount=amount,
                        )
                    )

    return items


def parse_ocr_results(
    ocr_results: list[dict[str, Any]] | dict[str, Any],
) -> tuple[ExtractedDocument, dict[str, Any]]:
    """Map raw OCR page output(s) into an ExtractedDocument and debug metadata.

    Args:
        ocr_results: A single OCR result dict or a list of per-page dicts
            returned by `src.extractor.extract_ocr`.

    Returns:
        Tuple of `(ExtractedDocument, raw_ocr_metadata)`.
    """
    pages = ocr_results if isinstance(ocr_results, list) else [ocr_results]
    full_text = "\n\n".join((p.get("full_text") or "") for p in pages)
    lines = [line.strip() for line in full_text.splitlines() if line.strip()]

    all_words: list[dict[str, Any]] = []
    valid_confs: list[float] = []
    total_word_count = 0
    total_char_count = 0

    for page_idx, page in enumerate(pages, start=1):
        page_words = page.get("words") or []
        total_word_count += int(page.get("word_count", len(page_words)))
        total_char_count += int(page.get("char_count", len(page.get("full_text") or "")))
        for word in page_words:
            enriched = dict(word)
            enriched.setdefault("page", page_idx)
            all_words.append(enriched)
            conf = word.get("conf", -1.0)
            if isinstance(conf, (int, float)) and conf >= 0:
                valid_confs.append(float(conf))

    avg_confidence = (
        round(sum(valid_confs) / len(valid_confs), 2) if valid_confs else None
    )

    document = ExtractedDocument(
        document_type=_infer_document_type(full_text),
        vendor_name=_extract_vendor_name(lines),
        document_number=_extract_document_number(full_text),
        issue_date=_extract_issue_date(full_text),
        currency=_extract_currency(full_text),
        line_items=_extract_line_items(lines),
        subtotal=_extract_labeled_amount(full_text, [_SUBTOTAL_RE]),
        tax_amount=_extract_labeled_amount(full_text, [_TAX_RE]),
        total_amount=_extract_labeled_amount(full_text, _TOTAL_PATTERNS),
    )

    raw_ocr_metadata: dict[str, Any] = {
        "page_count": len(pages),
        "word_count": total_word_count,
        "char_count": total_char_count,
        "avg_confidence": avg_confidence,
        "full_text": full_text,
        "pages": pages,
        "words": all_words,
    }

    return document, raw_ocr_metadata
