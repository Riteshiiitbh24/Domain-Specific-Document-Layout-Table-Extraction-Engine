"""Deterministic validation checks for extracted documents."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Optional

from src.schemas import ExtractedDocument, ValidationResult

DEFAULT_TOLERANCE = 0.01
LOW_CONFIDENCE_THRESHOLD = 60.0
LOW_CONFIDENCE_WORD_RATIO = 0.20

_REQUIRED_FIELDS = (
    "vendor_name",
    "document_number",
    "issue_date",
    "currency",
    "subtotal",
    "tax_amount",
    "total_amount",
)


def _to_decimal(value: float) -> Decimal:
    return Decimal(str(value))


def validate_document(
    doc: ExtractedDocument,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    avg_confidence: Optional[float] = None,
    words: Optional[list[dict[str, Any]]] = None,
    low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    low_confidence_word_ratio: float = LOW_CONFIDENCE_WORD_RATIO,
) -> ExtractedDocument:
    """Run deterministic completeness, confidence, and arithmetic checks.

    Returns a copy of `doc` with its `validation` field populated.
    """
    reasons: list[str] = []
    tol = _to_decimal(tolerance)

    # 1. Missing required fields
    for field_name in _REQUIRED_FIELDS:
        if getattr(doc, field_name) is None:
            reasons.append(f"Missing required field: {field_name}")

    if not doc.line_items:
        reasons.append("No line items extracted")

    # 2. OCR confidence checks
    if avg_confidence is not None and avg_confidence < low_confidence_threshold:
        reasons.append(
            f"Low average OCR confidence: {avg_confidence:.1f} "
            f"(threshold: {low_confidence_threshold:.1f})"
        )

    if words:
        valid_confs = [
            float(w["conf"])
            for w in words
            if isinstance(w.get("conf"), (int, float)) and float(w["conf"]) >= 0
        ]
        if valid_confs:
            low_count = sum(1 for c in valid_confs if c < low_confidence_threshold)
            ratio = low_count / len(valid_confs)
            if ratio > low_confidence_word_ratio:
                reasons.append(
                    f"High proportion of low-confidence words: "
                    f"{low_count}/{len(valid_confs)} ({ratio:.0%}) below {low_confidence_threshold:.1f}"
                )

    # 3. Line items sum vs subtotal
    line_items_match: Optional[bool] = None
    if doc.line_items and doc.subtotal is not None:
        missing_amounts = [
            idx + 1 for idx, item in enumerate(doc.line_items) if item.amount is None
        ]
        if missing_amounts:
            line_items_match = False
            reasons.append(
                f"Cannot verify subtotal: line item(s) missing amount: {missing_amounts}"
            )
        else:
            items_sum = sum((_to_decimal(item.amount) for item in doc.line_items), Decimal("0"))
            subtotal_dec = _to_decimal(doc.subtotal)
            diff = abs(items_sum - subtotal_dec)
            line_items_match = diff <= tol
            if not line_items_match:
                reasons.append(
                    f"Line items sum ({items_sum:.2f}) does not match subtotal "
                    f"({subtotal_dec:.2f}); difference={diff:.2f}"
                )

    # 4. Subtotal + tax vs total
    subtotal_plus_tax_match: Optional[bool] = None
    if (
        doc.subtotal is not None
        and doc.tax_amount is not None
        and doc.total_amount is not None
    ):
        computed_total = _to_decimal(doc.subtotal) + _to_decimal(doc.tax_amount)
        total_dec = _to_decimal(doc.total_amount)
        diff = abs(computed_total - total_dec)
        subtotal_plus_tax_match = diff <= tol
        if not subtotal_plus_tax_match:
            reasons.append(
                f"Subtotal + tax ({computed_total:.2f}) does not match total_amount "
                f"({total_dec:.2f}); difference={diff:.2f}"
            )

    validation = ValidationResult(
        line_items_sum_matches_subtotal=line_items_match,
        subtotal_plus_tax_matches_total=subtotal_plus_tax_match,
        needs_review=bool(reasons),
        review_reasons=reasons,
    )
    return doc.model_copy(update={"validation": validation})
