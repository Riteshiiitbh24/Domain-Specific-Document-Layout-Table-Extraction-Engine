"""Unit tests for deterministic document validation rules."""

from __future__ import annotations

from src.schemas import DocumentType, ExtractedDocument, LineItem
from src.validators import validate_document


def _make_valid_doc(**overrides) -> ExtractedDocument:
    data = {
        "document_type": DocumentType.INVOICE,
        "vendor_name": "Acme Supplies Ltd.",
        "document_number": "INV-1001",
        "issue_date": "2026-12-20",
        "currency": "USD",
        "line_items": [
            LineItem(description="Widget A", quantity=2, unit_price=15.0, amount=30.0),
            LineItem(description="Widget B", quantity=1, unit_price=20.0, amount=20.0),
        ],
        "subtotal": 50.0,
        "tax_amount": 5.0,
        "total_amount": 55.0,
    }
    data.update(overrides)
    return ExtractedDocument(**data)


def test_matching_totals_passes_without_review() -> None:
    doc = _make_valid_doc()
    result = validate_document(doc, avg_confidence=92.5)

    assert result.validation.line_items_sum_matches_subtotal is True
    assert result.validation.subtotal_plus_tax_matches_total is True
    assert result.validation.needs_review is False
    assert result.validation.review_reasons == []


def test_matching_totals_within_tolerance_and_float_precision() -> None:
    doc = _make_valid_doc(
        line_items=[
            LineItem(description="Item 1", quantity=1, unit_price=0.1, amount=0.1),
            LineItem(description="Item 2", quantity=1, unit_price=0.2, amount=0.2),
        ],
        subtotal=0.31,  # 0.01 difference (within tolerance)
        tax_amount=0.05,
        total_amount=0.36,
    )
    result = validate_document(doc, tolerance=0.01)

    assert result.validation.line_items_sum_matches_subtotal is True
    assert result.validation.subtotal_plus_tax_matches_total is True
    assert result.validation.needs_review is False


def test_mismatched_line_items_sum_vs_subtotal() -> None:
    doc = _make_valid_doc(subtotal=60.0, total_amount=65.0)
    result = validate_document(doc)

    assert result.validation.line_items_sum_matches_subtotal is False
    assert result.validation.subtotal_plus_tax_matches_total is True
    assert result.validation.needs_review is True
    assert any("Line items sum" in r for r in result.validation.review_reasons)


def test_mismatched_subtotal_plus_tax_vs_total() -> None:
    doc = _make_valid_doc(total_amount=59.99)
    result = validate_document(doc)

    assert result.validation.line_items_sum_matches_subtotal is True
    assert result.validation.subtotal_plus_tax_matches_total is False
    assert result.validation.needs_review is True
    assert any("Subtotal + tax" in r for r in result.validation.review_reasons)


def test_missing_fields_flag_review_and_skip_unverifiable_math() -> None:
    doc = ExtractedDocument(
        document_type=DocumentType.OTHER,
        vendor_name=None,
        document_number=None,
        issue_date=None,
        currency=None,
        line_items=[],
        subtotal=None,
        tax_amount=None,
        total_amount=None,
    )
    result = validate_document(doc)

    assert result.validation.line_items_sum_matches_subtotal is None
    assert result.validation.subtotal_plus_tax_matches_total is None
    assert result.validation.needs_review is True
    assert any("vendor_name" in r for r in result.validation.review_reasons)
    assert any("document_number" in r for r in result.validation.review_reasons)
    assert any("No line items" in r for r in result.validation.review_reasons)


def test_missing_line_item_amount_flags_review() -> None:
    doc = _make_valid_doc(
        line_items=[
            LineItem(description="Widget A", quantity=2, unit_price=15.0, amount=30.0),
            LineItem(description="Widget B", quantity=1, unit_price=20.0, amount=None),
        ]
    )
    result = validate_document(doc)

    assert result.validation.line_items_sum_matches_subtotal is False
    assert result.validation.needs_review is True
    assert any("missing amount" in r for r in result.validation.review_reasons)


def test_low_ocr_confidence_flags_review() -> None:
    doc = _make_valid_doc()
    words = [
        {"text": "Acme", "conf": 42.0},
        {"text": "INV-1001", "conf": 50.0},
        {"text": "55.00", "conf": 90.0},
    ]
    result = validate_document(doc, avg_confidence=52.0, words=words)

    assert result.validation.line_items_sum_matches_subtotal is True
    assert result.validation.subtotal_plus_tax_matches_total is True
    assert result.validation.needs_review is True
    assert any("Low average OCR confidence" in r for r in result.validation.review_reasons)
    assert any("low-confidence words" in r for r in result.validation.review_reasons)
