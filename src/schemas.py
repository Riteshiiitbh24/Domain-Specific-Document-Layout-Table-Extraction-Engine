"""Pydantic v2 schemas matching schema.json for structured document extraction."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    INVOICE = "invoice"
    RECEIPT = "receipt"
    STATEMENT = "statement"
    OTHER = "other"


class LineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None


class ValidationResult(BaseModel):
    line_items_sum_matches_subtotal: Optional[bool] = None
    subtotal_plus_tax_matches_total: Optional[bool] = None
    needs_review: bool = True
    review_reasons: list[str] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    document_type: DocumentType = DocumentType.OTHER
    vendor_name: Optional[str] = None
    document_number: Optional[str] = None
    issue_date: Optional[str] = None
    currency: Optional[str] = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None
    validation: ValidationResult = Field(default_factory=ValidationResult)
