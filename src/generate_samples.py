"""Generate reproducible synthetic benchmark documents and ground-truth labels.

Produces clean scans, a vector PDF, a noisy/skewed scan, a multi-column
bordered statement, and an EXIF-rotated receipt inside `samples/`, plus
matching ground-truth JSON labels in `benchmarks/ground_truth/`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import pymupdf

SAMPLES_DIR = Path("samples")
BENCHMARKS_DIR = Path("benchmarks")
GROUND_TRUTH_DIR = BENCHMARKS_DIR / "ground_truth"
MANIFEST_PATH = BENCHMARKS_DIR / "manifest.json"

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)
_BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)
_MONO_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _write_ground_truth(stem: str, payload: dict[str, Any]) -> Path:
    GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GROUND_TRUTH_DIR / f"{stem}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def _generate_clean_invoice_png(samples_dir: Path) -> dict[str, Any]:
    stem = "clean_invoice_01"
    img = Image.new("RGB", (1400, 1000), color="white")
    draw = ImageDraw.Draw(img)

    title_font = _load_font(_BOLD_FONT_CANDIDATES, 42)
    head_font = _load_font(_BOLD_FONT_CANDIDATES, 26)
    body_font = _load_font(_MONO_FONT_CANDIDATES, 24)

    draw.text((80, 60), "Northwind Office Supplies", fill="#111111", font=title_font)
    draw.text((80, 125), "INVOICE", fill="#333333", font=head_font)
    draw.text((80, 180), "Invoice No: INV-2048", fill="#111111", font=body_font)
    draw.text((80, 220), "Issue Date: 2026-12-01", fill="#111111", font=body_font)
    draw.text((80, 260), "Currency: USD", fill="#111111", font=body_font)

    draw.line([(80, 330), (1320, 330)], fill="#222222", width=3)
    draw.text(
        (80, 350),
        "Description                     Qty     Price     Amount",
        fill="#111111",
        font=body_font,
    )
    draw.line([(80, 390), (1320, 390)], fill="#222222", width=2)

    rows = [
        "Ergonomic Keyboard                2     45.00      90.00",
        "USB-C Docking Station             1    120.00     120.00",
        "Monitor Stand                     3     25.00      75.00",
    ]
    y = 420
    for row in rows:
        draw.text((80, y), row, fill="#111111", font=body_font)
        y += 55

    draw.line([(80, y + 10), (1320, y + 10)], fill="#222222", width=2)
    y += 50
    draw.text((780, y), "Subtotal: $285.00", fill="#111111", font=body_font)
    draw.text((780, y + 50), "Tax (10%): $28.50", fill="#111111", font=body_font)
    draw.text((780, y + 105), "Total Due: $313.50", fill="#000000", font=head_font)

    out_path = samples_dir / f"{stem}.png"
    img.save(out_path, format="PNG")

    gt = {
        "document_type": "invoice",
        "vendor_name": "Northwind Office Supplies",
        "document_number": "INV-2048",
        "issue_date": "2026-12-01",
        "currency": "USD",
        "line_items": [
            {"description": "Ergonomic Keyboard", "quantity": 2.0, "unit_price": 45.0, "amount": 90.0},
            {"description": "USB-C Docking Station", "quantity": 1.0, "unit_price": 120.0, "amount": 120.0},
            {"description": "Monitor Stand", "quantity": 3.0, "unit_price": 25.0, "amount": 75.0},
        ],
        "subtotal": 285.0,
        "tax_amount": 28.5,
        "total_amount": 313.5,
    }
    _write_ground_truth(stem, gt)
    return {
        "sample_file": str(out_path),
        "ground_truth": str(GROUND_TRUTH_DIR / f"{stem}.json"),
        "category": "clean_scan",
        "description": "Clean single-column invoice PNG with monospace table alignment.",
    }


def _generate_clean_invoice_pdf(samples_dir: Path) -> dict[str, Any]:
    stem = "clean_invoice_02"
    out_path = samples_dir / f"{stem}.pdf"

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # US Letter

    page.insert_text((50, 72), "Cobalt Cloud Services", fontsize=22, fontname="helv")
    page.insert_text((50, 102), "TAX INVOICE", fontsize=13, fontname="helv")
    page.insert_text((50, 134), "Invoice No: INV-3095", fontsize=11, fontname="cour")
    page.insert_text((50, 154), "Issue Date: 2026-12-10", fontsize=11, fontname="cour")
    page.insert_text((50, 174), "Currency: USD", fontsize=11, fontname="cour")

    page.draw_line((50, 200), (562, 200), width=1.2)
    page.insert_text(
        (50, 218),
        "Description                     Qty     Price     Amount",
        fontsize=10.5,
        fontname="cour",
    )
    page.draw_line((50, 228), (562, 228), width=0.8)

    rows = [
        "GPU Compute Hours               10      12.50     125.00",
        "Object Storage Tier              5       8.00      40.00",
        "Managed Postgres Node            1      75.00      75.00",
    ]
    y = 252
    for row in rows:
        page.insert_text((50, y), row, fontsize=10.5, fontname="cour")
        y += 24

    page.draw_line((50, y + 4), (562, y + 4), width=0.8)
    page.insert_text((360, y + 32), "Subtotal: $240.00", fontsize=11, fontname="cour")
    page.insert_text((360, y + 54), "Tax (8%): $19.20", fontsize=11, fontname="cour")
    page.insert_text((360, y + 80), "Grand Total: $259.20", fontsize=12, fontname="helv")

    doc.save(out_path)
    doc.close()

    gt = {
        "document_type": "invoice",
        "vendor_name": "Cobalt Cloud Services",
        "document_number": "INV-3095",
        "issue_date": "2026-12-10",
        "currency": "USD",
        "line_items": [
            {"description": "GPU Compute Hours", "quantity": 10.0, "unit_price": 12.5, "amount": 125.0},
            {"description": "Object Storage Tier", "quantity": 5.0, "unit_price": 8.0, "amount": 40.0},
            {"description": "Managed Postgres Node", "quantity": 1.0, "unit_price": 75.0, "amount": 75.0},
        ],
        "subtotal": 240.0,
        "tax_amount": 19.2,
        "total_amount": 259.2,
    }
    _write_ground_truth(stem, gt)
    return {
        "sample_file": str(out_path),
        "ground_truth": str(GROUND_TRUTH_DIR / f"{stem}.json"),
        "category": "clean_pdf",
        "description": "Clean digital vector PDF rendered at 200 DPI via PyMuPDF.",
    }


def _generate_noisy_scan_png(samples_dir: Path) -> dict[str, Any]:
    stem = "noisy_scan_01"
    rng = random.Random(42)
    img = Image.new("RGB", (1200, 920), color=(232, 229, 222))
    draw = ImageDraw.Draw(img)

    title_font = _load_font(_BOLD_FONT_CANDIDATES, 32)
    body_font = _load_font(_FONT_CANDIDATES, 22)

    draw.text((70, 55), "Metro Hardware & Tools", fill=(55, 55, 55), font=title_font)
    draw.text((70, 108), "RECEIPT", fill=(70, 70, 70), font=body_font)
    draw.text((70, 155), "Receipt No: RCPT-8038", fill=(60, 60, 60), font=body_font)
    draw.text((70, 190), "Date: 2026-11-28", fill=(60, 60, 60), font=body_font)
    draw.text((70, 225), "Currency: USD", fill=(60, 60, 60), font=body_font)

    draw.line([(70, 275), (1120, 275)], fill=(90, 90, 90), width=2)
    draw.text((70, 292), "Item", fill=(60, 60, 60), font=body_font)
    draw.text((590, 292), "Qty", fill=(60, 60, 60), font=body_font)
    draw.text((740, 292), "Unit Price", fill=(60, 60, 60), font=body_font)
    draw.text((960, 292), "Amount", fill=(60, 60, 60), font=body_font)
    draw.line([(70, 328), (1120, 328)], fill=(90, 90, 90), width=2)

    rows = [
        ("Steel Bolt Pack M8", "5", "8.08", "40.40"),
        ("Torque Wrench 3/8 in", "1", "108.50", "108.50"),
        ("Safety Gloves Pair", "3", "6.30", "18.90"),
    ]
    y = 355
    for desc, qty, unit, amt in rows:
        draw.text((70, y), desc, fill=(65, 65, 65), font=body_font)
        draw.text((600, y), qty, fill=(65, 65, 65), font=body_font)
        draw.text((755, y), unit, fill=(65, 65, 65), font=body_font)
        draw.text((965, y), amt, fill=(65, 65, 65), font=body_font)
        y += 48

    draw.line([(70, y + 10), (1120, y + 10)], fill=(100, 100, 100), width=2)
    draw.text((700, y + 40), "Subtotal: $167.80", fill=(65, 65, 65), font=body_font)
    draw.text((700, y + 78), "Sales Tax: $13.42", fill=(65, 65, 65), font=body_font)
    draw.text((700, y + 120), "Total: $181.22", fill=(55, 55, 55), font=title_font)

    # Simulate low-contrast scan blur, slight skew, and speckle noise
    img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
    img = img.rotate(3.2, resample=Image.Resampling.BICUBIC, fillcolor=(226, 224, 218))
    pixels = img.load()
    width, height = img.size
    for _ in range(18000):
        px = rng.randrange(width)
        py = rng.randrange(height)
        delta = rng.randint(-45, 45)
        r, g, b = pixels[px, py]
        pixels[px, py] = (
            max(0, min(255, r + delta)),
            max(0, min(255, g + delta)),
            max(0, min(255, b + delta)),
        )

    out_path = samples_dir / f"{stem}.png"
    img.save(out_path, format="PNG")

    gt = {
        "document_type": "receipt",
        "vendor_name": "Metro Hardware & Tools",
        "document_number": "RCPT-8038",
        "issue_date": "2026-11-28",
        "currency": "USD",
        "line_items": [
            {"description": "Steel Bolt Pack M8", "quantity": 5.0, "unit_price": 8.08, "amount": 40.4},
            {"description": "Torque Wrench 3/8 in", "quantity": 1.0, "unit_price": 108.5, "amount": 108.5},
            {"description": "Safety Gloves Pair", "quantity": 3.0, "unit_price": 6.3, "amount": 18.9},
        ],
        "subtotal": 167.8,
        "tax_amount": 13.42,
        "total_amount": 181.22,
    }
    _write_ground_truth(stem, gt)
    return {
        "sample_file": str(out_path),
        "ground_truth": str(GROUND_TRUTH_DIR / f"{stem}.json"),
        "category": "noisy_scan",
        "description": "Low-contrast, blurred, 3.2-degree skewed receipt with speckle noise and tricky digits (8/0/3).",
    }


def _generate_multicolumn_statement_png(samples_dir: Path) -> dict[str, Any]:
    stem = "multicolumn_statement_01"
    img = Image.new("RGB", (1500, 1080), color="white")
    draw = ImageDraw.Draw(img)

    title_font = _load_font(_BOLD_FONT_CANDIDATES, 36)
    head_font = _load_font(_BOLD_FONT_CANDIDATES, 22)
    body_font = _load_font(_FONT_CANDIDATES, 20)

    # Two-column header block (causes reading-order interleaving in flat OCR)
    draw.rectangle([(60, 50), (720, 260)], outline="#555555", width=2)
    draw.text((80, 70), "Vertex Logistics Pvt Ltd", fill="#111111", font=title_font)
    draw.text((80, 125), "42 Industrial Estate, Sector 5", fill="#333333", font=body_font)
    draw.text((80, 160), "Bill To: Apex Retail Corp", fill="#333333", font=body_font)
    draw.text((80, 195), "Account ID: ACCT-7712", fill="#333333", font=body_font)

    draw.rectangle([(760, 50), (1440, 260)], outline="#555555", width=2)
    draw.text((785, 75), "MONTHLY STATEMENT", fill="#111111", font=head_font)
    draw.text((785, 120), "Statement No: STMT-4410", fill="#111111", font=body_font)
    draw.text((785, 155), "Issue Date: 2026-12-15", fill="#111111", font=body_font)
    draw.text((785, 190), "Terms: Net 30 | Currency: INR", fill="#111111", font=body_font)

    # Dense bordered table with multi-line wrapped description
    col_x = [60, 150, 720, 860, 1080, 1440]
    table_top = 310
    header_bottom = 365
    row_heights = [95, 65, 95]

    headers = ["SKU", "Description", "Qty", "Unit Price", "Amount"]
    draw.rectangle([(col_x[0], table_top), (col_x[-1], header_bottom)], fill="#eaeaea", outline="#222222", width=2)
    for x in col_x[1:-1]:
        draw.line([(x, table_top), (x, header_bottom)], fill="#222222", width=2)
    for idx, label in enumerate(headers):
        draw.text((col_x[idx] + 15, table_top + 15), label, fill="#111111", font=head_font)

    rows = [
        ("LD-10", "Cold-chain freight\nDelhi to Mumbai Hub", "2", "1500.00", "3000.00"),
        ("PK-22", "Pallet wrapping service", "4", "250.00", "1000.00"),
        ("WH-09", "Bonded warehouse storage\n(Zone B, 14 days)", "1", "800.00", "800.00"),
    ]
    y = header_bottom
    for (sku, desc, qty, unit, amt), height in zip(rows, row_heights):
        draw.rectangle([(col_x[0], y), (col_x[-1], y + height)], outline="#222222", width=2)
        for x in col_x[1:-1]:
            draw.line([(x, y), (x, y + height)], fill="#222222", width=2)
        draw.text((col_x[0] + 15, y + 18), sku, fill="#111111", font=body_font)
        draw.multiline_text((col_x[1] + 15, y + 14), desc, fill="#111111", font=body_font, spacing=8)
        draw.text((col_x[2] + 45, y + 18), qty, fill="#111111", font=body_font)
        draw.text((col_x[3] + 55, y + 18), unit, fill="#111111", font=body_font)
        draw.text((col_x[4] + 140, y + 18), amt, fill="#111111", font=body_font)
        y += height

    # Side-by-side notes panel (left) and totals box (right)
    draw.rectangle([(60, y + 40), (880, y + 250)], outline="#555555", width=2)
    draw.text((80, y + 60), "Remittance Notes", fill="#111111", font=head_font)
    draw.text((80, y + 100), "Reference STMT-4410 on wire transfer.", fill="#333333", font=body_font)
    draw.text((80, y + 135), "Questions? billing@vertex-logistics.example", fill="#333333", font=body_font)

    draw.rectangle([(920, y + 40), (1440, y + 250)], outline="#222222", width=2)
    draw.text((945, y + 65), "Subtotal: INR 4800.00", fill="#111111", font=body_font)
    draw.text((945, y + 110), "GST (18%): INR 864.00", fill="#111111", font=body_font)
    draw.line([(940, y + 155), (1420, y + 155)], fill="#222222", width=2)
    draw.text((945, y + 178), "Total Amount: INR 5664.00", fill="#000000", font=head_font)

    out_path = samples_dir / f"{stem}.png"
    img.save(out_path, format="PNG")

    gt = {
        "document_type": "statement",
        "vendor_name": "Vertex Logistics Pvt Ltd",
        "document_number": "STMT-4410",
        "issue_date": "2026-12-15",
        "currency": "INR",
        "line_items": [
            {"description": "Cold-chain freight Delhi to Mumbai Hub", "quantity": 2.0, "unit_price": 1500.0, "amount": 3000.0},
            {"description": "Pallet wrapping service", "quantity": 4.0, "unit_price": 250.0, "amount": 1000.0},
            {"description": "Bonded warehouse storage (Zone B, 14 days)", "quantity": 1.0, "unit_price": 800.0, "amount": 800.0},
        ],
        "subtotal": 4800.0,
        "tax_amount": 864.0,
        "total_amount": 5664.0,
    }
    _write_ground_truth(stem, gt)
    return {
        "sample_file": str(out_path),
        "ground_truth": str(GROUND_TRUTH_DIR / f"{stem}.json"),
        "category": "multicolumn",
        "description": "Two-column header/footer boxes with bordered table and wrapped multi-line descriptions.",
    }


def _generate_exif_rotated_receipt(samples_dir: Path) -> dict[str, Any]:
    stem = "rotated_receipt_01"
    img = Image.new("RGB", (1000, 760), color="white")
    draw = ImageDraw.Draw(img)

    head_font = _load_font(_BOLD_FONT_CANDIDATES, 30)
    body_font = _load_font(_MONO_FONT_CANDIDATES, 22)

    draw.text((70, 60), "Harbor Cafe & Bakery", fill="#111111", font=head_font)
    draw.text((70, 115), "RECEIPT", fill="#333333", font=body_font)
    draw.text((70, 160), "Receipt No: RCPT-5521", fill="#111111", font=body_font)
    draw.text((70, 198), "Date: 2026-12-18", fill="#111111", font=body_font)
    draw.text((70, 236), "Currency: USD", fill="#111111", font=body_font)
    draw.line([(70, 285), (920, 285)], fill="#222222", width=2)
    draw.text((70, 305), "Description              Qty    Price   Amount", fill="#111111", font=body_font)
    draw.line([(70, 340), (920, 340)], fill="#222222", width=2)
    draw.text((70, 365), "Espresso Roast             2     4.50     9.00", fill="#111111", font=body_font)
    draw.text((70, 410), "Sourdough Croissant        3     3.00     9.00", fill="#111111", font=body_font)
    draw.line([(70, 460), (920, 460)], fill="#222222", width=2)
    draw.text((520, 495), "Subtotal: $18.00", fill="#111111", font=body_font)
    draw.text((520, 535), "Tax: $1.80", fill="#111111", font=body_font)
    draw.text((520, 580), "Total: $19.80", fill="#000000", font=head_font)

    # Rotate pixels 90 deg CCW and set EXIF orientation=6 (90 CW) to verify exif_transpose
    rotated = img.rotate(90, expand=True)
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag: Rotate 90 CW

    out_path = samples_dir / f"{stem}.jpg"
    rotated.save(out_path, format="JPEG", quality=95, exif=exif)

    gt = {
        "document_type": "receipt",
        "vendor_name": "Harbor Cafe & Bakery",
        "document_number": "RCPT-5521",
        "issue_date": "2026-12-18",
        "currency": "USD",
        "line_items": [
            {"description": "Espresso Roast", "quantity": 2.0, "unit_price": 4.5, "amount": 9.0},
            {"description": "Sourdough Croissant", "quantity": 3.0, "unit_price": 3.0, "amount": 9.0},
        ],
        "subtotal": 18.0,
        "tax_amount": 1.8,
        "total_amount": 19.8,
    }
    _write_ground_truth(stem, gt)
    return {
        "sample_file": str(out_path),
        "ground_truth": str(GROUND_TRUTH_DIR / f"{stem}.json"),
        "category": "orientation_exif",
        "description": "Receipt JPEG stored rotated with EXIF orientation tag 6 to verify orientation normalization.",
    }


def generate_all(samples_dir: Path = SAMPLES_DIR) -> list[dict[str, Any]]:
    samples_dir.mkdir(parents=True, exist_ok=True)
    BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)

    manifest = [
        _generate_clean_invoice_png(samples_dir),
        _generate_clean_invoice_pdf(samples_dir),
        _generate_noisy_scan_png(samples_dir),
        _generate_multicolumn_statement_png(samples_dir),
        _generate_exif_rotated_receipt(samples_dir),
    ]
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    manifest = generate_all()
    print(f"Generated {len(manifest)} benchmark sample(s) in '{SAMPLES_DIR}':")
    for entry in manifest:
        print(f"  - {entry['sample_file']} [{entry['category']}]")


if __name__ == "__main__":
    main()
