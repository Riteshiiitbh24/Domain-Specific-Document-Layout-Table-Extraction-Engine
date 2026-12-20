"""Image normalization utilities using Pillow."""

from __future__ import annotations

from PIL import Image, ImageEnhance, ImageOps


def normalize_image(
    img: Image.Image,
    *,
    grayscale: bool = False,
    enhance_contrast: bool = False,
    contrast_factor: float = 1.5,
) -> Image.Image:
    """Normalize a page image before OCR or model inference.

    Always applies EXIF orientation transposition and returns an RGB image
    so downstream OCR engines and vision-language models receive a consistent
    3-channel input.

    Args:
        img: Source PIL Image.
        grayscale: If True, desaturate to grayscale before returning RGB.
        enhance_contrast: If True, apply autocontrast and contrast boost.
        contrast_factor: Contrast multiplier used when enhance_contrast is True.
    """
    normalized = ImageOps.exif_transpose(img)
    normalized = normalized.convert("RGB")

    if grayscale:
        normalized = ImageOps.grayscale(normalized).convert("RGB")

    if enhance_contrast:
        normalized = ImageOps.autocontrast(normalized)
        normalized = ImageEnhance.Contrast(normalized).enhance(contrast_factor)

    return normalized
