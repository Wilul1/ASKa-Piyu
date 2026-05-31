"""PyMuPDF (fitz) utilities for digital text extraction and scanned-page rendering."""

from __future__ import annotations

from dataclasses import dataclass

import fitz
from PIL import Image

from app.config import settings
from app.utils.ocr.easyocr_engine import extract_text_from_pil_image


@dataclass
class PageExtraction:
    page_number: int
    text: str
    method: str  # "digital" | "ocr"


@dataclass
class PdfExtractionResult:
    pages: list[PageExtraction]
    used_ocr_fallback: bool

    @property
    def full_text(self) -> str:
        parts: list[str] = []
        for page in self.pages:
            if page.text.strip():
                parts.append(page.text.strip())
        return "\n\n".join(parts)


def extract_pdf(pdf_bytes: bytes) -> PdfExtractionResult:
    """
    Extract text from a multi-page PDF.

    Per page: use the text layer when sufficient; otherwise render and OCR.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = _extract_pages_hybrid(doc)
        used_ocr = any(p.method == "ocr" for p in pages)
        return PdfExtractionResult(pages=pages, used_ocr_fallback=used_ocr)
    finally:
        doc.close()


def _extract_pages_hybrid(doc: fitz.Document) -> list[PageExtraction]:
    zoom = settings.pdf_ocr_zoom
    matrix = fitz.Matrix(zoom, zoom)
    pages: list[PageExtraction] = []
    min_chars = settings.min_chars_per_page_for_digital_pdf

    for index in range(len(doc)):
        page = doc[index]
        digital = (page.get_text("text") or "").strip()

        if len(digital) >= min_chars:
            pages.append(
                PageExtraction(page_number=index + 1, text=digital, method="digital")
            )
            continue

        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        ocr_text = extract_text_from_pil_image(image).strip()

        # Prefer digital remnants merged with OCR when both exist on sparse pages
        if digital and ocr_text:
            combined = f"{digital}\n{ocr_text}".strip()
        else:
            combined = ocr_text or digital

        pages.append(
            PageExtraction(
                page_number=index + 1,
                text=combined,
                method="ocr" if ocr_text or not digital else "digital",
            )
        )

    return pages
