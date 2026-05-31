"""EasyOCR wrapper for scanned images and PDF page renders."""

from __future__ import annotations

import io
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from app.config import settings
from app.utils.console_encoding import suppress_ml_progress_output

if TYPE_CHECKING:
    import easyocr


@lru_cache(maxsize=1)
def get_reader() -> easyocr.Reader:
    import easyocr

    with suppress_ml_progress_output():
        return easyocr.Reader(
            settings.easyocr_languages,
            gpu=settings.easyocr_gpu,
            verbose=False,
        )


def extract_text_from_image_bytes(image_bytes: bytes) -> str:
    """Run OCR on raw image bytes (PNG, JPEG, etc.)."""
    image = Image.open(io.BytesIO(image_bytes))
    if image.mode != "RGB":
        image = image.convert("RGB")
    array = np.array(image)
    return _run_ocr(array)


def extract_text_from_pil_image(image: Image.Image) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    return _run_ocr(np.array(image))


def _run_ocr(image_array: np.ndarray) -> str:
    reader = get_reader()
    with suppress_ml_progress_output():
        results = reader.readtext(image_array, detail=0, paragraph=True)
    if not results:
        return ""
    if isinstance(results[0], str):
        return "\n".join(results)
    return "\n".join(str(line) for line in results)
