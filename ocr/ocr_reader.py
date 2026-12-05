"""On-demand OCR reader using Tesseract with image preprocessing."""

from typing import List, Optional

import cv2
import numpy as np

from app.logging_config import get_logger

logger = get_logger("ocr.reader")

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional in headless/minimal environments
    pytesseract = None  # type: ignore[assignment]


class OCRReader:
    """Extracts printed text from a captured frame using Tesseract OCR."""

    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        oem: int = 3,
        psm: int = 6,
        upscale_min_width: int = 800,
    ) -> None:
        self.oem = oem
        self.psm = psm
        self.upscale_min_width = upscale_min_width
        if pytesseract is not None and tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    @property
    def is_available(self) -> bool:
        """Return True if pytesseract is importable."""
        return pytesseract is not None

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Enhance printed text contrast and resolution before OCR."""
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        h, w = image.shape[:2]
        if w < self.upscale_min_width and w > 0:
            scale = self.upscale_min_width / float(w)
            image = cv2.resize(
                image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_CUBIC,
            )

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.GaussianBlur(enhanced, (3, 3), 0)
        return denoised

    def read(self, image: np.ndarray) -> List[str]:
        """Run OCR on a BGR/grayscale image and return cleaned non-empty lines."""
        if pytesseract is None:
            logger.warning("pytesseract is not installed; OCR unavailable.")
            return []

        processed = self.preprocess(image)
        config = f"--oem {self.oem} --psm {self.psm}"
        try:
            text = pytesseract.image_to_string(processed, config=config)
        except Exception as exc:
            logger.error("Tesseract OCR failed: %s", exc)
            return []

        return [line.strip() for line in text.split("\n") if line.strip()]
