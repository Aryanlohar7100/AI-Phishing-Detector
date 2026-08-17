"""
OCR Module for AI Phishing Email Detector.
Extracts text from images (screenshots, photos, scans) using RapidOCR.
"""

import io
import numpy as np
from PIL import Image

try:
    from rapidocr_onnxruntime import RapidOCR
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


class OCREngine:
    """
    Lightweight OCR Engine wrapper around RapidOCR.
    """

    def __init__(self):
        self.engine = RapidOCR() if OCR_AVAILABLE else None

    def extract_text(self, image_input) -> str:
        """
        Extracts clean text from a PIL Image, bytes, or numpy array.

        Args:
            image_input: PIL Image, bytes, or numpy array.

        Returns:
            Extracted text string, or empty string if no readable text detected.
        """
        if not OCR_AVAILABLE or self.engine is None:
            return ""

        try:
            # Convert bytes / PIL Image to RGB numpy array
            if isinstance(image_input, bytes):
                image = Image.open(io.BytesIO(image_input)).convert("RGB")
                img_np = np.array(image)
            elif isinstance(image_input, Image.Image):
                img_np = np.array(image_input.convert("RGB"))
            elif isinstance(image_input, np.ndarray):
                img_np = image_input
            else:
                return ""

            result, _ = self.engine(img_np)
            if not result:
                return ""

            # RapidOCR returns list of items: [(bbox, text, confidence_score), ...]
            extracted_lines = []
            for item in result:
                if item and len(item) >= 2 and isinstance(item[1], str):
                    extracted_lines.append(item[1])

            return "\n".join(extracted_lines).strip()

        except Exception as e:
            print(f"OCR Processing Warning: {e}")
            return ""


if __name__ == "__main__":
    # Self-test using PIL to create a test image with text
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (600, 150), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((20, 40), "URGENT: Your account has been suspended. Click http://fake-bank.com", fill=(0, 0, 0))

    ocr = OCREngine()
    extracted = ocr.extract_text(img)
    print("--- OCR TEST OUTPUT ---")
    print(extracted)
