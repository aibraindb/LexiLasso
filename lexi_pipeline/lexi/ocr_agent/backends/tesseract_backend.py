import pytesseract
from pytesseract import Output
from pdf2image import convert_from_path
from typing import List
from .base import OCRBackend
from .. import types as T

class TesseractBackend(OCRBackend):
    name = "tesseract"
    def run(self, pdf_path: str) -> List[T.OCRToken]:
        pages = convert_from_path(pdf_path, dpi=300)
        all_tokens: List[T.OCRToken] = []
        for pageno, img in enumerate(pages, start=1):
            data = pytesseract.image_to_data(img, output_type=Output.DICT)
            n = len(data["text"])
            for i in range(n):
                text = data["text"][i].strip()
                if not text: continue
                conf_raw = data["conf"][i]
                try: conf = max(0.0, float(conf_raw)) / 100.0
                except: conf = 0.0
                x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                all_tokens.append(T.OCRToken(text=text, conf=conf,
                    bbox=T.BBox(page=pageno, x0=float(x), y0=float(y), x1=float(x+w), y1=float(y+h)),
                    source=self.name))
        return all_tokens
