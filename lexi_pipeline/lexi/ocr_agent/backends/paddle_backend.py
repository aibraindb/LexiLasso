from typing import List
try:
    from paddleocr import PaddleOCR
    _HAS_PADDLE=True
except Exception:
    _HAS_PADDLE=False
from pdf2image import convert_from_path
import numpy as np
from .base import OCRBackend
from .. import types as T

class PaddleBackend(OCRBackend):
    name="paddle"
    def __init__(self):
        if not _HAS_PADDLE: raise RuntimeError("PaddleOCR not installed")
        self.ocr=PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    def run(self, pdf_path: str) -> List[T.OCRToken]:
        toks: List[T.OCRToken]=[]
        pages=convert_from_path(pdf_path,dpi=300)
        for pageno, pil in enumerate(pages, start=1):
            img=np.array(pil)[:, :, ::-1]
            result=self.ocr.ocr(img, cls=True)
            for line in (result[0] or []):
                pts,(text,conf)=line
                xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
                toks.append(T.OCRToken(text=text, conf=float(conf),
                    bbox=T.BBox(page=pageno,x0=float(min(xs)),y0=float(min(ys)),x1=float(max(xs)),y1=float(max(ys))),
                    source=self.name))
        return toks
