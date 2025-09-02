import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
from .backends.tesseract_backend import TesseractBackend
from .backends.paddle_backend import PaddleBackend
from . import types as T
from .layout import cluster_lines

def _maybe_paddle():
    try: return PaddleBackend()
    except Exception: return None

class OCRAgent:
    def __init__(self, backend: str | None = None):
        self.backends = []
        backend_env = (backend or os.environ.get("OCR_BACKEND","")).lower()
        if backend_env == "paddle":
            pb=_maybe_paddle(); 
            if pb: self.backends.append(pb)
        elif backend_env == "tesseract":
            self.backends.append(TesseractBackend())
        else:
            self.backends.append(TesseractBackend())
            pb=_maybe_paddle()
            if pb: self.backends.append(pb)

    def run(self, pdf_path: str):
        results: List[List[T.OCRToken]] = []
        with ThreadPoolExecutor(max_workers=max(1,len(self.backends))) as ex:
            futs={ex.submit(b.run, pdf_path): b for b in self.backends}
            for fut in as_completed(futs): results.append(fut.result())
        merged=[t for toks in results for t in toks]
        out: List[T.OCRToken]=[]
        for i,t in enumerate(merged):
            boost=0.0
            for j,u in enumerate(merged):
                if j==i: continue
                if t.text==u.text and t.bbox.page==u.bbox.page:
                    if not (t.bbox.x1<u.bbox.x0 or t.bbox.x0>u.bbox.x1 or t.bbox.y1<u.bbox.y0 or t.bbox.y0>u.bbox.y1):
                        boost+=0.1
            conf=min(1.0, t.conf+boost)
            out.append(T.OCRToken(text=t.text, conf=conf, bbox=t.bbox, source=t.source))
        segments=cluster_lines(out)
        return out, segments
