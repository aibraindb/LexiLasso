from typing import List
from . import types as T
from ..schemas import Segment, BBox

def cluster_lines(tokens: List[T.OCRToken], y_tol: float = 8.0) -> List[Segment]:
    segs: List[Segment]=[]
    toks=sorted(tokens, key=lambda t:(t.bbox.page, t.bbox.y0, t.bbox.x0))
    cur: List[T.OCRToken]=[]; page=None; y=None
    for tok in toks:
        if page is None: page, y = tok.bbox.page, tok.bbox.y0; cur=[tok]; continue
        if tok.bbox.page!=page or abs(tok.bbox.y0-y)>y_tol:
            segs.append(_to_segment(cur)); page, y = tok.bbox.page, tok.bbox.y0; cur=[tok]
        else: cur.append(tok)
    if cur: segs.append(_to_segment(cur))
    return segs

def _to_segment(tokens: List[T.OCRToken]) -> Segment:
    p=tokens[0].bbox.page
    xs0=[t.bbox.x0 for t in tokens]; ys0=[t.bbox.y0 for t in tokens]
    xs1=[t.bbox.x1 for t in tokens]; ys1=[t.bbox.y1 for t in tokens]
    bbox=BBox(page=p, x0=min(xs0), y0=min(ys0), x1=max(xs1), y1=max(ys1))
    return Segment(page=p, text=" ".join(t.text for t in tokens), bbox=bbox, tokens=tokens)
