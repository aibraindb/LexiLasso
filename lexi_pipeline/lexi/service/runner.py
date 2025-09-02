import os, json
from ..ocr_agent.agent import OCRAgent
from ..ocr_agent.layout import cluster_lines
from ..utils import ensure_dir, save_json

def process_document(pdf_path: str, out_dir: str, backend: str | None = None, annotate_tokens: bool = True):
    ensure_dir(out_dir)
    ocr = OCRAgent(backend=backend)
    tokens, segments = ocr.run(pdf_path)
    save_json({"tokens":[t.model_dump() for t in tokens]}, os.path.join(out_dir, "tokens.json"))
    save_json({"segments":[s.model_dump() for s in segments]}, os.path.join(out_dir, "segments.json"))
    if annotate_tokens:
        try:
            import fitz
            doc = fitz.open(pdf_path)
            for s in [*map(lambda x: x, segments)]:
                p=s.page-1
                if p<0 or p>=len(doc): continue
                r=fitz.Rect(s.bbox.x0, s.bbox.y0, s.bbox.x1, s.bbox.y1)
                a=doc[p].add_rect_annot(r); a.set_colors(stroke=(0.2,0.6,1.0), fill=(0.2,0.6,1.0))
                a.set_border(width=0.4); a.update(opacity=0.08)
            doc.save(os.path.join(out_dir,"annotated_tokens.pdf")); doc.close()
        except Exception: pass
    return {"ok": True, "tokens": len(tokens), "segments": len(segments)}
