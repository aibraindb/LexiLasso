import os, json, time
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ..lexi.service.runner import process_document
from ..lexi.utils import ensure_dir, make_doc_id
from rapidfuzz import fuzz

BASE_DATA = os.environ.get("LEXI_DATA","data")
BASE_OUT  = os.environ.get("LEXI_OUT","out")
ensure_dir(BASE_DATA); ensure_dir(BASE_OUT)

app = FastAPI()
app.mount("/data", StaticFiles(directory=BASE_DATA), name="data")
app.mount("/out",  StaticFiles(directory=BASE_OUT),  name="out")

def _out(doc_id:str)->str: return os.path.join(BASE_OUT, doc_id)
def _pdf(doc_id:str)->str: return os.path.join(BASE_DATA, f"{doc_id}.pdf")
def _load(p): 
    with open(p,"r",encoding="utf-8") as f: return json.load(f)

@app.post("/upload")
async def upload(pdf: UploadFile = File(...), backend: str = Form("tesseract")):
    doc_id = make_doc_id(pdf.filename or "doc")
    with open(_pdf(doc_id), "wb") as f: f.write(await pdf.read())
    res = process_document(_pdf(doc_id), _out(doc_id), backend=backend, annotate_tokens=True)
    return {"ok": True, "doc_id": doc_id, "pdf_url": f"/data/{doc_id}.pdf",
            "annotated_tokens_url": f"/out/{doc_id}/annotated_tokens.pdf", "out_dir": f"/out/{doc_id}", "stats": res}

@app.get("/doc/{doc_id}/tokens")
def tokens(doc_id:str): return _load(os.path.join(_out(doc_id),"tokens.json"))

@app.get("/doc/{doc_id}/segments")
def segments(doc_id:str): return _load(os.path.join(_out(doc_id),"segments.json"))

class LassoReq(BaseModel):
    doc_id: str; page: int; x0: float; y0: float; x1: float; y1: float
    join_lines: bool = True; y_tol: float = 8.0

@app.post("/lasso")
def lasso(req: LassoReq):
    toks = _load(os.path.join(_out(req.doc_id),"tokens.json"))["tokens"]
    x0,y0 = min(req.x0,req.x1), min(req.y0,req.y1)
    x1,y1 = max(req.x0,req.x1), max(req.y0,req.y1)
    inside=[t for t in toks if t["bbox"]["page"]==req.page and not(
        t["bbox"]["x1"]<x0 or t["bbox"]["x0"]>x1 or t["bbox"]["y1"]<y0 or t["bbox"]["y0"]>y1)]
    inside.sort(key=lambda t:(t["bbox"]["y0"],t["bbox"]["x0"]))
    lines=[]; cur=[]
    for t in inside:
        if not cur: cur=[t]; continue
        if abs(t["bbox"]["y0"]-cur[-1]["bbox"]["y0"])<=req.y_tol: cur.append(t)
        else: lines.append(cur); cur=[t]
    if cur: lines.append(cur)
    def _union(ln):
        xs0=[w["bbox"]["x0"] for w in ln]; ys0=[w["bbox"]["y0"] for w in ln]
        xs1=[w["bbox"]["x1"] for w in ln]; ys1=[w["bbox"]["y1"] for w in ln]
        return {"page": ln[0]["bbox"]["page"], "x0":min(xs0),"y0":min(ys0),"x1":max(xs1),"y1":max(ys1)}
    text = "\\n".join(" ".join(w["text"] for w in ln) for ln in lines) if req.join_lines else " ".join(w["text"] for w in inside)
    return {"text": text, "lines":[{"text":" ".join(w["text"] for w in ln), "bbox":_union(ln)} for ln in lines]}

class SearchReq(BaseModel):
    doc_id: str; query: str; topk: int = 5

@app.post("/search")
def search(req: SearchReq):
    segs = _load(os.path.join(_out(req.doc_id),"segments.json"))["segments"]
    q=req.query.lower().strip(); scored=[]
    for s in segs:
        txt=s["text"].lower().strip()
        score = fuzz.token_set_ratio(q, txt)
        if score>=60: scored.append({"score":int(score),"segment":s})
    scored.sort(key=lambda x:-x["score"])
    out=[]; seen=set()
    for it in scored:
        s=it["segment"]; b=s["bbox"]; key=(s["page"], round(b["y0"]/5))
        if key in seen: continue
        seen.add(key); out.append(it)
        if len(out)>=req.topk: break
    return {"matches":[{"score":it["score"],"page":it["segment"]["page"],"bbox":it["segment"]["bbox"],"text":it["segment"]["text"]} for it in out]}
