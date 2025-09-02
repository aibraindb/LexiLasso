from typing import List, Optional, Dict, Any, TypedDict
from pydantic import BaseModel

class BBox(BaseModel):
    page: int
    x0: float; y0: float; x1: float; y1: float

class OCRToken(BaseModel):
    text: str; conf: float; bbox: BBox; source: str = "tesseract"

class Segment(BaseModel):
    page: int; text: str; bbox: BBox; tokens: List[OCRToken]

class Field(BaseModel):
    id: str = ""; key: str = ""; label: str = ""; value: str
    category: str = "Generic"; confidence: float = 0.0; source: str = ""
    bbox: Optional[BBox] = None; bboxes: Optional[List[BBox]] = None

class Entity(BaseModel):
    label: str; text: str; bbox: Optional[BBox] = None; page: Optional[int] = None

class State(TypedDict, total=False):
    pdf_path: str; out_dir: str; root_index: Optional[str]
    fibo_path: Optional[str]; overlay_mode: str
    tokens: List[OCRToken]; segments: List[Segment]
    embeddings: Any; fields: List[Field]; entities: List[Entity]
    overlay_json: str; annotated_pdf: str; fields_json: str; entities_json: str
    doc_index_json: str; fibo_index_json: str; pca_png: str; kl_json: str
