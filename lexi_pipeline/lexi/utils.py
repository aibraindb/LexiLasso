import os, json, hashlib, time
from pathlib import Path

def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True); return path

def save_json(obj, path: str) -> str:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f: json.dump(obj, f, indent=2)
    return path

def make_doc_id(name: str) -> str:
    h = hashlib.md5((name + str(time.time())).encode("utf-8")).hexdigest()[:12]; return h
