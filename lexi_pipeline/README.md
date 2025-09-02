# Lexi Pipeline — Upload → OCR → Search/Highlight → Lasso/Edit

This is a working demo that lets you:
- Upload a PDF
- Choose OCR backend (Tesseract default, Paddle optional)
- Run OCR to produce tokens + segments
- View the PDF and highlight any matched field via fuzzy search
- Lasso a region to extract text; edit/move with audit (endpoints included)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start API (serves /data and /out)
uvicorn api.api:app --host 0.0.0.0 --port 8000 --reload

# Open the UI
python -m http.server -d web 8080
# visit http://localhost:8080/app.html
```

### System deps
- Tesseract OCR (`apt-get install tesseract-ocr tesseract-ocr-eng` or `brew install tesseract`)
- Poppler (`apt-get install poppler-utils` or `brew install poppler`)
