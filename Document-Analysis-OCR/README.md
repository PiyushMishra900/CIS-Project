# Document Analysis with OCR — Preliminary AI Models (Python)

This repository provides a starter scaffold for building preliminary AI models for document analysis using OCR (Tesseract), basic NLP, and a simple ML classifier for document type detection.

## Features
- OCR wrapper using Tesseract (`pytesseract`) and OpenCV
- Text cleaning and basic preprocessing
- TF-IDF + Logistic Regression baseline classifier for document type
- Predict script and demo runner
- Clear project structure to extend for advanced models (LayoutLM, transformer-based OCR, etc.)

## Requirements
- Python 3.9+
- Tesseract OCR (system binary) — install separately:
  - macOS (Homebrew): `brew install tesseract`
  - Ubuntu: `sudo apt-get install tesseract-ocr`
- Python packages: `pip install -r requirements.txt`

## Quick start
1. Install system dependency (Tesseract).
2. Create a venv, activate it.
3. `pip install -r requirements.txt`
4. Place sample scanned documents (png/jpg/pdf) in `data/raw/`
5. Run demo:
   `python src/demo/run_demo.py --input data/raw/sample.jpg`

## Folder structure
```
document-analysis-ocr/
├─ data/
│  ├─ raw/                # place input images/PDFs here
├─ src/
│  ├─ ocr/
│  │  ├─ ocr.py
│  │  └─ utils.py
│  ├─ preprocessing/
│  │  └─ text_cleaning.py
│  ├─ models/
│  │  ├─ train_classifier.py
│  │  └─ predict.py
│  └─ demo/
│     └─ run_demo.py
├─ requirements.txt
└─ README.md
```

## Notes
- This is a starting point: replace the baseline classifier with fine-tuned transformers (e.g., LayoutLM, Donut) for production.
- OCR quality depends heavily on input image quality — consider image enhancement, deskewing, and DPI adjustments.

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/demo/run_demo.py --input data/raw/text.png
