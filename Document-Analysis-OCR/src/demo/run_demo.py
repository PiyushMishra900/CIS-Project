"""Demo runner: runs OCR on an image, cleans text, and (optionally) predicts document type."""
import argparse
from pathlib import Path
from ocr.ocr import ocr_image
from preprocessing.text_cleaning import clean_text
import os
import sys
from src.ocr.ocr import ocr_image

def run(input_path, model_path=None, do_preprocess=True):
    text = ocr_image(input_path, do_preprocess=do_preprocess)
    print("--- Raw OCR Output (truncated 1000 chars) ---\n")
    print(text[:1000])
    cleaned = clean_text(text)
    print("\n--- Cleaned Text (first 500 chars) ---\n")
    print(cleaned[:500])
    if model_path:
        try:
            from models.predict import predict
            pred = predict(model_path, [cleaned])
            print(f"\nPredicted label: {pred[0]}")
        except Exception as e:
            print("Could not run prediction:", e)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input image path')
    parser.add_argument('--model', required=False, help='Optional classifier model path')
    args = parser.parse_args()
    run(args.input, args.model)