"""Simple OCR wrapper using pytesseract and OpenCV."""
import pytesseract
from PIL import Image
import cv2
import numpy as np
import os
from .utils import preprocess_image

def ocr_image(path, lang='eng', psm=3, oem=3, do_preprocess=True):
    """
    Read image from path, optionally preprocess, and return extracted text.
    Args:
        path (str): image file path
        lang (str): tesseract language code
        psm (int): Page Segmentation Mode
        oem (int): OCR Engine mode
        do_preprocess (bool): apply preprocessing (grayscale, threshold)
    Returns:
        text (str)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    # Load image using OpenCV (keeps handling flexible)
    img = cv2.imread(path)
    if img is None:
        # try with PIL
        img = np.array(Image.open(path).convert('RGB'))[..., ::-1]

    if do_preprocess:
        img = preprocess_image(img)

    # Convert to RGB for PIL/pytesseract
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    config = f"--oem {oem} --psm {psm}"
    try:
        text = pytesseract.image_to_string(pil_img, lang=lang, config=config)
    except pytesseract.pytesseract.TesseractNotFoundError as e:
        raise RuntimeError("Tesseract is not installed or not found in PATH. Install system tesseract.") from e
    return text