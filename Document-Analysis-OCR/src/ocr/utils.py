"""Utility functions for image preprocessing before OCR."""
import cv2
import numpy as np

def preprocess_image(img, target_dpi=300, denoise=True):
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Use bilateral filter to preserve edges
    if denoise:
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
    # Adaptive thresholding
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 15, 11)
    # Optional: morphological opening to remove small noise
    kernel = np.ones((1,1), np.uint8)
    opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    return opened