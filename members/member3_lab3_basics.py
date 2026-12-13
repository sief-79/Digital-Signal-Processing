"""
Member 3 - Lab 3: Basic Image Processing (OpenCV & PIL)
=======================================================
Implements all operations from Lab 3:
- RGB / BGR channel swap (demonstrating cv2 BGR vs RGB)
- RGB to Grayscale conversion
- Grayscale to Binary conversion with configurable threshold
- Image Rotation (90° CCW, 90° CW, 180°)
- PIL Thumbnail Resize
"""

import cv2
import numpy as np
from PIL import Image


def swap_rgb_bgr(img: np.ndarray) -> np.ndarray:
    """Swap R and B channels (demonstrates OpenCV BGR vs RGB reading from Lab 3)."""
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 4:
        rgb = Image.fromarray(img, mode="CMYK").convert("RGB")
        arr = np.array(rgb)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def convert_to_grayscale(img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB (or 4-channel CMYK) image to 2D Grayscale using OpenCV .
    If already 2D grayscale, returns a copy unchanged.
    """
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 4:
        rgb = np.array(Image.fromarray(img, mode="CMYK").convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def convert_grayscale_to_binary(img: np.ndarray, threshold: int = 128) -> np.ndarray:
    """
    Convert a grayscale (or color) image to a Binary image using cv2.threshold.
    As noted in Lab 3, color images are first converted to grayscale before thresholding.
    """
    gray = convert_to_grayscale(img)
    _, binary = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
    return binary


def rotate_image(img: np.ndarray, direction: str = "90_ccw") -> np.ndarray:
    """
    Rotate image using cv2.rotate.
    direction: '90_ccw', '90_cw', or '180'.
    """
    mapping = {
        "90_ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "90_cw": cv2.ROTATE_90_CLOCKWISE,
        "180": cv2.ROTATE_180,
    }
    code = mapping.get(direction, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv2.rotate(img, code)


def resize_with_pil_thumbnail(img: np.ndarray, max_width: int = 340, max_height: int = 200) -> np.ndarray:
    """Resize image preserving aspect ratio using PIL Image.thumbnail (Lab 3)."""
    max_w = max(16, int(max_width))
    max_h = max(16, int(max_height))

    if img.ndim == 2:
        pil_img = Image.fromarray(img, mode="L")
    elif img.shape[2] == 4:
        pil_img = Image.fromarray(img, mode="CMYK").convert("RGB")
    else:
        pil_img = Image.fromarray(img, mode="RGB")

    pil_img.thumbnail((max_w, max_h))
    return np.array(pil_img)
