"""
Member 4 - Lab 4 & 5: Cropping, Resizing, Rescaling & Quantization
==================================================================
Implements all operations from Lab 4, 5:
- Image Cropping using NumPy array slicing img[y1:y2, x1:x2]
- Image Resizing using skimage.transform.resize
- Image Rescaling using skimage.transform.rescale (25%, 50%, 75%, etc.)
- Image Quantization (5-bit/32, 4-bit/16, 3-bit/8, 2-bit/4 levels) using np.linspace +
  np.digitize
"""

import numpy as np
from skimage.transform import rescale, resize


def crop_image(img: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> np.ndarray:
    """
    Crop image using NumPy slicing img[y1:y2, x1:x2] with bounds validation.
    """
    h, w = img.shape[:2]
    y_start = max(0, min(int(y1), h - 1))
    y_end = max(y_start + 1, min(int(y2), h))
    x_start = max(0, min(int(x1), w - 1))
    x_end = max(x_start + 1, min(int(x2), w))
    return img[y_start:y_end, x_start:x_end].copy()


def resize_image_skimage(img: np.ndarray, new_rows: int, new_cols: int) -> np.ndarray:
    """Resize image to (new_rows, new_cols) using skimage.transform.resize."""
    rows = max(8, int(new_rows))
    cols = max(8, int(new_cols))
    resized = resize(img, (rows, cols), preserve_range=True, anti_aliasing=True)
    return np.clip(resized, 0, 255).astype(np.uint8)


def rescale_image_skimage(img: np.ndarray, scale: float = 0.5) -> np.ndarray:
    """Rescale image by factor (e.g., 0.25, 0.5, 0.75) using skimage.transform.rescale."""
    factor = max(0.05, min(float(scale), 4.0))
    channel_axis = -1 if img.ndim == 3 else None
    rescaled = rescale(
        img,
        factor,
        channel_axis=channel_axis,
        preserve_range=True,
        anti_aliasing=factor < 1.0,
    )
    return np.clip(rescaled, 0, 255).astype(np.uint8)


def quantize_image(img: np.ndarray, bits: int = 3) -> np.ndarray:
    """
    Quantize image intensity/color values to 2**bits levels (Lab 4, 5 method).
    bits=5 -> 32 levels, bits=4 -> 16 levels, bits=3 -> 8 levels, bits=2 -> 4 levels.
    """
    bits = max(1, min(int(bits), 8))
    levels = 2 ** bits
    max_val = int(img.max())
    if max_val == 0:
        return img.copy()

    bins = np.linspace(0, max_val, levels)
    digitized = np.digitize(img, bins)
    # Clamp indices to [0, len(bins) - 1] so pixel == max_val never goes out of range
    idx = np.clip(digitized - 1, 0, len(bins) - 1)
    quantized = bins[idx]
    return np.clip(quantized, 0, 255).astype(np.uint8)
