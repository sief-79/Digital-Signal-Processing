"""
Member 5 - Lab 6: Color Space Conversions (CMY, CMYK, HSV)
==========================================================
Implements all conversions from Lab 6:
- RGB/BGR to CMY: C = 1 - R, M = 1 - G, Y = 1 - B
- RGB to CMYK: K = 1 - max(R, G, B), C = (1 - R - K)/(1 - K), etc.
- RGB/BGR to HSV: cv2.cvtColor(..., cv2.COLOR_RGB2HSV)
"""

import cv2
import numpy as np
from PIL import Image


def ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Ensure any 2D grayscale, 3-channel, or 4-channel CMYK array is converted to 3-channel RGB uint8."""
    if img.ndim == 2:
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return np.array(Image.fromarray(img.astype(np.uint8), mode="CMYK").convert("RGB"))
    return img.astype(np.uint8)


def convert_to_cmy(img: np.ndarray, use_bgr_order: bool = False) -> np.ndarray:
    """
    Convert an image to CMY using Lab 6 formula:
      C = 1 - R, M = 1 - G, Y = 1 - B (normalized to 0..1 then scaled to uint8).
    If use_bgr_order=True, follows the exact cv2.imread BGR split order shown in Lab 6 cell 1.
    """
    rgb = ensure_rgb_uint8(img)
    norm = rgb.astype(np.float32) / 255.0
    if use_bgr_order:
        # Matches Lab 6 cell 1 where cv2.imread returned BGR and cv2.split gave B, G, R
        # Note: rgb[:, :, 0] is R, rgb[:, :, 2] is B
        r, g, b = cv2.split(norm)
        # In Lab 6 cell 1, cv2.imread read BGR so split gave (B,G,R) then C=1-R, M=1-G, Y=1-B
        c = 1.0 - r
        m = 1.0 - g
        y = 1.0 - b
    else:
        r, g, b = cv2.split(norm)
        c = 1.0 - r
        m = 1.0 - g
        y = 1.0 - b

    cmy = cv2.merge([c, m, y])
    return np.clip(cmy * 255.0, 0, 255).astype(np.uint8)


def convert_to_cmyk(img: np.ndarray) -> np.ndarray:
    """
    Convert an RGB image to 4-channel CMYK (uint8) using Lab 6 formula:
      K = 1 - max(R, G, B)
      C = (1 - R - K) / (1 - K + 1e-10)
      M = (1 - G - K) / (1 - K + 1e-10)
      Y = (1 - B - K) / (1 - K + 1e-10)
    """
    rgb = ensure_rgb_uint8(img).astype(np.float32) / 255.0
    r, g, b = cv2.split(rgb)

    k = 1.0 - np.maximum(np.maximum(r, g), b)
    c = (1.0 - r - k) / (1.0 - k + 1e-10)
    m = (1.0 - g - k) / (1.0 - k + 1e-10)
    y = (1.0 - b - k) / (1.0 - k + 1e-10)

    cmyk = cv2.merge([c, m, y, k])
    return np.clip(cmyk * 255.0, 0, 255).astype(np.uint8)


def convert_to_hsv(img: np.ndarray) -> np.ndarray:
    """Convert an RGB image to HSV using OpenCV (Lab 6)."""
    rgb = ensure_rgb_uint8(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def get_cmyk_channels_grid(cmyk: np.ndarray) -> np.ndarray:
    """
    Create a 2x2 labeled visual grid showing individual C, M, Y, K channels
    as RGB-tinted panels so users can inspect all 4 CMYK channels visually.
    """
    if cmyk.ndim != 3 or cmyk.shape[2] != 4:
        cmyk = convert_to_cmyk(cmyk)

    h, w, _ = cmyk.shape
    c, m, y, k = cv2.split(cmyk)

    # Render each ink channel visually (white paper minus ink)
    c_vis = np.stack([255 - c, np.full_like(c, 255), np.full_like(c, 255)], axis=-1)
    m_vis = np.stack([np.full_like(m, 255), 255 - m, np.full_like(m, 255)], axis=-1)
    y_vis = np.stack([np.full_like(y, 255), np.full_like(y, 255), 255 - y], axis=-1)
    k_vis = np.stack([255 - k, 255 - k, 255 - k], axis=-1)

    for panel, text in ((c_vis, "C"), (m_vis, "M"), (y_vis, "Y"), (k_vis, "K")):
        cv2.putText(panel, text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2,
                    cv2.LINE_AA)

    top = np.hstack([c_vis, m_vis])
    bottom = np.hstack([y_vis, k_vis])
    return np.vstack([top, bottom])
