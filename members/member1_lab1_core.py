"""
Member 1 - Lab 1: Basic Concepts of Python & OOP
================================================
Implements an OOP-based ImageDocument manager demonstrating classes,
encapsulation, properties, and basic image I/O (OpenCV BGR/RGB & PIL)
plus reset, save, and metadata inspection.
"""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image


class ImageDocument:
    """Encapsulates the uploaded original image and the current processed image."""

    def __init__(self) -> None:
        self._file_path: str | None = None
        self._original_rgb: np.ndarray | None = None
        self._current_img: np.ndarray | None = None
        self._mode_label: str = "None"
        self._history: list[tuple[str, np.ndarray]] = []

    @property
    def has_image(self) -> bool:
        """Return True when an image is loaded."""
        return self._original_rgb is not None and self._current_img is not None

    @property
    def file_path(self) -> str | None:
        """Return the path of the loaded image."""
        return self._file_path

    @property
    def original_rgb(self) -> np.ndarray | None:
        """Return a copy of the original RGB image."""
        return None if self._original_rgb is None else self._original_rgb.copy()

    @property
    def current_img(self) -> np.ndarray | None:
        """Return a copy of the current processed image."""
        return None if self._current_img is None else self._current_img.copy()

    @property
    def mode_label(self) -> str:
        """Return a human-readable label for the current image state."""
        return self._mode_label

    def load_image(self, path: str) -> np.ndarray:
        """Load an image from disk safely (including Unicode paths) as RGB."""
        raw_bytes = np.fromfile(path, dtype=np.uint8)
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if bgr is None:
            # Fallback to PIL for formats OpenCV may not decode directly
            with Image.open(path) as pil_img:
                rgb = np.array(pil_img.convert("RGB"))
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        self._file_path = path
        self._original_rgb = rgb
        self._current_img = rgb.copy()
        self._mode_label = "Original (RGB)"
        self._history.clear()
        return self.current_img

    def apply_result(self, new_img: np.ndarray, label: str) -> np.ndarray:
        """Push the previous state to history and store the newly converted image."""
        if not self.has_image:
            raise ValueError("No image loaded.")
        self._history.append((self._mode_label, self._current_img.copy()))
        self._current_img = new_img.copy()
        self._mode_label = label
        return self.current_img

    def undo(self) -> np.ndarray | None:
        """Revert to the previous image state if available."""
        if not self._history:
            return None
        prev_label, prev_img = self._history.pop()
        self._current_img = prev_img
        self._mode_label = prev_label
        return self.current_img

    def reset(self) -> np.ndarray:
        """Reset current image back to the original uploaded RGB image."""
        if not self.has_image:
            raise ValueError("No image loaded.")
        self._current_img = self._original_rgb.copy()
        self._mode_label = "Original (RGB)"
        self._history.clear()
        return self.current_img

    def save_current(self, output_path: str) -> None:
        """Save the current image to disk safely."""
        if not self.has_image:
            raise ValueError("No image to save.")
        img = self._current_img
        if img.ndim == 2:
            pil_img = Image.fromarray(img.astype(np.uint8), mode="L")
        elif img.ndim == 3 and img.shape[2] == 4:
            # CMYK 4-channel array: save as RGB-converted PNG/JPG or CMYK TIFF/JPEG
            ext = Path(output_path).suffix.lower()
            if ext in (".tif", ".tiff", ".jpg", ".jpeg"):
                pil_img = Image.fromarray(img.astype(np.uint8), mode="CMYK")
            else:
                pil_img = Image.fromarray(img.astype(np.uint8), mode="CMYK").convert("RGB")
        else:
            pil_img = Image.fromarray(img.astype(np.uint8), mode="RGB")
        pil_img.save(output_path)

    def get_info_dict(self) -> dict[str, str]:
        """Return summary metadata for both original and current images."""
        if not self.has_image:
            return {"Status": "No image loaded"}

        orig = self._original_rgb
        curr = self._current_img
        channels = 1 if curr.ndim == 2 else curr.shape[2]
        return {
            "File": Path(self._file_path).name if self._file_path else "N/A",
            "Original Size": f"{orig.shape[1]} x {orig.shape[0]} (3 ch)",
            "Current Size": f"{curr.shape[1]} x {curr.shape[0]} ({channels} ch)",
            "Current Mode": self._mode_label,
            "Dtype": str(curr.dtype),
            "Min / Max": f"{int(curr.min())} / {int(curr.max())}",
        }
