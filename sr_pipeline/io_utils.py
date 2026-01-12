import os
from typing import Iterable, List, Optional

import cv2
import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def ensure_dir(path: str) -> None:
    """Create directory tree if it does not exist."""
    if path == "":
        return
    os.makedirs(path, exist_ok=True)


def is_image_file(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in IMAGE_EXTS


def collect_image_paths(input_path: str, max_images: Optional[int] = None) -> List[str]:
    """Return sorted list of image file paths from a file or directory."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    paths: List[str] = []
    if os.path.isfile(input_path):
        if is_image_file(input_path):
            paths = [input_path]
    else:
        for root, _, files in os.walk(input_path):
            for name in files:
                candidate = os.path.join(root, name)
                if is_image_file(candidate):
                    paths.append(candidate)
        paths.sort()

    if max_images is not None:
        paths = paths[:max_images]
    return paths


def load_image(path: str) -> np.ndarray:
    """Load BGR image as uint8."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    return img


def save_image(path: str, image: np.ndarray) -> None:
    """Save image to disk, creating directories as needed."""
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path, image)


def filename_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]
