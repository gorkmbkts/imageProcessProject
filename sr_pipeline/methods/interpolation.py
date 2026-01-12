from typing import Tuple

import cv2
import numpy as np


INTERP_MAP = {
    "nearest": cv2.INTER_NEAREST,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
}


def upscale(
    lr_img: np.ndarray,
    target_size: Tuple[int, int],
    method: str = "bicubic",
) -> np.ndarray:
    """
    Upscale LR image to target_size (width, height) using OpenCV resize.
    Returns float64 image.
    """
    if method not in INTERP_MAP:
        raise ValueError(f"Unknown interpolation method: {method}")
    interp_flag = INTERP_MAP[method]
    up = cv2.resize(lr_img, target_size, interpolation=interp_flag)
    return up.astype(np.float64)

