from typing import Tuple

import cv2
import numpy as np


def crop_to_divisible(img: np.ndarray, scale: int) -> np.ndarray:
    """Crop image so height/width are divisible by scale."""
    h, w = img.shape[:2]
    new_h = (h // scale) * scale
    new_w = (w // scale) * scale
    if new_h <= 0 or new_w <= 0:
        raise ValueError(f"Image too small for scale {scale}: ({h}, {w})")
    return img[:new_h, :new_w]


def degrade_image(
    hr_img: np.ndarray,
    scale: int,
    blur_kernel: int = 5,
    blur_sigma: float = 1.2,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Gaussian blur, downsample, and add Gaussian noise.

    Returns (hr_cropped, lr_image), both uint8.
    """
    if blur_kernel % 2 == 0:
        raise ValueError("blur_kernel must be odd.")
    hr_cropped = crop_to_divisible(hr_img, scale)
    blurred = cv2.GaussianBlur(hr_cropped, (blur_kernel, blur_kernel), blur_sigma, borderType=cv2.BORDER_REPLICATE)
    h, w = blurred.shape[:2]
    lr_size = (w // scale, h // scale)
    lr = cv2.resize(blurred, lr_size, interpolation=cv2.INTER_AREA).astype(np.float64)

    if rng is None:
        rng = np.random.default_rng()
    if noise_sigma > 0:
        noise = rng.normal(0, noise_sigma, size=lr.shape)
        lr += noise
    lr = np.clip(lr, 0, 255).astype(np.uint8)
    return hr_cropped, lr

