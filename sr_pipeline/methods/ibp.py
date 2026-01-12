import cv2
import numpy as np


def iterative_back_projection(
    lr_img: np.ndarray,
    scale: int,
    blur_kernel: int = 5,
    blur_sigma: float = 1.2,
    num_iters: int = 20,
    alpha: float = 0.2,
) -> np.ndarray:
    """
    Classic iterative back-projection.
    Operates on grayscale or color images. Returns float64 HR estimate.
    """
    if blur_kernel % 2 == 0:
        raise ValueError("blur_kernel must be odd.")
    lr = lr_img.astype(np.float64)
    h, w = lr.shape[:2]
    target_size = (w * scale, h * scale)

    hr_est = cv2.resize(lr, target_size, interpolation=cv2.INTER_CUBIC).astype(np.float64)

    for _ in range(num_iters):
        degraded = cv2.GaussianBlur(hr_est, (blur_kernel, blur_kernel), blur_sigma, borderType=cv2.BORDER_REPLICATE)
        lr_sim = cv2.resize(degraded, (w, h), interpolation=cv2.INTER_AREA)
        error = lr - lr_sim
        error_up = cv2.resize(error, target_size, interpolation=cv2.INTER_CUBIC)
        back_proj = cv2.GaussianBlur(error_up, (blur_kernel, blur_kernel), blur_sigma, borderType=cv2.BORDER_REPLICATE)
        hr_est = hr_est + alpha * back_proj
        hr_est = np.clip(hr_est, 0, 255)

    return hr_est.astype(np.float64)

