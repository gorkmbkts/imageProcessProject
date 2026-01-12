from typing import Dict, Tuple

import cv2
import numpy as np


def _to_float64(x: np.ndarray) -> np.ndarray:
    if x.dtype != np.float64:
        return x.astype(np.float64)
    return x


def mse(gt: np.ndarray, pred: np.ndarray) -> float:
    gt_f = _to_float64(gt)
    pr_f = _to_float64(pred)
    diff = gt_f - pr_f
    return float(np.mean(np.square(diff)))


def psnr(gt: np.ndarray, pred: np.ndarray, data_range: float = 255.0) -> float:
    mse_val = mse(gt, pred)
    if mse_val == 0:
        return float("inf")
    return float(10 * np.log10((data_range**2) / mse_val))


def _ssim_single_channel(
    gt: np.ndarray,
    pred: np.ndarray,
    data_range: float = 255.0,
    K1: float = 0.01,
    K2: float = 0.03,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    gt = _to_float64(gt)
    pred = _to_float64(pred)
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    mu_gt = cv2.GaussianBlur(gt, (win_size, win_size), sigma)
    mu_pr = cv2.GaussianBlur(pred, (win_size, win_size), sigma)

    mu_gt2 = mu_gt * mu_gt
    mu_pr2 = mu_pr * mu_pr
    mu_gt_pr = mu_gt * mu_pr

    sigma_gt2 = cv2.GaussianBlur(gt * gt, (win_size, win_size), sigma) - mu_gt2
    sigma_pr2 = cv2.GaussianBlur(pred * pred, (win_size, win_size), sigma) - mu_pr2
    sigma_gt_pr = cv2.GaussianBlur(gt * pred, (win_size, win_size), sigma) - mu_gt_pr

    numerator = (2 * mu_gt_pr + C1) * (2 * sigma_gt_pr + C2)
    denominator = (mu_gt2 + mu_pr2 + C1) * (sigma_gt2 + sigma_pr2 + C2)
    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def ssim(gt: np.ndarray, pred: np.ndarray, data_range: float = 255.0) -> float:
    """Compute SSIM; supports grayscale or color by channel averaging."""
    if gt.ndim == 2:
        return _ssim_single_channel(gt, pred, data_range=data_range)
    scores = []
    for c in range(gt.shape[2]):
        scores.append(_ssim_single_channel(gt[..., c], pred[..., c], data_range=data_range))
    return float(np.mean(scores))


def mae(gt: np.ndarray, pred: np.ndarray) -> float:
    gt_f = _to_float64(gt)
    pr_f = _to_float64(pred)
    return float(np.mean(np.abs(gt_f - pr_f)))


def compute_metrics(gt: np.ndarray, pred: np.ndarray, include_mae: bool = True) -> Dict[str, float]:
    metrics: Dict[str, float] = {
        "mse": mse(gt, pred),
        "psnr": psnr(gt, pred),
        "ssim": ssim(gt, pred),
    }
    if include_mae:
        metrics["mae"] = mae(gt, pred)
    return metrics

