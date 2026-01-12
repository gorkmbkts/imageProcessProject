from __future__ import annotations

import os
import time
from typing import Dict, List, Sequence
from collections import defaultdict

import cv2
import numpy as np
import csv


class SimpleTable:
    """Lightweight table for environments without pandas."""

    def __init__(self, rows: List[Dict]) -> None:
        self.rows = rows

    @property
    def empty(self) -> bool:
        return len(self.rows) == 0

    def head(self, n: int = 5):
        return self.rows[:n]


from sr_pipeline import degradation, io_utils, metrics, viz
from sr_pipeline.methods import ibp, interpolation
try:
    from sr_pipeline.methods import cnn_optional  # type: ignore

    CNN_OPTIONAL_AVAILABLE = True
except Exception:
    CNN_OPTIONAL_AVAILABLE = False
    cnn_optional = None  # type: ignore


def _set_random_seeds(seed: int) -> np.random.Generator:
    np.random.seed(seed)
    return np.random.default_rng(seed)


def _split_y_crcb(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return luminance and chroma channels."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[..., 0]
    crcb = ycrcb[..., 1:]
    return y, crcb


def _merge_y_crcb(y: np.ndarray, crcb: np.ndarray) -> np.ndarray:
    y = y.astype(np.uint8)
    crcb = crcb.astype(np.uint8)
    ycrcb = cv2.merge([y, crcb[..., 0], crcb[..., 1]])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _upsample_chroma(crcb: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    up_cr = cv2.resize(crcb[..., 0], target_size, interpolation=cv2.INTER_CUBIC)
    up_cb = cv2.resize(crcb[..., 1], target_size, interpolation=cv2.INTER_CUBIC)
    return np.stack([up_cr, up_cb], axis=2)


def _prepare_output_dirs(root: str) -> Dict[str, str]:
    subdirs = {
        "root": root,
        "lr": os.path.join(root, "lr"),
        "lr_up": os.path.join(root, "lr_up"),
        "sr": os.path.join(root, "sr"),
        "panels": os.path.join(root, "panels"),
        "plots": os.path.join(root, "plots"),
    }
    for p in subdirs.values():
        os.makedirs(p, exist_ok=True)
    return subdirs


def _apply_method(
    method: str,
    lr_img: np.ndarray,
    scale: int,
    blur_kernel: int,
    blur_sigma: float,
    ibp_iters: int,
    ibp_alpha: float,
    cnn_models: Dict[int, object] | None,
) -> np.ndarray:
    target_size = (lr_img.shape[1] * scale, lr_img.shape[0] * scale)
    if method in {"nearest", "bilinear", "bicubic"}:
        return interpolation.upscale(lr_img, target_size, method=method)
    if method == "ibp":
        return ibp.iterative_back_projection(
            lr_img,
            scale=scale,
            blur_kernel=blur_kernel,
            blur_sigma=blur_sigma,
            num_iters=ibp_iters,
            alpha=ibp_alpha,
        )
    if method == "cnn":
        if not CNN_OPTIONAL_AVAILABLE or cnn_optional is None:
            raise ValueError("CNN optional dependencies not available.")
        if cnn_models is None or scale not in cnn_models:
            raise ValueError("CNN model not trained for this scale.")
        return cnn_optional.apply_srcnn(lr_img, scale=scale, model=cnn_models[scale])  # type: ignore
    raise ValueError(f"Unknown method: {method}")


def _compute_metric_inputs(
    hr_bgr: np.ndarray,
    sr_bgr: np.ndarray,
    metrics_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    if metrics_mode == "rgb":
        return hr_bgr.astype(np.float64), sr_bgr.astype(np.float64)
    # default: Y channel metrics
    hr_y, _ = _split_y_crcb(hr_bgr)
    sr_y, _ = _split_y_crcb(sr_bgr)
    return hr_y.astype(np.float64), sr_y.astype(np.float64)


def run_experiment(config: Dict) -> tuple[SimpleTable, SimpleTable]:
    rng = _set_random_seeds(config["seed"])
    image_paths = io_utils.collect_image_paths(config["input"], max_images=config.get("max_images"))
    if not image_paths:
        print(f"No images found at {config['input']}.")
        return SimpleTable([]), SimpleTable([])
    output_dirs = _prepare_output_dirs(config["output"])
    methods: List[str] = config["methods"]

    # Optional CNN training (Y-channel only)
    cnn_models: Dict[int, object] | None = None
    if "cnn" in methods and config.get("enable_cnn", False):
        if not CNN_OPTIONAL_AVAILABLE or cnn_optional is None:
            print("[CNN] Optional CNN dependencies missing; skipping CNN.")
            methods = [m for m in methods if m != "cnn"]
            config["methods"] = methods
        else:
            hr_y_images: List[np.ndarray] = []
            for p in image_paths:
                hr_bgr = io_utils.load_image(p)
                hr_y, _ = _split_y_crcb(hr_bgr)
                hr_y_images.append(hr_y)
            cnn_cfg = cnn_optional.CNNConfig(
                epochs=config.get("cnn_epochs", 2),
                lr=config.get("cnn_lr", 1e-3),
                batch_size=config.get("cnn_batch_size", 8),
                num_patches=config.get("cnn_num_patches", 200),
                patch_size=config.get("cnn_patch_size", 32),
                blur_kernel=config["blur_kernel"],
                blur_sigma=config["blur_sigma"],
                noise_sigma=0.0,
                seed=config["seed"],
            )
            print(f"[CNN] Training lightweight SRCNN models for scales {config['scales']}")
            cnn_models = cnn_optional.train_models_for_scales(hr_y_images, config["scales"], cnn_cfg)  # type: ignore
    elif "cnn" in methods:
        print("[CNN] Method requested but enable_cnn=False; skipping CNN.")
        methods = [m for m in methods if m != "cnn"]
        config["methods"] = methods
    if not methods:
        print("No SR methods enabled. Exiting.")
        return SimpleTable([]), SimpleTable([])

    rows: List[Dict] = []

    for img_path in image_paths:
        img_name = os.path.basename(img_path)
        print(f"Processing {img_name} ...")
        hr_full = io_utils.load_image(img_path)

        for scale in config["scales"]:
            for noise_sigma in config["sigmas"]:
                hr_cropped, lr_bgr = degradation.degrade_image(
                    hr_full,
                    scale=scale,
                    blur_kernel=config["blur_kernel"],
                    blur_sigma=config["blur_sigma"],
                    noise_sigma=noise_sigma,
                    rng=rng,
                )
                hr_height, hr_width = hr_cropped.shape[:2]
                lr_path = os.path.join(output_dirs["lr"], f"{img_name}_s{scale}_n{noise_sigma}.png")
                if config.get("save_lr", True):
                    io_utils.save_image(lr_path, lr_bgr)

                lr_up_bgr = cv2.resize(lr_bgr, (hr_width, hr_height), interpolation=cv2.INTER_CUBIC)
                lr_up_path = os.path.join(output_dirs["lr_up"], f"{img_name}_s{scale}_n{noise_sigma}.png")
                io_utils.save_image(lr_up_path, lr_up_bgr)

                hr_y, hr_crcb = _split_y_crcb(hr_cropped)
                lr_y, lr_crcb = _split_y_crcb(lr_bgr)
                up_crcb = _upsample_chroma(lr_crcb, (hr_width, hr_height))

                for method in methods:
                    start = time.perf_counter()
                    if config["color_mode"] == "rgb":
                        sr_est = _apply_method(
                            method,
                            lr_bgr,
                            scale,
                            config["blur_kernel"],
                            config["blur_sigma"],
                            config["ibp_iters"],
                            config["ibp_alpha"],
                            cnn_models,
                        )
                        sr_bgr = np.clip(sr_est, 0, 255).astype(np.uint8)
                    else:
                        sr_est_y = _apply_method(
                            method,
                            lr_y,
                            scale,
                            config["blur_kernel"],
                            config["blur_sigma"],
                            config["ibp_iters"],
                            config["ibp_alpha"],
                            cnn_models,
                        )
                        sr_y = np.clip(sr_est_y, 0, 255).astype(np.uint8)
                        sr_bgr = _merge_y_crcb(sr_y, up_crcb)
                    runtime_ms = (time.perf_counter() - start) * 1000

                    sr_path = os.path.join(
                        output_dirs["sr"], method, f"{img_name}_s{scale}_n{noise_sigma}_sr.png"
                    )
                    io_utils.ensure_dir(os.path.dirname(sr_path))
                    io_utils.save_image(sr_path, sr_bgr)

                    gt_metrics_target, pred_metrics_target = _compute_metric_inputs(
                        hr_cropped, sr_bgr, config["metrics_mode"]
                    )
                    vals = metrics.compute_metrics(gt_metrics_target, pred_metrics_target, include_mae=True)
                    row = {
                        "image_name": img_name,
                        "method": method,
                        "scale": scale,
                        "noise_sigma": noise_sigma,
                        "mse": vals["mse"],
                        "psnr": vals["psnr"],
                        "ssim": vals["ssim"],
                        "mae": vals.get("mae", 0.0),
                        "runtime_ms": runtime_ms,
                    }
                    rows.append(row)

                    # Visualization
                    error_map = None
                    if config["metrics_mode"] == "y":
                        error_map = np.abs(hr_y.astype(np.float64) - pred_metrics_target.astype(np.float64))
                    panel_path = os.path.join(
                        output_dirs["panels"], f"{img_name}_s{scale}_n{noise_sigma}_{method}.png"
                    )
                    viz.save_comparison_panel(panel_path, hr_cropped, lr_up_bgr, sr_bgr, method, error_map=error_map)

    metrics_path = os.path.join(output_dirs["root"], "metrics_per_image.csv")
    fieldnames = ["image_name", "method", "scale", "noise_sigma", "mse", "psnr", "ssim", "mae", "runtime_ms"]
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows: List[Dict] = []
    grouped: Dict[tuple, List[Dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["method"], r["scale"], r["noise_sigma"])].append(r)
    for (method, scale, noise), items in grouped.items():
        entry = {"method": method, "scale": scale, "noise_sigma": noise}
        for metric_name in ["mse", "psnr", "ssim", "mae", "runtime_ms"]:
            vals = [i[metric_name] for i in items]
            entry[f"{metric_name}_mean"] = float(np.mean(vals))
            entry[f"{metric_name}_std"] = float(np.std(vals))
        summary_rows.append(entry)
    summary_path = os.path.join(output_dirs["root"], "metrics_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        if summary_rows:
            field_order = list(summary_rows[0].keys())
        else:
            field_order = ["method", "scale", "noise_sigma"]
        writer = csv.DictWriter(f, fieldnames=field_order)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plots
    plot_dir = output_dirs["plots"]
    mean_rows: List[Dict] = []
    for (method, scale, noise), items in grouped.items():
        entry = {"method": method, "scale": scale, "noise_sigma": noise}
        for metric_name in ["psnr", "ssim"]:
            entry[metric_name] = float(np.mean([i[metric_name] for i in items]))
        mean_rows.append(entry)
    for metric_name in ["psnr", "ssim"]:
        for noise in sorted({r["noise_sigma"] for r in mean_rows}):
            sub = [r for r in mean_rows if r["noise_sigma"] == noise]
            if sub:
                plot_path = os.path.join(plot_dir, f"{metric_name}_vs_scale_noise{noise}.png")
                viz.plot_metric_curve(sub, metric_name, "scale", f"{metric_name.upper()} vs scale (noise={noise})", plot_path)
        for scale in sorted({r["scale"] for r in mean_rows}):
            sub = [r for r in mean_rows if r["scale"] == scale]
            if sub:
                plot_path = os.path.join(plot_dir, f"{metric_name}_vs_noise_scale{scale}.png")
                viz.plot_metric_curve(
                    sub, metric_name, "noise_sigma", f"{metric_name.upper()} vs noise (scale={scale})", plot_path
                )

    metrics_df = SimpleTable(rows)
    summary_df = SimpleTable(summary_rows)
    return metrics_df, summary_df
