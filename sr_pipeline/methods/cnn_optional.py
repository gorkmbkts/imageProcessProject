"""
Minimal optional SRCNN-like model. Disabled by default to keep runtime short.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sr_pipeline import degradation


@dataclass
class CNNConfig:
    epochs: int = 2
    lr: float = 1e-3
    batch_size: int = 8
    num_patches: int = 200
    patch_size: int = 32
    device: str = "cpu"
    blur_kernel: int = 5
    blur_sigma: float = 1.2
    noise_sigma: float = 0.0
    seed: int = 123


class SimpleSRCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5, padding=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x


def _sample_patch_pair(
    hr_img: np.ndarray,
    scale: int,
    patch_size: int,
    cfg: CNNConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray] | None:
    hr_cropped, lr = degradation.degrade_image(
        hr_img,
        scale=scale,
        blur_kernel=cfg.blur_kernel,
        blur_sigma=cfg.blur_sigma,
        noise_sigma=cfg.noise_sigma,
        rng=rng,
    )
    hr_f = hr_cropped.astype(np.float32) / 255.0
    lr_up = cv2.resize(lr, (hr_cropped.shape[1], hr_cropped.shape[0]), interpolation=cv2.INTER_CUBIC).astype(
        np.float32
    )
    lr_up = lr_up / 255.0

    h, w = hr_f.shape
    if h < patch_size or w < patch_size:
        return None
    top = rng.integers(0, h - patch_size + 1)
    left = rng.integers(0, w - patch_size + 1)
    hr_patch = hr_f[top : top + patch_size, left : left + patch_size]
    lr_patch = lr_up[top : top + patch_size, left : left + patch_size]
    return lr_patch, hr_patch


def _build_dataset(
    hr_images: Sequence[np.ndarray],
    scale: int,
    cfg: CNNConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(cfg.seed)
    inputs: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    idx = 0
    while len(inputs) < cfg.num_patches and len(hr_images) > 0:
        hr = hr_images[idx % len(hr_images)]
        pair = _sample_patch_pair(hr, scale, cfg.patch_size, cfg, rng)
        if pair is not None:
            lr_patch, hr_patch = pair
            inputs.append(lr_patch)
            targets.append(hr_patch)
        idx += 1
        if idx > cfg.num_patches * 4:
            break  # avoid long loops on tiny images
    if not inputs:
        raise RuntimeError("Not enough data to train CNN.")
    x = torch.from_numpy(np.stack(inputs)).unsqueeze(1)  # (N,1,H,W)
    y = torch.from_numpy(np.stack(targets)).unsqueeze(1)
    return x, y


def train_srcnn(
    hr_images: Sequence[np.ndarray],
    scale: int,
    cfg: CNNConfig,
) -> SimpleSRCNN:
    device = torch.device(cfg.device if torch.cuda.is_available() or "cuda" not in cfg.device else "cpu")
    model = SimpleSRCNN().to(device)
    x, y = _build_dataset(hr_images, scale, cfg)
    x = x.to(device)
    y = y.to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(cfg.epochs):
        # simple mini-batch loop
        perm = torch.randperm(x.size(0))
        for i in range(0, x.size(0), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            batch_x = x[idx]
            batch_y = y[idx]
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
    return model.cpu()


def apply_srcnn(lr_img: np.ndarray, scale: int, model: SimpleSRCNN, device: str = "cpu") -> np.ndarray:
    """Apply trained model to a single-channel LR image."""
    model = model.to(device)
    model.eval()
    lr_up = cv2.resize(lr_img, (lr_img.shape[1] * scale, lr_img.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
    lr_up_f = lr_up.astype(np.float32) / 255.0
    inp = torch.from_numpy(lr_up_f).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(inp).clamp(0.0, 1.0).squeeze().cpu().numpy()
    return (out * 255.0).astype(np.float64)


def train_models_for_scales(
    hr_images: Sequence[np.ndarray],
    scales: Iterable[int],
    cfg: CNNConfig,
) -> Dict[int, SimpleSRCNN]:
    """Train one model per scale; kept lightweight for optional use."""
    models: Dict[int, SimpleSRCNN] = {}
    for s in scales:
        models[s] = train_srcnn(hr_images, s, cfg)
    return models

