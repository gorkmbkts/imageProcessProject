# Single-Image Super-Resolution Pipeline

Python CLI that builds synthetic LR images from HR inputs, runs multiple SR methods (interpolation baselines + IBP, optional tiny CNN), and reports quality metrics/plots for EE-4062 image processing coursework.

## Quickstart
```bash
python main.py --input ./data/hr_images --output ./outputs/test_run
```
If `./data/hr_images` does not exist, the program will prompt you to place HR images there.

Common flags:
- `--scales 2 4 8 16` (default)
- `--sigmas 0 5 10 20` Gaussian noise (pixel units)
- `--methods nearest bilinear bicubic ibp` (default)
- `--ibp-iters 20 --ibp-alpha 0.2`
- `--color-mode y|rgb` (default `y` does SR on luminance only; chroma bicubic)
- `--metrics-mode y|rgb` (default `y`)
- `--max-images 2` for a quick test
- Optional CNN: add `--enable-cnn --methods ... cnn`

Outputs default to `outputs/run_TIMESTAMP/` and include LR images, SR images per method, comparison panels, plots, and CSV metrics.

## What it does
1. **Degradation**: Gaussian blur (`--blur-kernel`, `--blur-sigma`), downsample by scale `s`, add Gaussian noise `sigma`. Images are cropped to be divisible by `s` (bottom/right crop) so LR is exactly HR/`s`.
2. **SR methods**:
   - Interpolation baselines: nearest, bilinear, bicubic.
   - Iterative Back-Projection (IBP): bicubic init, blur+downsample simulate, back-project error with Gaussian blur, update with `alpha`, `N` iters, clip to `[0,255]`.
   - Optional SRCNN-like tiny CNN (disabled by default): trains on patches from provided HR luminance only.
3. **Color handling**: Default SR on Y channel; Cr/Cb upsampled bicubic and merged. Metrics on Y by default; `--color-mode rgb` + `--metrics-mode rgb` runs full-color.
4. **Metrics**: MSE, PSNR, SSIM (and MAE). Saved per image and aggregated (mean/std) by method/scale/noise.
5. **Visuals**: Panels per method `[HR | LR↑ | SR | |error|]`, plus PSNR/SSIM plots vs scale and vs noise.

## Project layout
```
main.py                     # CLI entrypoint
configs/default.json        # Default parameters
sr_pipeline/
  io_utils.py               # I/O helpers
  degradation.py            # Blur/downsample/noise
  metrics.py                # MSE/PSNR/SSIM/MAE
  viz.py                    # Panels and plots
  experiment.py             # Run loops + metrics aggregation
  methods/
    interpolation.py        # Nearest/bilinear/bicubic
    ibp.py                  # Iterative back-projection
    cnn_optional.py         # Tiny SRCNN (optional)
outputs/                    # Created at runtime (ignored by git)
```

## Notes
- Runtime: defaults are conservative; use `--max-images` and fewer scales/noise levels for quick checks.
- Data types: images stored as `uint8`; internal math uses `float64`.
- SSIM follows the classic Gaussian-window formulation implemented in-house (no extra deps).
- Windows-friendly paths; matplotlib uses Agg backend (no GUI needed).
- If `matplotlib`/`pandas` are missing or incompatible with your NumPy build, the pipeline skips plots/panels but still writes metrics CSVs; fix the environment to re-enable visual outputs.
