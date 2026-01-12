import argparse
import json
import os
from datetime import datetime

from sr_pipeline.experiment import run_experiment


def load_default_config() -> dict:
    cfg_path = os.path.join("configs", "default.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args(default_cfg: dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-image super-resolution pipeline")
    parser.add_argument("--input", type=str, default=os.path.join(".", "data", "hr_images"), help="Input file or folder")
    parser.add_argument("--output", type=str, default=None, help="Output folder (default: outputs/run_TIMESTAMP)")
    parser.add_argument("--scales", type=int, nargs="+", default=None, help="Scale factors, e.g., 2 4 8 16")
    parser.add_argument("--sigmas", type=float, nargs="+", default=None, help="Noise sigmas")
    parser.add_argument("--blur-kernel", type=int, default=None, help="Gaussian blur kernel size (odd)")
    parser.add_argument("--blur-sigma", type=float, default=None, help="Gaussian blur sigma")
    parser.add_argument("--methods", type=str, nargs="+", default=None, help="Methods to run")
    parser.add_argument("--ibp-iters", type=int, default=None, help="IBP iterations")
    parser.add_argument("--ibp-alpha", type=float, default=None, help="IBP step size")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--color-mode", choices=["y", "rgb"], default=None, help="SR color handling")
    parser.add_argument("--metrics-mode", choices=["y", "rgb"], default=None, help="Metrics channel")
    parser.add_argument("--save-lr", dest="save_lr", action="store_true", help="Save LR images", default=None)
    parser.add_argument("--no-save-lr", dest="save_lr", action="store_false", help="Do not save LR images")
    parser.add_argument("--max-images", type=int, default=None, help="Max images to process")
    parser.add_argument("--enable-cnn", action="store_true", help="Enable optional CNN method")
    parser.add_argument("--cnn-epochs", type=int, default=None, help="CNN epochs")
    parser.add_argument("--cnn-lr", type=float, default=None, help="CNN learning rate")
    parser.add_argument("--cnn-batch-size", type=int, default=None, help="CNN batch size")
    parser.add_argument("--cnn-num-patches", type=int, default=None, help="Number of training patches")
    parser.add_argument("--cnn-patch-size", type=int, default=None, help="Patch size")
    return parser.parse_args()


def build_config(args: argparse.Namespace, default_cfg: dict) -> dict:
    cfg = default_cfg.copy()
    cfg["input"] = args.input
    cfg["output"] = args.output or os.path.join("outputs", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    cfg["scales"] = args.scales or default_cfg["scales"]
    cfg["sigmas"] = args.sigmas or default_cfg["sigmas"]
    cfg["blur_kernel"] = args.blur_kernel or default_cfg["blur_kernel"]
    cfg["blur_sigma"] = args.blur_sigma or default_cfg["blur_sigma"]
    cfg["methods"] = args.methods or default_cfg["methods"]
    cfg["ibp_iters"] = args.ibp_iters or default_cfg["ibp_iters"]
    cfg["ibp_alpha"] = args.ibp_alpha or default_cfg["ibp_alpha"]
    cfg["seed"] = args.seed or default_cfg["seed"]
    cfg["color_mode"] = args.color_mode or default_cfg["color_mode"]
    cfg["metrics_mode"] = args.metrics_mode or default_cfg["metrics_mode"]
    if args.save_lr is not None:
        cfg["save_lr"] = args.save_lr
    cfg["max_images"] = args.max_images
    cfg["enable_cnn"] = args.enable_cnn or default_cfg.get("enable_cnn", False)
    cfg["cnn_epochs"] = args.cnn_epochs or default_cfg.get("cnn_epochs", 2)
    cfg["cnn_lr"] = args.cnn_lr or default_cfg.get("cnn_lr", 1e-3)
    cfg["cnn_batch_size"] = args.cnn_batch_size or default_cfg.get("cnn_batch_size", 8)
    cfg["cnn_num_patches"] = args.cnn_num_patches or default_cfg.get("cnn_num_patches", 200)
    cfg["cnn_patch_size"] = args.cnn_patch_size or default_cfg.get("cnn_patch_size", 32)
    return cfg


def main() -> None:
    default_cfg = load_default_config()
    args = parse_args(default_cfg)
    cfg = build_config(args, default_cfg)

    if not os.path.exists(cfg["input"]):
        print("Input path not found.")
        print("Please place your HR images in ./data/hr_images or provide --input PATH.")
        return

    print("Configuration:")
    for k in ["input", "output", "scales", "sigmas", "methods", "color_mode", "metrics_mode"]:
        print(f"  {k}: {cfg[k]}")

    metrics_df, summary_df = run_experiment(cfg)
    if metrics_df.empty:
        print("No metrics were produced. Please check that input images are present.")
        return
    print("\nPer-image metrics saved to:", os.path.join(cfg["output"], "metrics_per_image.csv"))
    print("Summary metrics saved to:", os.path.join(cfg["output"], "metrics_summary.csv"))
    print("\nQuick summary (mean by method/scale/noise):")
    print(summary_df.head())


if __name__ == "__main__":
    main()
