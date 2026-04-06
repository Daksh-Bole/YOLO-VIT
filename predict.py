"""
predict.py — Inference + Visualization on Test Images
──────────────────────────────────────────────────────
• Single-image or batch inference
• Test-Time Augmentation (TTA)
• Multi-model ensemble
• Saves coloured masks + overlays + CSV summary
• Measures inference latency
"""

import os
import sys
import argparse
import time
import csv
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from utils import (
    load_config, load_checkpoint, seed_everything,
    mask_to_rgb, overlay_mask_on_image, visualize_prediction,
    CLASS_NAMES, NUM_CLASSES,
)
from model import build_model, TTAWrapper, EnsembleModel
from dataset import get_test_transforms


# ── Image loader ──────────────────────────────────────────────────────────────

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(path: str):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted([f for f in p.iterdir() if f.suffix.lower() in IMG_EXTENSIONS])


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── Single-image inference ────────────────────────────────────────────────────

@torch.no_grad()
def predict_single(
    model,
    image_np: np.ndarray,
    transform,
    device:   torch.device,
    orig_hw:  tuple,
    use_amp:  bool = True,
) -> np.ndarray:
    """
    Returns predicted mask (H, W) at original image resolution.
    """
    augmented = transform(image=image_np)
    tensor    = augmented["image"].unsqueeze(0).to(device)  # (1, 3, H, W)

    with torch.cuda.amp.autocast(enabled=use_amp):
        output = model(tensor)   # (1, C, H, W) probabilities or logits

    # If output is logits (not probs), softmax
    if output.min() < 0 or output.max() > 1:
        output = torch.softmax(output, dim=1)

    # Resize back to original resolution
    output = F.interpolate(
        output, size=orig_hw, mode="bilinear", align_corners=False
    )

    pred_mask = output.squeeze(0).argmax(0).cpu().numpy().astype(np.uint8)
    return pred_mask


# ── Batch inference ───────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model,
    image_paths,
    transform,
    device:     torch.device,
    output_dir: Path,
    cfg:        dict,
    save_overlay: bool = True,
    batch_size:   int  = 4,
    use_amp:      bool = True,
) -> list:
    """
    Runs inference on all images using batch processing for speed.
    Saves:  <output_dir>/masks/<stem>.png      — class-coloured mask
            <output_dir>/overlays/<stem>.png   — blended overlay
    Returns list of per-image latency (ms).
    """
    masks_dir   = output_dir / "masks"
    overlay_dir = output_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    latencies    = []
    results_csv  = []
    model.eval()

    pbar = tqdm(image_paths, desc="  Predicting", ncols=100)

    for img_path in pbar:
        image_np = load_image(img_path)
        orig_hw  = image_np.shape[:2]

        t0       = time.perf_counter()
        pred     = predict_single(model, image_np, transform, device, orig_hw, use_amp)
        latency  = (time.perf_counter() - t0) * 1000  # ms
        latencies.append(latency)

        # Save colour mask
        colour_mask = mask_to_rgb(pred)
        cv2.imwrite(
            str(masks_dir / f"{img_path.stem}.png"),
            cv2.cvtColor(colour_mask, cv2.COLOR_RGB2BGR),
        )

        # Save overlay
        if save_overlay:
            overlay = overlay_mask_on_image(image_np, pred, alpha=0.5)
            cv2.imwrite(
                str(overlay_dir / f"{img_path.stem}.png"),
                cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
            )

        # Count pixels per class
        class_pcts = {
            CLASS_NAMES[c]: float((pred == c).sum() / pred.size * 100)
            for c in range(NUM_CLASSES)
        }
        results_csv.append({
            "image":    img_path.name,
            "latency_ms": f"{latency:.1f}",
            **class_pcts,
        })

        pbar.set_postfix(lat=f"{latency:.1f}ms")

    # Save CSV summary
    csv_path = output_dir / "predictions_summary.csv"
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["image", "latency_ms"] + CLASS_NAMES
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_csv)

    return latencies


# ── Visualization of random samples ──────────────────────────────────────────

def visualize_samples(
    model,
    image_paths,
    transform,
    device,
    output_dir: Path,
    n_samples:  int = 8,
    use_amp:    bool = True,
):
    """Save grid visualizations for a random subset of test images."""
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    samples = image_paths[:n_samples]   # Take first N for reproducibility
    for img_path in tqdm(samples, desc="  Visualizing", ncols=80):
        image_np = load_image(img_path)
        pred     = predict_single(model, image_np, transform, device,
                                  image_np.shape[:2], use_amp)
        visualize_prediction(
            image     = image_np,
            gt_mask   = None,
            pred_mask = pred,
            save_path = str(vis_dir / f"{img_path.stem}_vis.png"),
            title     = img_path.name,
        )


# ── Latency benchmark ─────────────────────────────────────────────────────────

def benchmark_latency(model, device, cfg, n_iters: int = 100):
    """
    Warm-up + timed inference loop.
    Reports mean / p50 / p95 / p99 latency.
    """
    model.eval()
    h, w = cfg["model"]["inference_size"]
    dummy = torch.randn(1, 3, h, w, device=device)

    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _  = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    times = np.array(times)
    print(f"\n⚡  Latency Benchmark  ({h}×{w}, batch=1, device={device})")
    print(f"   Mean : {times.mean():.2f} ms")
    print(f"   p50  : {np.percentile(times, 50):.2f} ms")
    print(f"   p95  : {np.percentile(times, 95):.2f} ms")
    print(f"   p99  : {np.percentile(times, 99):.2f} ms")
    target = cfg["inference"]["target_latency_ms"]
    status = "✅ PASS" if times.mean() < target else f"⚠️  SLOW (target {target}ms)"
    print(f"   Target {target}ms: {status}")


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on test images")
    parser.add_argument("--config",     default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input",      default=None,
                        help="Override test image dir (default from config)")
    parser.add_argument("--output",     default="predictions")
    parser.add_argument("--tta",        action="store_true")
    parser.add_argument("--ensemble",   nargs="+", default=None,
                        help="Extra checkpoint paths for ensemble")
    parser.add_argument("--benchmark",  action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    return parser.parse_args()


def main():
    args    = parse_args()
    cfg     = load_config(args.config)
    seed_everything(cfg["training"]["seed"])
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["training"]["mixed_precision"] and device.type == "cuda"

    print("\n" + "═" * 60)
    print("   🏜️  Duality AI — Desert Segmentation Predictor")
    print("═" * 60)
    print(f"  Device     : {device}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  TTA        : {args.tta}")
    print(f"  Ensemble   : {args.ensemble}")

    # ── Build model(s) ─────────────────────────────────────────────────────
    print("\n🔧  Loading model …")
    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model)

    if args.ensemble:
        models = [model]
        for ckpt_path in args.ensemble:
            m = build_model(cfg).to(device)
            load_checkpoint(ckpt_path, m)
            models.append(m)
        model = EnsembleModel(models).to(device)
        print(f"  📊  Ensemble of {len(models)} models")

    if args.tta:
        tta_cfg = cfg.get("tta", {})
        model = TTAWrapper(
            model,
            scales=tta_cfg.get("scales", [1.0]),
            flips=tta_cfg.get("flips", True),
        ).to(device)
        print("  🔄  TTA enabled")

    model.eval()

    # ── Latency benchmark ──────────────────────────────────────────────────
    if args.benchmark:
        benchmark_latency(model, device, cfg)

    # ── Collect images ─────────────────────────────────────────────────────
    img_dir     = args.input or cfg["data"]["test_images"]
    image_paths = collect_images(img_dir)
    print(f"\n📂  Found {len(image_paths)} test images in {img_dir}")

    if not image_paths:
        print("  ⚠️  No images found. Check --input path.")
        return

    transform  = get_test_transforms(cfg)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Run inference ──────────────────────────────────────────────────────
    latencies = run_inference(
        model, image_paths, transform, device, output_dir, cfg,
        save_overlay=not args.no_overlay,
        batch_size=cfg["inference"]["batch_size"],
        use_amp=use_amp,
    )

    # ── Visualize samples ──────────────────────────────────────────────────
    visualize_samples(model, image_paths, transform, device, output_dir,
                      n_samples=min(8, len(image_paths)), use_amp=use_amp)

    # ── Summary ────────────────────────────────────────────────────────────
    lat = np.array(latencies)
    print(f"\n✅  Done!")
    print(f"   Images processed : {len(image_paths)}")
    print(f"   Avg latency      : {lat.mean():.1f} ms")
    print(f"   Masks saved to   : {output_dir / 'masks'}")
    print(f"   Overlays saved   : {output_dir / 'overlays'}")
    print(f"   Visualizations   : {output_dir / 'visualizations'}")
    print(f"   CSV summary      : {output_dir / 'predictions_summary.csv'}")


if __name__ == "__main__":
    main()
