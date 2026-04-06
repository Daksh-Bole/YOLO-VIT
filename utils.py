"""
utils.py  —  Shared helpers
"""

import os
import random
import numpy as np
import torch
import yaml
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import List, Dict, Optional, Tuple


# ── Class palette ─────────────────────────────────────────────────────────────
CLASS_NAMES  = ["background", "trees", "bushes", "grass", "rocks", "logs", "sky", "terrain"]
CLASS_COLORS = np.array([
    [0,   0,   0  ],   # 0 background
    [0,   128, 0  ],   # 1 trees
    [128, 64,  0  ],   # 2 bushes
    [0,   255, 0  ],   # 3 grass
    [128, 128, 128],   # 4 rocks
    [64,  32,  0  ],   # 5 logs
    [0,   0,   255],   # 6 sky
    [255, 165, 0  ],   # 7 terrain
], dtype=np.uint8)

NUM_CLASSES = len(CLASS_NAMES)


# ── Reproducibility ───────────────────────────────────────────────────────────
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Config loader ─────────────────────────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ── Mask colour conversion ────────────────────────────────────────────────────
def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Convert a class-index mask (H,W) → RGB image (H,W,3)."""
    rgb = CLASS_COLORS[mask.astype(np.int32)]
    return rgb.astype(np.uint8)


def rgb_to_mask(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB mask image → class-index mask (H,W)."""
    mask = np.zeros(rgb.shape[:2], dtype=np.int64)
    for cls_idx, color in enumerate(CLASS_COLORS):
        match = np.all(rgb == color, axis=-1)
        mask[match] = cls_idx
    return mask


# ── Visualization ─────────────────────────────────────────────────────────────
def visualize_prediction(
    image:      np.ndarray,
    gt_mask:    Optional[np.ndarray],
    pred_mask:  np.ndarray,
    save_path:  Optional[str] = None,
    title:      str = "",
) -> None:
    """Side-by-side: original | GT | prediction overlay."""
    cols = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, cols, figsize=(6 * cols, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # Image
    axes[0].imshow(image[..., ::-1] if image.shape[2] == 3 else image)
    axes[0].set_title("Input Image")
    axes[0].axis("off")

    ax_idx = 1
    if gt_mask is not None:
        axes[ax_idx].imshow(mask_to_rgb(gt_mask))
        axes[ax_idx].set_title("Ground Truth")
        axes[ax_idx].axis("off")
        ax_idx += 1

    axes[ax_idx].imshow(mask_to_rgb(pred_mask))
    axes[ax_idx].set_title("Prediction")
    axes[ax_idx].axis("off")

    # Legend
    patches = [
        mpatches.Patch(color=np.array(c)/255, label=name)
        for name, c in zip(CLASS_NAMES, CLASS_COLORS)
    ]
    fig.legend(handles=patches, loc="lower center", ncol=NUM_CLASSES // 2,
               bbox_to_anchor=(0.5, -0.02), fontsize=9)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def overlay_mask_on_image(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend a colour mask onto the original image."""
    colour_mask = mask_to_rgb(mask)
    blended = cv2.addWeighted(image, 1 - alpha, colour_mask, alpha, 0)
    return blended


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(state: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"  💾  Checkpoint saved → {path}")


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer=None, scheduler=None) -> Tuple[int, float]:
    print(f"  📦  Loading checkpoint from {path}")
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    epoch = ckpt.get("epoch", 0)
    best_iou = ckpt.get("best_miou", 0.0)
    print(f"     ↳ Epoch {epoch}  |  Best mIoU {best_iou:.4f}")
    return epoch, best_iou


# ── AverageMeter ──────────────────────────────────────────────────────────────
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val   = val
        self.sum  += val * n
        self.count += n
        self.avg   = self.sum / self.count


# ── Compute class weights from dataset ───────────────────────────────────────
def compute_class_weights(mask_dir: str, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Inverse-frequency class weights to handle imbalance."""
    counts = np.zeros(num_classes, dtype=np.float64)
    mask_paths = list(Path(mask_dir).glob("*.png")) + list(Path(mask_dir).glob("*.jpg"))
    print(f"  Computing class weights from {len(mask_paths)} masks …")
    for mp in mask_paths:
        mask = np.array(cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE))
        for c in range(num_classes):
            counts[c] += (mask == c).sum()
    # Avoid division by zero
    counts = np.where(counts == 0, 1, counts)
    weights = 1.0 / np.log(1.02 + counts / counts.sum())
    weights = weights / weights.sum() * num_classes  # normalize
    print(f"     Class weights: {np.round(weights, 3)}")
    return torch.tensor(weights, dtype=torch.float32)
