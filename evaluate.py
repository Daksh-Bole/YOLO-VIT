"""
evaluate.py — IoU Metrics & Validation
────────────────────────────────────────
• Per-class IoU
• Mean IoU (mIoU)
• Pixel Accuracy
• Confusion matrix + class breakdown table
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional, List, Dict
from tqdm import tqdm

from utils import CLASS_NAMES, NUM_CLASSES


# ── Metric accumulator ────────────────────────────────────────────────────────

class SegmentationMetrics:
    """
    Accumulates confusion matrix across batches, then computes:
    - Per-class IoU
    - Mean IoU (macro)
    - Pixel Accuracy
    - Frequency-Weighted IoU
    """

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = -1):
        self.num_classes  = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.conf_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds   : (B, H, W) long tensor of predicted class IDs
            targets : (B, H, W) long tensor of ground-truth class IDs
        """
        preds   = preds.cpu().numpy().flatten()
        targets = targets.cpu().numpy().flatten()

        if self.ignore_index >= 0:
            valid   = targets != self.ignore_index
            preds   = preds[valid]
            targets = targets[valid]

        # Accumulate confusion matrix
        k = (targets >= 0) & (targets < self.num_classes)
        np.add.at(
            self.conf_matrix,
            (targets[k], preds[k]),
            1,
        )

    def compute(self) -> Dict[str, float]:
        cm = self.conf_matrix.astype(np.float64)

        # True Positives (diagonal)
        tp = np.diag(cm)

        # Per-class: IoU = TP / (TP + FP + FN)
        fp          = cm.sum(0) - tp
        fn          = cm.sum(1) - tp
        union       = tp + fp + fn
        iou_per_cls = np.where(union > 0, tp / union, np.nan)

        # Present classes only (avoid NaN skewing)
        present     = ~np.isnan(iou_per_cls)
        miou        = iou_per_cls[present].mean() if present.any() else 0.0

        # Pixel accuracy
        total_px    = cm.sum()
        pix_acc     = tp.sum() / total_px if total_px > 0 else 0.0

        # Frequency-weighted IoU
        freq        = cm.sum(1) / total_px if total_px > 0 else np.zeros(self.num_classes)
        fw_iou      = (freq[present] * iou_per_cls[present]).sum()

        return {
            "miou":          float(miou),
            "pixel_acc":     float(pix_acc),
            "fw_iou":        float(fw_iou),
            "iou_per_class": iou_per_cls.tolist(),
        }

    def print_table(self):
        results = self.compute()
        iou_lst = results["iou_per_class"]

        print("\n" + "─" * 55)
        print(f"{'Class':<15} {'IoU':>10}  {'Present':>8}")
        print("─" * 55)
        for i, (name, iou) in enumerate(zip(CLASS_NAMES, iou_lst)):
            present = "✅" if not np.isnan(iou) else "—"
            iou_str = f"{iou*100:.2f}%" if not np.isnan(iou) else "  N/A"
            print(f"{name:<15} {iou_str:>10}  {present:>8}")
        print("─" * 55)
        print(f"{'mIoU':<15} {results['miou']*100:>9.2f}%")
        print(f"{'Pixel Acc.':<15} {results['pixel_acc']*100:>9.2f}%")
        print(f"{'FW-IoU':<15} {results['fw_iou']*100:>9.2f}%")
        print("─" * 55 + "\n")


# ── Validation loop ───────────────────────────────────────────────────────────

@torch.no_grad()
def validate(
    model:       torch.nn.Module,
    val_loader,
    device:      torch.device,
    num_classes: int = NUM_CLASSES,
    use_amp:     bool = True,
) -> Dict[str, float]:
    """
    Run full validation and return metric dictionary.
    Returns: {'miou': float, 'pixel_acc': float, ...}
    """
    model.eval()
    metrics = SegmentationMetrics(num_classes=num_classes)

    pbar = tqdm(val_loader, desc="  Validating", leave=False, ncols=90)
    for batch in pbar:
        images  = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(images)      # (B, C, H, W)

        # Upsample logits to match target resolution if needed
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(
                logits, size=targets.shape[-2:],
                mode="bilinear", align_corners=False,
            )

        preds = logits.argmax(dim=1)   # (B, H, W)
        metrics.update(preds, targets)

        results = metrics.compute()
        pbar.set_postfix(mIoU=f"{results['miou']*100:.2f}%")

    results = metrics.compute()
    return results


# ── Quick evaluation entry point ──────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))

    from utils import load_config, seed_everything, load_checkpoint
    from model import build_model, TTAWrapper
    from dataset import DesertSegDataset, get_val_transforms

    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    parser.add_argument("--config",     default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--tta",        action="store_true", help="Enable TTA")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    seed_everything(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🔍  Evaluating on device: {device}")

    # Load model
    model = build_model(cfg).to(device)
    load_checkpoint(args.checkpoint, model)

    if args.tta:
        tta_cfg = cfg.get("tta", {})
        model   = TTAWrapper(
            model,
            scales=tta_cfg.get("scales", [1.0]),
            flips=tta_cfg.get("flips", True),
        ).to(device)

    # Build val dataset
    val_ds = DesertSegDataset(
        image_dir   = cfg["data"]["train_images"],
        mask_dir    = cfg["data"]["train_masks"],
        transforms  = get_val_transforms(cfg),
        mask_format = cfg["data"].get("mask_format", "index"),
    )
    from torch.utils.data import DataLoader
    val_loader = DataLoader(
        val_ds,
        batch_size  = cfg["inference"]["batch_size"],
        shuffle     = False,
        num_workers = cfg["data"]["num_workers"],
    )

    results = validate(model, val_loader, device,
                       num_classes=cfg["classes"]["num_classes"],
                       use_amp=cfg["training"]["mixed_precision"])

    metrics = SegmentationMetrics(num_classes=cfg["classes"]["num_classes"])
    metrics.conf_matrix  # Already computed above via validate()

    print(f"\n🏆  Evaluation Results")
    print(f"   mIoU       : {results['miou']*100:.3f}%")
    print(f"   Pixel Acc. : {results['pixel_acc']*100:.3f}%")
    print(f"   FW-IoU     : {results['fw_iou']*100:.3f}%")
