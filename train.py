"""
train.py — Full Training Pipeline
───────────────────────────────────
• Mixed precision (AMP)
• Gradient accumulation
• Cosine scheduler with warmup
• Differential learning rates (backbone vs head)
• Early stopping + best checkpoint saving
• Live mIoU tracking per epoch
"""

import os
import sys
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(__file__))

from utils import (
    load_config, seed_everything, save_checkpoint,
    load_checkpoint, AverageMeter, compute_class_weights, NUM_CLASSES,
)
from dataset import build_dataloaders
from model import build_model
from loss import build_loss
from evaluate import validate, SegmentationMetrics


# ── Argument parser ───────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train Duality Segmentation Model")
    parser.add_argument("--config",    default="configs/config.yaml")
    parser.add_argument("--resume",    default=None, help="Resume from checkpoint path")
    parser.add_argument("--no-wandb",  action="store_true", help="Disable W&B logging")
    parser.add_argument("--fast",      action="store_true",
                        help="Quick smoke-test (5 batches per epoch)")
    return parser.parse_args()


# ── Optimizer with differential LR ───────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg: dict):
    opt_cfg  = cfg["optimizer"]
    lr       = opt_cfg["lr"]
    bb_mult  = opt_cfg["backbone_lr_multiplier"]    # 0.1 → backbone trains slower

    # Separate parameter groups: backbone gets lower LR
    backbone_params = []
    head_params     = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "segformer.segformer.encoder" in name or "encoder" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": backbone_params, "lr": lr * bb_mult},
        {"params": head_params,     "lr": lr},
    ]

    return AdamW(
        param_groups,
        weight_decay=opt_cfg["weight_decay"],
        betas=(0.9, 0.999),
        eps=1e-8,
    )


# ── LR schedulers with warmup ─────────────────────────────────────────────────

def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    sched_cfg     = cfg["scheduler"]
    warmup_epochs = sched_cfg["warmup_epochs"]
    total_epochs  = cfg["training"]["epochs"]
    eta_min       = sched_cfg["eta_min"]

    warmup_steps  = warmup_epochs * steps_per_epoch
    cosine_steps  = (total_epochs - warmup_epochs) * steps_per_epoch

    warmup = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=cosine_steps,
        eta_min=eta_min,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_steps],
    )
    return scheduler


# ── One training epoch ────────────────────────────────────────────────────────

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    criterion,
    scaler,
    device,
    epoch:    int,
    cfg:      dict,
    fast:     bool = False,
) -> dict:
    model.train()
    loss_meter = AverageMeter()
    metrics    = SegmentationMetrics(num_classes=cfg["classes"]["num_classes"])
    grad_accum = cfg["training"]["gradient_accumulation_steps"]
    clip_val   = cfg["training"]["gradient_clip"]

    pbar = tqdm(loader, desc=f"  Epoch {epoch:03d} [Train]", ncols=100, leave=False)
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(pbar):
        if fast and step >= 5:
            break

        images  = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)

        with autocast(enabled=cfg["training"]["mixed_precision"]):
            logits = model(images)

            if logits.shape[-2:] != targets.shape[-2:]:
                logits = F.interpolate(
                    logits, size=targets.shape[-2:],
                    mode="bilinear", align_corners=False,
                )

            loss = criterion(logits, targets)
            loss = loss / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_val)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        loss_meter.update(loss.item() * grad_accum, images.size(0))

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            metrics.update(preds, targets)

        current_miou = metrics.compute()["miou"]
        current_lr   = optimizer.param_groups[-1]["lr"]
        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            mIoU=f"{current_miou*100:.2f}%",
            lr=f"{current_lr:.2e}",
        )

    results = metrics.compute()
    results["loss"] = loss_meter.avg
    return results


# ── Main training loop ────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    cfg    = load_config(args.config)
    seed_everything(cfg["training"]["seed"])

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp    = cfg["training"]["mixed_precision"] and device.type == "cuda"
    num_classes = cfg["classes"]["num_classes"]

    print("\n" + "═" * 60)
    print("   🏜️  Duality AI — Desert Segmentation Trainer")
    print("═" * 60)
    print(f"  Device    : {device}")
    print(f"  AMP       : {use_amp}")
    print(f"  Epochs    : {cfg['training']['epochs']}")
    print(f"  Batch     : {cfg['training']['batch_size']} × {cfg['training']['gradient_accumulation_steps']} (accum)")

    # ── W&B logging (optional) ─────────────────────────────────────────────
    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project="duality-desert-seg",
                name=f"segformer-b5-run-{time.strftime('%m%d-%H%M')}",
                config=cfg,
            )
        except Exception:
            print("  ⚠️  W&B not available, skipping.")
            use_wandb = False

    # ── Class weights ──────────────────────────────────────────────────────
    class_weights = None
    if cfg["loss"]["class_weights"] is None:
        mask_dir = cfg["data"]["train_masks"]
        if Path(mask_dir).exists():
            class_weights = compute_class_weights(mask_dir, num_classes).to(device)

    # ── Dataloaders ─────────────────────────────────────────────────────────
    print("\n📂  Building dataloaders …")
    train_loader, val_loader, _, _ = build_dataloaders(cfg, None, None)
    steps_per_epoch = len(train_loader)

    # ── Model ───────────────────────────────────────────────────────────────
    print("\n🔧  Building model …")
    model = build_model(cfg).to(device)
    if torch.cuda.device_count() > 1:
        print(f"  Using {torch.cuda.device_count()} GPUs (DataParallel)")
        model = nn.DataParallel(model)

    # ── Loss / Optimizer / Scheduler ────────────────────────────────────────
    criterion = build_loss(cfg, class_weights=class_weights).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)
    scaler    = GradScaler(enabled=use_amp)

    # ── Resume ──────────────────────────────────────────────────────────────
    start_epoch = 0
    best_miou   = 0.0

    ckpt_dir = Path(cfg["data"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume and Path(args.resume).exists():
        start_epoch, best_miou = load_checkpoint(
            args.resume, model, optimizer, scheduler
        )
        start_epoch += 1

    # ── Training loop ────────────────────────────────────────────────────────
    print(f"\n🚀  Starting training from epoch {start_epoch} …\n")
    patience       = 15      # Early stopping patience
    no_improve_cnt = 0

    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        t0 = time.time()

        # Train
        train_res = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            criterion, scaler, device, epoch, cfg, fast=args.fast,
        )

        # Validate
        val_res = validate(
            model, val_loader, device,
            num_classes=num_classes,
            use_amp=use_amp,
        )

        elapsed = time.time() - t0
        miou    = val_res["miou"]
        is_best = miou > best_miou

        if is_best:
            best_miou      = miou
            no_improve_cnt = 0
        else:
            no_improve_cnt += 1

        # Print epoch summary
        print(
            f"  Epoch {epoch:03d}/{cfg['training']['epochs']-1}  "
            f"| loss={train_res['loss']:.4f}  "
            f"| train_mIoU={train_res['miou']*100:.2f}%  "
            f"| val_mIoU={miou*100:.2f}%  "
            f"| best={best_miou*100:.2f}%  "
            f"| {'⭐ NEW BEST' if is_best else ''}  "
            f"[{elapsed:.0f}s]"
        )

        # W&B logging
        if use_wandb:
            import wandb
            wandb.log({
                "epoch":              epoch,
                "train/loss":         train_res["loss"],
                "train/miou":         train_res["miou"],
                "val/miou":           miou,
                "val/pixel_acc":      val_res["pixel_acc"],
                "val/fw_iou":         val_res["fw_iou"],
                "lr":                 optimizer.param_groups[-1]["lr"],
                **{f"val/iou_{n}": v
                   for n, v in zip(
                       cfg["classes"]["names"],
                       val_res["iou_per_class"],
                   ) if v is not None and not np.isnan(v)},
            })

        # Save checkpoints
        raw_model = model.module if isinstance(model, nn.DataParallel) else model
        state = {
            "epoch":     epoch,
            "model":     raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_miou": best_miou,
            "cfg":       cfg,
        }

        save_checkpoint(state, str(ckpt_dir / "last.pth"))
        if is_best:
            save_checkpoint(state, str(ckpt_dir / "best_model.pth"))
            print(f"     🏆  New best mIoU: {best_miou*100:.3f}%")

        # Periodic checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            save_checkpoint(state, str(ckpt_dir / f"epoch_{epoch:03d}.pth"))

        # Early stopping
        if no_improve_cnt >= patience:
            print(f"\n⏸️  Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs)")
            break

    print("\n" + "═" * 60)
    print(f"  ✅  Training complete!")
    print(f"  🏆  Best validation mIoU: {best_miou*100:.3f}%")
    print(f"  📦  Best checkpoint: {ckpt_dir / 'best_model.pth'}")
    print("═" * 60)

    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
