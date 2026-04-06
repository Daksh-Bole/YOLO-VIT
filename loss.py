"""
loss.py — Combined Loss for Semantic Segmentation
──────────────────────────────────────────────────
• Cross-Entropy  (with class weights + label smoothing)
• Dice Loss      (per-class, handle imbalance)
• Focal Loss     (hard-example mining, crucial for 'logs')
• Lovász Loss    (directly optimises IoU)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import numpy as np

from utils import NUM_CLASSES


# ── Dice Loss ─────────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    """
    Soft Dice Loss — the most direct surrogate for IoU.
    Computed per-class and averaged (macro).
    """

    def __init__(
        self,
        num_classes:  int   = NUM_CLASSES,
        smooth:       float = 1.0,
        ignore_index: int   = -1,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.smooth       = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits  : (B, C, H, W)
            targets : (B, H, W) long
        """
        probs = torch.softmax(logits, dim=1)             # (B, C, H, W)

        # One-hot encode targets
        B, C, H, W = probs.shape
        target_one_hot = F.one_hot(
            targets.clamp(0, C - 1), num_classes=C
        ).permute(0, 3, 1, 2).float()                    # (B, C, H, W)

        if self.ignore_index >= 0:
            mask = (targets != self.ignore_index).unsqueeze(1).float()
            probs          = probs * mask
            target_one_hot = target_one_hot * mask

        # Per-class dice
        dims    = (0, 2, 3)
        intersect = (probs * target_one_hot).sum(dims)
        cardinality = (probs + target_one_hot).sum(dims)

        dice_per_class = (2.0 * intersect + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice_per_class.mean()


# ── Focal Loss ────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss — down-weights easy examples, focuses on hard ones.
    Critical for rare classes like 'logs' which often get ignored.
    """

    def __init__(
        self,
        gamma:        float = 2.0,
        alpha:        float = 0.25,
        reduction:    str   = "mean",
        ignore_index: int   = -100,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.gamma        = gamma
        self.alpha        = alpha
        self.reduction    = reduction
        self.ignore_index = ignore_index
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits, targets,
            weight=self.class_weights.to(logits.device) if self.class_weights is not None else None,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        pt    = torch.exp(-ce_loss)
        focal = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal.mean()
        elif self.reduction == "sum":
            return focal.sum()
        return focal


# ── Lovász Loss ───────────────────────────────────────────────────────────────

def lovász_softmax(probs: torch.Tensor, labels: torch.Tensor,
                   classes="present", ignore: Optional[int] = None) -> torch.Tensor:
    """
    Lovász-Softmax loss — directly optimises the mean IoU.
    Reference: Berman et al. 2018 (https://arxiv.org/abs/1705.08790)
    """
    B, C, H, W = probs.shape
    loss = torch.tensor(0.0, device=probs.device, requires_grad=True)

    for b in range(B):
        prob   = probs[b]          # (C, H, W)
        label  = labels[b].view(-1) # (H*W,)
        if ignore is not None:
            valid = label != ignore
            prob  = prob[:, valid.view(H, W)]
            label = label[valid]

        if label.numel() == 0:
            continue

        # Gather class scores
        flat_prob = prob.view(C, -1)  # (C, N)
        for c in range(C):
            if classes == "present" and (label == c).sum() == 0:
                continue
            fg_c  = (label == c).float()
            errors = (1.0 - flat_prob[c] * fg_c - flat_prob[c] * (1 - fg_c)).abs()
            errors_sorted, perm = errors.sort(descending=True)
            fg_sorted = fg_c[perm]
            # Lovász extension
            intersect  = fg_sorted.sum() - fg_sorted.cumsum(0)
            union      = fg_sorted.sum() + (1 - fg_sorted).cumsum(0)
            jaccard    = 1.0 - intersect / union.clamp(min=1)
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
            loss = loss + (errors_sorted * jaccard).sum()

    return loss / (B * C)


class LovászLoss(nn.Module):
    def __init__(self, ignore_index: int = -1):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        return lovász_softmax(
            probs, targets,
            ignore=self.ignore_index if self.ignore_index >= 0 else None,
        )


# ── Combined Loss ─────────────────────────────────────────────────────────────

class CombinedSegLoss(nn.Module):
    """
    Weighted combination of CE + Dice + Focal losses.
    Optionally add Lovász for direct IoU optimisation.

    Default weights (ce=0.4, dice=0.4, focal=0.2) work well.
    Tune via config after baseline runs.
    """

    def __init__(
        self,
        num_classes:    int = NUM_CLASSES,
        ce_weight:      float = 0.4,
        dice_weight:    float = 0.4,
        focal_weight:   float = 0.2,
        focal_gamma:    float = 2.0,
        focal_alpha:    float = 0.25,
        label_smoothing: float = 0.05,
        class_weights:  Optional[torch.Tensor] = None,
        ignore_index:   int = -1,
        use_lovász:     bool = False,
        lovász_weight:  float = 0.2,
    ):
        super().__init__()
        self.ce_w     = ce_weight
        self.dice_w   = dice_weight
        self.focal_w  = focal_weight
        self.lovász_w = lovász_weight
        self.use_lovász = use_lovász

        # Cross-entropy
        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index if ignore_index >= 0 else -100,
            label_smoothing=label_smoothing,
        )

        # Dice
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)

        # Focal
        self.focal = FocalLoss(
            gamma=focal_gamma, alpha=focal_alpha,
            ignore_index=ignore_index if ignore_index >= 0 else -100,
            class_weights=class_weights,
        )

        # Lovász (optional, higher quality but slower)
        if use_lovász:
            self.lovász = LovászLoss(ignore_index=ignore_index)

    def forward(
        self,
        logits:  torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        loss = (
            self.ce_w    * self.ce(logits, targets)
          + self.dice_w  * self.dice(logits, targets)
          + self.focal_w * self.focal(logits, targets)
        )
        if self.use_lovász:
            loss = loss + self.lovász_w * self.lovász(logits, targets)

        return loss


# ── Factory ───────────────────────────────────────────────────────────────────

def build_loss(cfg: dict, class_weights: Optional[torch.Tensor] = None) -> nn.Module:
    loss_cfg = cfg["loss"]
    return CombinedSegLoss(
        num_classes     = cfg["classes"]["num_classes"],
        ce_weight       = loss_cfg["ce_weight"],
        dice_weight     = loss_cfg["dice_weight"],
        focal_weight    = loss_cfg["focal_weight"],
        focal_gamma     = loss_cfg["focal_gamma"],
        focal_alpha     = loss_cfg["focal_alpha"],
        label_smoothing = loss_cfg["label_smoothing"],
        class_weights   = class_weights,
        ignore_index    = -1,
        use_lovász      = False,   # enable after baseline
    )
