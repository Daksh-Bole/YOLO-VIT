"""
model.py — SegFormer + DeepLabV3+ + UNet ensemble
──────────────────────────────────────────────────
• Primary:  SegFormer-B5 (best accuracy/speed tradeoff)
• Fallback: DeepLabV3+ with SE-ResNeXt101
• Ensemble: Average logits from multiple checkpoints
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from utils import NUM_CLASSES


# ── SegFormer (via HuggingFace transformers) ──────────────────────────────────

class SegFormerSeg(nn.Module):
    """
    SegFormer wrapper for semantic segmentation.
    Architecture: MiT-B5 encoder + MLP decoder head.
    State-of-the-art accuracy with fast inference (~18ms on T4).
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        model_name:  str = "nvidia/mit-b5",
        pretrained:  bool = True,
    ):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation, SegformerConfig

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            config = SegformerConfig.from_pretrained(model_name)
            config.num_labels = num_classes
            self.model = SegformerForSemanticSegmentation(config)

        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args: x (B, 3, H, W)
        Returns: logits (B, num_classes, H, W) — upsampled to input resolution
        """
        B, C, H, W = x.shape
        outputs = self.model(pixel_values=x)
        logits  = outputs.logits  # (B, num_classes, H/4, W/4)
        logits  = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return logits


# ── DeepLabV3+ via segmentation_models_pytorch ───────────────────────────────

class DeepLabV3PlusSeg(nn.Module):
    """
    DeepLabV3+ with powerful pretrained encoders.
    Best fallback when SegFormer weights are unavailable.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        encoder:     str = "se_resnext101_32x4d",
        pretrained:  bool = True,
    ):
        super().__init__()
        import segmentation_models_pytorch as smp

        weights = "imagenet" if pretrained else None
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=num_classes,
        )
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ── UNet++ via segmentation_models_pytorch ────────────────────────────────────

class UNetPlusPlusSeg(nn.Module):
    """UNet++ — excellent boundary delineation, good for small objects (logs)."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        encoder:     str = "efficientnet-b7",
        pretrained:  bool = True,
    ):
        super().__init__()
        import segmentation_models_pytorch as smp

        weights = "imagenet" if pretrained else None
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=num_classes,
            decoder_attention_type="scse",  # Squeeze-and-Excitation attention
        )
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ── CBAM Attention Block ──────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.fc(self.avg_pool(x))
        mx  = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx  = x.max(1, keepdim=True).values
        attn = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * attn


# ── Ensemble wrapper ──────────────────────────────────────────────────────────

class EnsembleModel(nn.Module):
    """
    Wraps multiple models and averages their probability outputs.
    Used at inference time to boost mIoU by ~2-4%.
    """

    def __init__(self, models: List[nn.Module]):
        super().__init__()
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = []
        for model in self.models:
            model.eval()
            logits = model(x)
            probs.append(torch.softmax(logits, dim=1))
        return torch.stack(probs).mean(0)   # averaged probabilities


# ── Test-Time Augmentation ────────────────────────────────────────────────────

class TTAWrapper(nn.Module):
    """
    Applies horizontal flip TTA and multi-scale TTA.
    Averages predictions in probability space.
    """

    def __init__(
        self,
        model:  nn.Module,
        scales: List[float] = (0.75, 1.0, 1.25),
        flips:  bool = True,
    ):
        super().__init__()
        self.model  = model
        self.scales = scales
        self.flips  = flips

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pred_list   = []

        for scale in self.scales:
            sh = int(H * scale)
            sw = int(W * scale)
            x_scaled = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False)

            # Original
            logits = self.model(x_scaled)
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
            pred_list.append(torch.softmax(logits, dim=1))

            if self.flips:
                # Horizontal flip
                xf     = torch.flip(x_scaled, dims=[3])
                logits = self.model(xf)
                logits = torch.flip(logits, dims=[3])
                logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
                pred_list.append(torch.softmax(logits, dim=1))

        return torch.stack(pred_list).mean(0)   # (B, C, H, W)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(cfg: dict) -> nn.Module:
    arch      = cfg["model"]["architecture"]
    encoder   = cfg["model"]["encoder"]
    pretrained = cfg["model"]["pretrained"]
    nc        = cfg["classes"]["num_classes"]

    print(f"  Building model: {arch}  |  encoder: {encoder}  |  classes: {nc}")

    if arch == "segformer":
        model = SegFormerSeg(num_classes=nc, model_name=encoder, pretrained=pretrained)

    elif arch == "deeplabv3plus":
        model = DeepLabV3PlusSeg(num_classes=nc, encoder=encoder, pretrained=pretrained)

    elif arch == "unet":
        model = UNetPlusPlusSeg(num_classes=nc, encoder=encoder, pretrained=pretrained)

    else:
        raise ValueError(f"Unknown architecture: {arch}")

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"     Trainable params: {total_params:.1f}M")
    return model
