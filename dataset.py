"""
dataset.py — Desert Semantic Segmentation Dataset
──────────────────────────────────────────────────
• Loads image + mask pairs
• Applies rich albumentations augmentation pipeline
• Handles CutMix / MixUp in collate_fn
• Supports mask encoding from both grey-scale index masks
  and RGB colour-coded masks
"""

import os
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import albumentations as A
from albumentations.pytorch import ToTensorV2

from utils import CLASS_COLORS, NUM_CLASSES, rgb_to_mask


# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_train_transforms(cfg: dict) -> A.Compose:
    aug = cfg["augmentation"]
    h, w = cfg["model"]["image_size"]

    return A.Compose([
        # ── Resize / crop ───────────────────────────────────────────────
        A.RandomResizedCrop(
            height=h, width=w,
            scale=(0.5, 1.0), ratio=(0.75, 1.33), p=1.0
        ),

        # ── Geometric ───────────────────────────────────────────────────
        A.HorizontalFlip(p=aug["horizontal_flip_p"]),
        A.ShiftScaleRotate(
            shift_limit=0.05, scale_limit=0.1,
            rotate_limit=aug["random_rotate_limit"],
            border_mode=cv2.BORDER_REFLECT_101,
            p=aug["random_rotate_p"]
        ),
        A.ElasticTransform(alpha=120, sigma=6, p=aug["elastic_p"]),
        A.GridDistortion(num_steps=5, distort_limit=0.15, p=aug["grid_distortion_p"]),
        A.Perspective(scale=(0.02, 0.08), p=aug["perspective_p"]),

        # ── Color / photometric (desert-specific) ────────────────────────
        A.OneOf([
            A.ColorJitter(
                brightness=aug["brightness_limit"],
                contrast=aug["contrast_limit"],
                saturation=aug["sat_shift_limit"] / 100,
                hue=aug["hue_shift_limit"] / 360,
                p=1.0
            ),
            A.HueSaturationValue(
                hue_shift_limit=aug["hue_shift_limit"],
                sat_shift_limit=aug["sat_shift_limit"],
                val_shift_limit=aug["val_shift_limit"],
                p=1.0
            ),
            A.RandomBrightnessContrast(
                brightness_limit=aug["brightness_limit"],
                contrast_limit=aug["contrast_limit"],
                p=1.0
            ),
        ], p=aug["color_jitter_p"]),

        # Simulate desert sun / atmospheric effects
        A.RandomSunFlare(
            flare_roi=(0, 0, 1, 0.4),
            src_radius=150,
            num_flare_circles_lower=1,
            num_flare_circles_upper=3,
            p=aug["random_sun_flare_p"]
        ),
        A.RandomShadow(p=aug["random_shadow_p"]),
        A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.2, p=aug["random_fog_p"]),
        A.CLAHE(clip_limit=4.0, p=0.15),          # Enhance contrast for dust haze
        A.RandomGamma(gamma_limit=(80, 120), p=0.2),
        A.ToGray(p=0.03),                          # Tiny chance grayscale robustness

        # ── Noise / blur ─────────────────────────────────────────────────
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.Sharpen(alpha=(0.1, 0.4), p=1.0),
        ], p=aug["blur_p"]),
        A.GaussNoise(var_limit=(10, 50), p=aug["noise_p"]),

        # ── Dropout (simulate occlusion / logs out of frame) ──────────────
        A.CoarseDropout(
            max_holes=8, max_height=h // 8, max_width=w // 8,
            min_holes=2, fill_value=0, mask_fill_value=0,
            p=aug["coarse_dropout_p"]
        ),

        # ── Normalise + to tensor ─────────────────────────────────────────
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_val_transforms(cfg: dict) -> A.Compose:
    h, w = cfg["model"]["image_size"]
    return A.Compose([
        A.Resize(h, w),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def get_test_transforms(cfg: dict) -> A.Compose:
    h, w = cfg["model"]["inference_size"]
    return A.Compose([
        A.Resize(h, w),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class DesertSegDataset(Dataset):
    """
    Supports two mask formats:
      - 'index' : single-channel PNG where pixel value == class ID
      - 'rgb'   : 3-channel PNG with class colour coding
    """

    IMG_EXTENSIONS  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    MASK_EXTENSIONS = {".png"}

    def __init__(
        self,
        image_dir:   str,
        mask_dir:    Optional[str],
        transforms:  Optional[A.Compose] = None,
        mask_format: str = "index",      # 'index' or 'rgb'
    ):
        self.image_dir   = Path(image_dir)
        self.mask_dir    = Path(mask_dir) if mask_dir else None
        self.transforms  = transforms
        self.mask_format = mask_format

        self.image_paths = sorted([
            p for p in self.image_dir.iterdir()
            if p.suffix.lower() in self.IMG_EXTENSIONS
        ])

        if self.mask_dir is not None:
            self.mask_paths = [
                self._find_mask(img_path) for img_path in self.image_paths
            ]
        else:
            self.mask_paths = [None] * len(self.image_paths)

        print(f"  Dataset: {len(self.image_paths)} images  |  "
              f"masks={'yes' if self.mask_dir else 'no'}  |  "
              f"format={mask_format}")

    def _find_mask(self, img_path: Path) -> Path:
        """Try to locate the corresponding mask file."""
        for ext in self.MASK_EXTENSIONS:
            candidate = self.mask_dir / (img_path.stem + ext)
            if candidate.exists():
                return candidate
        # Fallback: same stem, any extension in mask dir
        matches = list(self.mask_dir.glob(img_path.stem + ".*"))
        if matches:
            return matches[0]
        raise FileNotFoundError(
            f"No mask found for {img_path.name} in {self.mask_dir}"
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Cannot load image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _load_mask(self, path: Path) -> np.ndarray:
        if self.mask_format == "rgb":
            rgb = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            return rgb_to_mask(rgb).astype(np.int64)
        else:
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise IOError(f"Cannot load mask: {path}")
            # Clip to valid class range
            mask = np.clip(mask, 0, NUM_CLASSES - 1)
            return mask.astype(np.int64)

    def __getitem__(self, idx: int) -> Dict:
        img_path  = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        image = self._load_image(img_path)
        mask  = self._load_mask(mask_path) if mask_path else np.zeros(
            image.shape[:2], dtype=np.int64
        )

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]           # (C,H,W) float tensor
            mask  = augmented["mask"].long()     # (H,W) long tensor

        return {
            "image":    image,
            "mask":     mask,
            "img_path": str(img_path),
        }


# ── CutMix collate ────────────────────────────────────────────────────────────

def cutmix_collate_fn(
    batch: List[Dict],
    cutmix_p: float = 0.4,
    mixup_p:  float = 0.2,
) -> Dict:
    """
    Custom collate that randomly applies CutMix or MixUp at the batch level.
    Works on (C,H,W) image tensors and (H,W) long mask tensors.
    """
    images = torch.stack([b["image"] for b in batch])
    masks  = torch.stack([b["mask"]  for b in batch])
    paths  = [b["img_path"] for b in batch]

    r = random.random()

    if r < cutmix_p:
        # ── CutMix ───────────────────────────────────────────────────────
        B, C, H, W = images.shape
        lam  = np.random.beta(1.0, 1.0)
        rand_index = torch.randperm(B)

        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        cx    = random.randint(0, W)
        cy    = random.randint(0, H)
        x1 = np.clip(cx - cut_w // 2, 0, W)
        x2 = np.clip(cx + cut_w // 2, 0, W)
        y1 = np.clip(cy - cut_h // 2, 0, H)
        y2 = np.clip(cy + cut_h // 2, 0, H)

        images[:, :, y1:y2, x1:x2] = images[rand_index, :, y1:y2, x1:x2]
        masks[:, y1:y2, x1:x2]     = masks[rand_index, y1:y2, x1:x2]

    elif r < cutmix_p + mixup_p:
        # ── MixUp ────────────────────────────────────────────────────────
        rand_index = torch.randperm(images.shape[0])
        lam   = np.random.beta(0.4, 0.4)
        images = lam * images + (1 - lam) * images[rand_index]
        # For masks: take the dominant class per pixel
        masks  = torch.where(
            torch.rand_like(masks.float()) < lam, masks, masks[rand_index]
        )

    return {"image": images, "mask": masks, "img_path": paths}


# ── DataLoader builders ───────────────────────────────────────────────────────

def build_dataloaders(cfg: dict, train_paths, val_paths):
    """
    train_paths / val_paths: list of (img_path, mask_path) tuples
    Returns (train_loader, val_loader)
    """
    from torch.utils.data import DataLoader, Subset
    import functools

    train_aug = get_train_transforms(cfg)
    val_aug   = get_val_transforms(cfg)

    # Build full dataset and split
    train_ds = DesertSegDataset(
        image_dir=cfg["data"]["train_images"],
        mask_dir=cfg["data"]["train_masks"],
        transforms=train_aug,
        mask_format=cfg["data"].get("mask_format", "index"),
    )
    val_ds = DesertSegDataset(
        image_dir=cfg["data"]["train_images"],
        mask_dir=cfg["data"]["train_masks"],
        transforms=val_aug,
        mask_format=cfg["data"].get("mask_format", "index"),
    )

    n      = len(train_ds)
    n_val  = max(1, int(n * cfg["training"]["val_split"]))
    n_train = n - n_val

    indices = list(range(n))
    random.shuffle(indices)
    train_idx, val_idx = indices[:n_train], indices[n_train:]

    train_subset = Subset(train_ds, train_idx)
    val_subset   = Subset(val_ds,   val_idx)

    cutmix_p = cfg["augmentation"]["cutmix_p"]
    mixup_p  = cfg["augmentation"]["mixup_p"]

    train_loader = DataLoader(
        train_subset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        drop_last=True,
        collate_fn=functools.partial(
            cutmix_collate_fn, cutmix_p=cutmix_p, mixup_p=mixup_p
        ),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=cfg["data"]["pin_memory"],
        drop_last=False,
    )

    print(f"  Train: {len(train_subset)} samples | Val: {len(val_subset)} samples")
    return train_loader, val_loader, train_idx, val_idx
