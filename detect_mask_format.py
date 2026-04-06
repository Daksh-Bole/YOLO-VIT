"""
Mask format auto-detection helper.
Run this once on your dataset to determine whether masks are:
  - 'index'  : single-channel PNG, pixel value = class ID
  - 'rgb'    : 3-channel PNG, colour-coded

Usage:
    python scripts/detect_mask_format.py --mask_dir data/train/masks
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from utils import CLASS_COLORS, NUM_CLASSES


def detect_format(mask_dir: str, n_samples: int = 20):
    paths = sorted(Path(mask_dir).glob("*.png"))[:n_samples]
    if not paths:
        paths = sorted(Path(mask_dir).glob("*.[pjPJ][pnNP][gG]*"))[:n_samples]
    if not paths:
        print(f"  ⚠️  No masks found in: {mask_dir}")
        return "index"   # safe default

    index_votes = 0
    rgb_votes   = 0

    for p in paths:
        mask = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        if mask.ndim == 2:
            unique = np.unique(mask)
            if unique.max() < NUM_CLASSES:
                index_votes += 1
            else:
                print(f"  ⚠️  {p.name}: grayscale but max pixel={unique.max()} > {NUM_CLASSES-1}")
                index_votes += 1  # still index, just wrong class count
        elif mask.ndim == 3:
            rgb_votes += 1

    print(f"\n  Masks checked  : {len(paths)}")
    print(f"  Index votes    : {index_votes}")
    print(f"  RGB votes      : {rgb_votes}")

    if index_votes >= rgb_votes:
        print("\n  ✅  Format detected: index")
        print("      In config.yaml → data.mask_format: index")
        return "index"
    else:
        print("\n  ✅  Format detected: rgb")
        print("      In config.yaml → data.mask_format: rgb")
        return "rgb"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-detect mask format")
    parser.add_argument("--mask_dir", default="data/train/masks")
    args = parser.parse_args()
    detect_format(args.mask_dir)
