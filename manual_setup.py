"""
manual_setup.py
───────────────
Helps you manually set up the dataset after downloading from Google Drive.

STEP 1:  Download the folders manually:
  Training: https://drive.google.com/drive/folders/1TlxIYew2ViqQypUIDmixuDifU9qCkzcw
  Test:     https://drive.google.com/drive/folders/1YFutS0sJJ5az5VBJjOog6mFMn3jtVMh2

STEP 2:  Run this script to auto-organize them:
  python scripts/manual_setup.py --train_src ~/Downloads/TRAIN_FOLDER --test_src ~/Downloads/TEST_FOLDER

STEP 3:  Detect mask format:
  python scripts/detect_mask_format.py --mask_dir data/train/masks

STEP 4:  Train:
  python src/train.py --config configs/config.yaml
"""

import argparse
import shutil
import os
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

IMG_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXTS = {".png"}


def is_mask(path: Path) -> bool:
    """Heuristic: masks usually have fewer unique pixel values and no 3-channel colour."""
    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return False
        if img.ndim == 2:
            return True      # Grayscale → definitely a mask
        if img.ndim == 3:
            # Check if it looks like a colour-coded mask (limited palette)
            flat = img.reshape(-1, img.shape[2])
            unique = len(set(map(tuple, flat[:5000])))  # sample 5k pixels
            return unique < 50   # <50 unique colours → likely a mask palette
    except Exception:
        return False
    return False


def organize(src_dir: Path, img_dst: Path, mask_dst: Path, label: str):
    img_dst.mkdir(parents=True, exist_ok=True)
    mask_dst.mkdir(parents=True, exist_ok=True)

    files = [f for f in src_dir.rglob("*") if f.is_file()
             and f.suffix.lower() in IMG_EXTS]

    n_img = n_mask = 0
    for f in files:
        if is_mask(f):
            shutil.copy2(f, mask_dst / f.name)
            n_mask += 1
        else:
            shutil.copy2(f, img_dst / f.name)
            n_img += 1

    print(f"  {label}: copied {n_img} images  +  {n_mask} masks")


def main():
    parser = argparse.ArgumentParser(description="Organize manually downloaded data")
    parser.add_argument("--train_src", required=True,
                        help="Path to downloaded training folder")
    parser.add_argument("--test_src",  required=True,
                        help="Path to downloaded test folder")
    args = parser.parse_args()

    train_src = Path(args.train_src).expanduser().resolve()
    test_src  = Path(args.test_src).expanduser().resolve()

    if not train_src.exists():
        print(f"❌  Training folder not found: {train_src}")
        return
    if not test_src.exists():
        print(f"❌  Test folder not found: {test_src}")
        return

    print("\n📂  Organizing dataset …")
    organize(train_src, ROOT/"data/train/images", ROOT/"data/train/masks", "Train")
    organize(test_src,  ROOT/"data/test/images",  ROOT/"data/test/images", "Test")

    print("\n✅  Dataset ready!")
    print("   Next:  python scripts/detect_mask_format.py --mask_dir data/train/masks")


if __name__ == "__main__":
    main()
