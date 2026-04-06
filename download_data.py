"""
download_data.py
────────────────
Downloads training and test data from Google Drive.
Tries multiple strategies in order:
  1. gdown folder download (requires public "Anyone with link" permission)
  2. direct file-list fallback via gdown
  3. Prints manual download instructions if all fail

Usage:
    python scripts/download_data.py
"""

import os
import sys
import subprocess
from pathlib import Path

# ── Google Drive IDs ──────────────────────────────────────────────────────────
TRAIN_FOLDER_ID = "1TlxIYew2ViqQypUIDmixuDifU9qCkzcw"
TEST_FOLDER_ID  = "1YFutS0sJJ5az5VBJjOog6mFMn3jtVMh2"

BASE_DIR = Path(__file__).resolve().parent.parent


def setup_dirs():
    for sub in ["data/train/images", "data/train/masks", "data/test/images"]:
        (BASE_DIR / sub).mkdir(parents=True, exist_ok=True)


def try_gdown_folder(folder_id: str, dest: Path, label: str) -> bool:
    """Attempt gdown folder download, return True on success."""
    url = f"https://drive.google.com/drive/folders/{folder_id}"
    print(f"  Attempting gdown folder: {url}")
    try:
        import gdown
        gdown.download_folder(
            url=url,
            output=str(dest),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
        )
        files = list(dest.rglob("*"))
        if files:
            print(f"  ✅  {label}: {len(files)} items downloaded.")
            return True
    except Exception as e:
        print(f"  ⚠️  gdown failed: {e}")
    return False


def print_manual_instructions():
    print("""
╔══════════════════════════════════════════════════════════════╗
║          📥  MANUAL DOWNLOAD REQUIRED                        ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  The Google Drive folders need manual download because they  ║
║  either require login or have access restrictions.           ║
║                                                              ║
║  STEP 1 — Open these links in your browser and download:     ║
║                                                              ║
║  TRAIN:                                                      ║
║  https://drive.google.com/drive/folders/                     ║
║        1TlxIYew2ViqQypUIDmixuDifU9qCkzcw                    ║
║                                                              ║
║  TEST:                                                       ║
║  https://drive.google.com/drive/folders/                     ║
║        1YFutS0sJJ5az5VBJjOog6mFMn3jtVMh2                    ║
║                                                              ║
║  STEP 2 — Place them in this structure:                      ║
║                                                              ║
║  YOLO-VIT/                                                   ║
║  └── data/                                                   ║
║      ├── train/                                              ║
║      │   ├── images/   ← training images (.jpg/.png)         ║
║      │   └── masks/    ← segmentation masks (.png)           ║
║      └── test/                                               ║
║          └── images/   ← test images (no masks)              ║
║                                                              ║
║  STEP 3 — Run the auto-organizer if downloaded as zip:       ║
║                                                              ║
║  python scripts/manual_setup.py \\                           ║
║    --train_src ~/Downloads/TRAIN_FOLDER \\                   ║
║    --test_src  ~/Downloads/TEST_FOLDER                       ║
║                                                              ║
║  STEP 4 — Detect mask format:                               ║
║  python scripts/detect_mask_format.py                        ║
║                                                              ║
║  STEP 5 — Start training:                                    ║
║  python src/train.py --config configs/config.yaml            ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
""")


def verify_structure():
    checks = {
        "Train images": BASE_DIR / "data" / "train" / "images",
        "Train masks":  BASE_DIR / "data" / "train" / "masks",
        "Test images":  BASE_DIR / "data" / "test"  / "images",
    }
    all_ok = True
    print("\n📂  Data directory status:")
    for label, path in checks.items():
        files = list(path.glob("*")) if path.exists() else []
        status = "✅" if files else "⚠️  EMPTY"
        print(f"   {status}  {path.relative_to(BASE_DIR)}  ({len(files)} files)")
        if not files:
            all_ok = False
    return all_ok


if __name__ == "__main__":
    print("=" * 62)
    print("   Duality AI — Dataset Downloader")
    print("=" * 62)

    setup_dirs()

    train_dest = BASE_DIR / "data" / "train"
    test_dest  = BASE_DIR / "data" / "test"

    print(f"\n📥  Downloading Training Data …")
    train_ok = try_gdown_folder(TRAIN_FOLDER_ID, train_dest, "Training")

    print(f"\n📥  Downloading Test Data …")
    test_ok  = try_gdown_folder(TEST_FOLDER_ID,  test_dest,  "Test")

    ok = verify_structure()

    if not ok:
        print_manual_instructions()
    else:
        print("\n🎯  Next step:")
        print("    python scripts/detect_mask_format.py --mask_dir data/train/masks")
        print("    python src/train.py --config configs/config.yaml")
