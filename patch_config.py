"""
configs/config.yaml also needs mask_format key — this script
patches it into the config after auto-detection.

Usage:
    python scripts/patch_config.py --mask_dir data/train/masks
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from detect_mask_format import detect_format

import yaml

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"


def patch(mask_dir: str):
    fmt = detect_format(mask_dir)
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["mask_format"] = fmt
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    print(f"\n  ✅  Patched configs/config.yaml  →  mask_format: {fmt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask_dir", default="data/train/masks")
    args = parser.parse_args()
    patch(args.mask_dir)
