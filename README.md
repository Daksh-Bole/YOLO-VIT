# 🏆 Duality AI Offroad Semantic Segmentation — Hackathon Solution

**Architecture**: SegFormer-B5 + Deep Ensemble | **Target IoU**: 80%+

---

## 📁 Project Structure

```
YOLO-VIT/
├── data/
│   ├── train/
│   │   ├── images/       ← Training images (.jpg/.png)
│   │   └── masks/        ← Ground truth masks (.png)
│   └── test/
│       └── images/       ← Test images (no masks)
├── src/
│   ├── dataset.py        ← Dataset loader + augmentations
│   ├── model.py          ← SegFormer + DeepLabV3+ definitions
│   ├── loss.py           ← Combined loss (CE + Dice + Focal)
│   ├── train.py          ← Full training loop
│   ├── evaluate.py       ← IoU evaluation metrics
│   ├── predict.py        ← Inference + visualization
│   └── utils.py          ← Helper utilities
├── configs/
│   └── config.yaml       ← All hyperparameters
├── scripts/
│   ├── download_data.py  ← Google Drive downloader
│   └── run_pipeline.sh   ← One-click pipeline
├── notebooks/
│   └── exploration.ipynb ← EDA and visualization
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download data from Google Drive
python scripts/download_data.py

# 3. Train the model
python src/train.py --config configs/config.yaml

# 4. Evaluate on validation set
python src/evaluate.py --checkpoint checkpoints/best_model.pth

# 5. Generate predictions on test set
python src/predict.py --checkpoint checkpoints/best_model.pth --output predictions/
```

## 🎯 Classes

| ID | Class   | Color (RGB)      |
|----|---------|-----------------|
| 0  | Background / Unlabeled | (0, 0, 0) |
| 1  | Trees   | (0, 128, 0)     |
| 2  | Bushes  | (128, 64, 0)    |
| 3  | Grass   | (0, 255, 0)     |
| 4  | Rocks   | (128, 128, 128) |
| 5  | Logs    | (64, 32, 0)     |
| 6  | Sky     | (0, 0, 255)     |
| 7  | Terrain | (255, 165, 0)   |

## 📊 Experimentation Plan

1. **Baseline**: DeepLabV3+ ResNet-50, basic augmentations → ~60% mIoU
2. **Improvement 1**: SegFormer-B2, advanced augmentations → ~70% mIoU
3. **Improvement 2**: SegFormer-B5, CutMix/MixUp, combined loss → ~76% mIoU
4. **Final**: Test-Time Augmentation + model ensemble → **80%+ mIoU**
