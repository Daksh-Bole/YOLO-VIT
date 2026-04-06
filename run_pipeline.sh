#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#   run_pipeline.sh  —  One-click end-to-end pipeline
#   Usage:  bash scripts/run_pipeline.sh
# ─────────────────────────────────────────────────────────────

set -e  # Exit on any error
cd "$(dirname "$0")/.."   # Always run from project root

CONFIG="configs/config.yaml"
CKPT_DIR="checkpoints"
PRED_DIR="predictions"

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "   🏜️  Duality AI Desert Segmentation — Full Pipeline"
echo "═══════════════════════════════════════════════════════════"

# ── Step 1: Download data ────────────────────────────────────
echo ""
echo "📥  Step 1/5 — Download dataset"
python scripts/download_data.py

# ── Step 2: Train model ──────────────────────────────────────
echo ""
echo "🚀  Step 2/5 — Train SegFormer-B5"
python src/train.py --config $CONFIG --no-wandb

# ── Step 3: Evaluate on validation set ───────────────────────
echo ""
echo "🔍  Step 3/5 — Evaluate best checkpoint"
python src/evaluate.py \
    --config $CONFIG \
    --checkpoint $CKPT_DIR/best_model.pth \
    --tta

# ── Step 4: Generate predictions on test set ─────────────────
echo ""
echo "🎯  Step 4/5 — Predict on test images"
python src/predict.py \
    --config $CONFIG \
    --checkpoint $CKPT_DIR/best_model.pth \
    --output $PRED_DIR \
    --tta \
    --benchmark

# ── Step 5: Summary ──────────────────────────────────────────
echo ""
echo "═══════════════════════════════════════════════════════════"
echo "   ✅  Pipeline complete!"
echo "   📦  Best model  : $CKPT_DIR/best_model.pth"
echo "   🖼️   Masks       : $PRED_DIR/masks/"
echo "   📊  Summary CSV : $PRED_DIR/predictions_summary.csv"
echo "═══════════════════════════════════════════════════════════"
