#!/bin/bash
# =============================================================================
# ComfyUI H3 worker — single GPU, port 8180+GPU
# =============================================================================
# Usage: launch-worker.sh <gpu_id> <port>
#
# NOTE: Do NOT set CUDA_VISIBLE_DEVICES on this host (IBM_Dev/scalenode1).
# It breaks CUDA initialization for GPUs 1-3 with "invalid device ordinal".
# Use ComfyUI's --cuda-device flag instead, which maps the logical device
# within the process without touching the environment variable.
#
# Example:
#   ./launch-worker.sh 0 8181   # GPU 0, port 8181
#   ./launch-worker.sh 1 8182   # GPU 1, port 8182
# =============================================================================
set -euo pipefail

GPU="${1:?Usage: launch-worker.sh <gpu_id> <port>}"
PORT="${2:?Usage: launch-worker.sh <gpu_id> <port>}"

COMFYUI_DIR="/gpfs/fs1/h3-phase0/ComfyUI"
OUTPUT_DIR="/gpfs/fs1/video/outputs"
TEMP_DIR="/gpfs/fs1/video/temp"
LOG_DIR="/gpfs/fs1/h3-phase0/logs"

cd "$COMFYUI_DIR" || { echo "ERROR: Cannot cd to $COMFYUI_DIR"; exit 1; }

mkdir -p "$OUTPUT_DIR" "$TEMP_DIR" "$LOG_DIR"

# CRITICAL: Unset CUDA_VISIBLE_DEVICES if inherited from environment
unset CUDA_VISIBLE_DEVICES

echo "=== Launching ComfyUI H3 worker ==="
echo "  GPU:    $GPU"
echo "  Port:   $PORT"
echo "  Dir:    $COMFYUI_DIR"
echo "  Output: $OUTPUT_DIR"
echo "  Temp:   $TEMP_DIR"
echo ""

exec ./venv/bin/python main.py \
  --cuda-device "$GPU" \
  --port "$PORT" \
  --listen 0.0.0.0 \
  --output-directory "$OUTPUT_DIR" \
  --temp-directory "$TEMP_DIR" \
  >> "$LOG_DIR/comfy-gpu${GPU}.log" 2>&1