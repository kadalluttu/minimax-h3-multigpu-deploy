#!/bin/bash
# =============================================================================
# Launch 4 ComfyUI workers (one per GPU) — prerequisite for Unified GUI
# =============================================================================
set -euo pipefail

COMFYUI_DIR="/gpfs/fs1/h3-phase0/ComfyUI"
LOG_DIR="/gpfs/fs1/h3-phase0/logs"

mkdir -p "$LOG_DIR"

echo "Launching 4 ComfyUI workers on GPUs 0-3..."
nohup bash "${COMFYUI_DIR}/launch-worker.sh" 0 8181 > "${LOG_DIR}/launch-worker-gpu0.log" 2>&1 &
nohup bash "${COMFYUI_DIR}/launch-worker.sh" 1 8182 > "${LOG_DIR}/launch-worker-gpu1.log" 2>&1 &
nohup bash "${COMFYUI_DIR}/launch-worker.sh" 2 8183 > "${LOG_DIR}/launch-worker-gpu2.log" 2>&1 &
nohup bash "${COMFYUI_DIR}/launch-worker.sh" 3 8184 > "${LOG_DIR}/launch-worker-gpu3.log" 2>&1 &

echo "Workers starting. Verify with:"
echo "  for port in 8181 8182 8183 8184; do curl -s -o /dev/null -w \"Port \$port: %{http_code}\n\" http://localhost:\$port/; done"
