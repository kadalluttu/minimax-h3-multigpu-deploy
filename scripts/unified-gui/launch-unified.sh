#!/bin/bash
# =============================================================================
# MiniMax-H3 Unified GUI — single entry point for human creators + agents
#
# Launches a Flask app on port 8180 that:
#   1. Presents a unified web form (human creators)
#   2. Accepts job submissions via JSON API (agents)
#   3. Splits a single video across 4 ComfyUI workers (GPUs 0-3, ports 8181-8184)
#   4. Polls workers until all chunks complete
#   5. Stitches chunks into a single MP4
#
# Prerequisites:
#   - 4 ComfyUI workers running on ports 8181-8184 (one per GPU)
#   - Python venv at /gpfs/fs1/h3-phase0/ComfyUI/venv/
#   - ffmpeg installed
#
# Usage:
#   ./scripts/unified-gui/launch-unified.sh
# =============================================================================
set -euo pipefail

COMFYUI_DIR="/gpfs/fs1/h3-phase0/ComfyUI"
VENV="${COMFYUI_DIR}/venv"
GUI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="${GUI_DIR}/unified-gui/app.py"

PORT="${PORT:-8180}"

echo "=== MiniMax-H3 Unified GUI ==="
echo "  GUI port:    $PORT"
echo "  App:         $APP"
echo "  Workers:     GPUs 0-3 on ports 8181-8184"
echo ""

# Check workers are reachable
for port in 8181 8182 8183 8184; do
  if ! curl -s -o /dev/null -w "%{http_code}" "http://localhost:$port/" 2>/dev/null | grep -q "200"; then
    echo "WARNING: Worker on port $port is not reachable. Start workers first with:"
    echo "  ./scripts/launch-worker.sh 0 8181 &"
    echo "  ./scripts/launch-worker.sh 1 8182 &"
    echo "  ./scripts/launch-worker.sh 2 8183 &"
    echo "  ./scripts/launch-worker.sh 3 8184 &"
  fi
done

# Check ffmpeg
if ! command -v ffmpeg &>/dev/null; then
  echo "ERROR: ffmpeg not found. Install ffmpeg for MP4 stitching."
  exit 1
fi

# Activate venv if available
if [ -f "${VENV}/bin/activate" ]; then
  source "${VENV}/bin/activate"
fi

# Install Flask if needed
if ! python3 -c "import flask" 2>/dev/null; then
  echo "Installing Flask..."
  pip install flask 2>/dev/null || pip install --user flask 2>/dev/null || true
fi

echo "Starting unified GUI at http://0.0.0.0:${PORT}/"
exec python3 "${APP}"
