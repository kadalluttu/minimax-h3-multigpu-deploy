# Unified GUI — Single video, 4 GPUs, parallel processing

## Architecture

The Unified GUI provides a single web interface that orchestrates MiniMax-H3
video generation across 4 ComfyUI workers (one per GPU, GPUs 0–3).

```
┌─────────────────────────────────────────────────────────────────┐
│                    Unified GUI (port 8180)                      │
│              One form • One API • One MP4 output                │
└──────────────┬──────────────┬──────────────┬──────────────────┘
               │              │              │
          GPU 0 (8181)   GPU 1 (8182)   GPU 2 (8183)   GPU 3 (8184)
          Frames 0-30    Frames 31-61   Frames 62-92   Frames 93-124
                                                                   │
                                                                   ▼
                                                  Stitch → Single MP4
```

## How it works

1. **Human creator** opens `http://localhost:8180/` and fills out a simple form
   (prompt, variant, steps, resolution, frames, FPS).
2. **Agent** submits the same job via `POST /api/jobs` with JSON.
3. The orchestrator splits the total frame count into 4 contiguous chunks.
4. Each chunk is submitted to a ComfyUI worker via its `/prompt` API.
5. The GUI polls all 4 workers' `/history` endpoints until rendering completes.
6. All PNG chunks are stitched into a single MP4 via `ffmpeg`.
7. The human downloads the final MP4 from the GUI.

## Quick Start

### 1. Start the 4 ComfyUI workers

```bash
./scripts/launch-workers.sh
```

Verify all workers respond:
```bash
for port in 8181 8182 8183 8184; do
    curl -s -o /dev/null -w "Port $port: %{http_code}\n" http://localhost:$port/
done
```

### 2. Start the Unified GUI

```bash
./scripts/unified-gui/launch-unified.sh
```

The GUI is now at `http://localhost:8180/`.

### 3. Submit a job (human)

Open `http://localhost:8180/` in a browser, enter a prompt, and click Generate.

### 4. Submit a job (agent)

```bash
curl -X POST http://localhost:8180/api/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cinematic shot of a futuristic city skyline at sunset",
    "variant": "pruned_int8_convrot",
    "steps": 5,
    "width": 1344,
    "height": 768,
    "frames": 124,
    "fps": 24
  }'
```

Response:
```json
{"job_id": "550e8400-e29b-41d4-a716-446655440000", "status": "submitted"}
```

### 5. Check status

```bash
curl http://localhost:8180/api/jobs/<job_id>
```

### 6. Download result

```bash
curl http://localhost:8180/api/jobs/<job_id>/download -o output.mp4
```

## Frame Splitting

For a 124-frame video across 4 GPUs, the split is:

| GPU | Port | Frames | Chunk Size |
|-----|------|--------|------------|
| 0   | 8181 | 0–30   | 31 frames |
| 1   | 8182 | 31–61  | 31 frames |
| 2   | 8183 | 62–92  | 31 frames |
| 3   | 8184 | 93–124 | 31 frames |

(Exact split depends on total frame count; remainder frames go to earlier GPUs.)

## File Layout

```
scripts/
├── launch-workers.sh          # Start 4 ComfyUI workers
└── unified-gui/
    ├── app.py                 # Flask app: GUI + orchestrator
    ├── stitcher.py            # Stitch PNG chunks → MP4
    ├── launch-unified.sh      # Start the unified GUI server
    └── templates/
        └── index.html         # Unified web form
```

## Notes

- Do NOT set `CUDA_VISIBLE_DEVICES` on this host; workers use `--cuda-device`.
- Each worker loads its own copy of the model (~41 GB VRAM per GPU).
- Total throughput: ~4× faster than single-GPU for the same video.
- Final output is a single MP4 with all frames in order.
