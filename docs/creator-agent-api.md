# MiniMax-H3 Unified GUI — Creator Agent API Guide

Everything an agent needs to generate videos on IBM_Dev (`scalenode1`).

## Service

- **Base URL:** `http://172.21.8.31:8180` (from IBM_Dev itself: `http://localhost:8180`)
- **Web form (humans):** `GET /`
- **Stack:** Flask orchestrator (port 8180) → 4 ComfyUI workers (GPUs 0–3, ports 8181–8184) → stitched MP4
- **Model:** MiniMax-H3 FL2VA, text-to-video (T2V)
- **Auth:** currently **disabled** (no `H3_GUI_API_KEY` set on the server). If enabled later, mutating routes require header `X-API-Key: <key>`. `GET /health`, `GET /api/jobs`, `GET /api/workers`, and `/api/uploads/*` are always exempt.

## Job lifecycle

`submitted` → `rendering` → `stitching` → `done` (or `failed`)

- 124 frames (default): ~30–60 s end-to-end
- 720 frames (30 s @ 24 fps): ~3.5 min
- Poll every 3–5 s.

## Endpoints

### 1. Health — `GET /health`

```bash
curl http://172.21.8.31:8180/health
```

```json
{"status":"healthy","gui":"ok","workers":{"0":{"port":8181,"healthy":true},"1":{"port":8182,"healthy":true},"2":{"port":8183,"healthy":true},"3":{"port":8184,"healthy":true}},"jobs":2,"status_counts":{"done":2}}
```

Check this first. `status: "healthy"` means GUI + all 4 workers are up. (This endpoint also runs job TTL cleanup.)

### 2. Worker health — `GET /api/workers`

```json
{"0":{"port":8181,"healthy":true},"1":{"port":8182,"healthy":true},"2":{"port":8183,"healthy":true},"3":{"port":8184,"healthy":true}}
```

### 3. Submit a job — `POST /api/jobs`

JSON body (all fields optional except `prompt`):

| Field | Type | Default | Notes |
|---|---|---|---|
| `prompt` | string | **required** | Text description of the video |
| `variant` | string | `pruned_int8_convrot` | One of: `pruned_int8_convrot` (fastest, ~41 GB/GPU), `int8_convrot`, `pruned_fp8_scaled` |
| `steps` | int | `5` | Diffusion steps |
| `width` | int | `1344` | Output width |
| `height` | int | `768` | Output height |
| `frames` | int | `124` | **Total** frames; auto-split across 4 GPUs |
| `fps` | int | `24` | Output FPS |
| `callback_url` | string | — | Webhook URL, POSTed on done/failed |
| `reference_ids` | list | `[]` | IDs from `/api/upload` (stored; not yet wired into T2V render) |

```bash
curl -X POST http://172.21.8.31:8180/api/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cinematic shot of a red fox running through snow at dawn",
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
{
  "job_id": "05aa40b8-3f2f-4e6d-aa08-a06d5adbeb81",
  "status": "submitted",
  "status_url": "/api/jobs/05aa40b8-3f2f-4e6d-aa08-a06d5adbeb81",
  "download_url": "/api/jobs/05aa40b8-3f2f-4e6d-aa08-a06d5adbeb81/download"
}
```

### 4. Poll job status — `GET /api/jobs/<job_id>`

```bash
curl http://172.21.8.31:8180/api/jobs/<job_id>
```

Returns the full job record: `status`, `prompt`, `variant`, `steps`, `width`, `height`, `frames`, `fps`, `created_at`, `updated_at`, `workers` (per-GPU `prompt_id`, frame range, status), `output_mp4` (absolute path on IBM_Dev), `error`.

- `404` → unknown/expired job id
- `status: "done"` → `output_mp4` is set, ready to download
- `status: "failed"` → check `error` field

### 5. Download the MP4 — `GET /api/jobs/<job_id>/download`

```bash
curl -OJ http://172.21.8.31:8180/api/jobs/<job_id>/download
```

Binary MP4 (h264, requested WxH, requested fps). Returns `400 {"error":"job not complete"}` if status isn't `done`.

### 6. List jobs — `GET /api/jobs`

Newest first. Fields: `id`, `status`, `prompt`, `variant`, `frames`, `created_at`, `updated_at`, `output_mp4`, `error`.

### 7. Upload a reference asset — `POST /api/upload`

Multipart form-data, field name `file` (image/video/audio for Ref2VA):

```bash
curl -X POST http://172.21.8.31:8180/api/upload -F "file=@reference.png"
```

```json
{
  "reference_id": "54929957-27fb-4607-9314-9cc9d6a70aad",
  "filename": "54929957-..._reference.png",
  "original_filename": "reference.png",
  "url": "/api/uploads/54929957-..._reference.png",
  "path": "/gpfs/fs1/video/uploads/...",
  "size": 12345
}
```

Pass `reference_id` values to `POST /api/jobs` via `reference_ids`. Fetch files back at `GET /api/uploads/<filename>`.

> **Note:** uploads are accepted, stored, and TTL-cleaned, but the current T2V workflow does not yet consume them in rendering. I2V/R2V wiring is a TODO.

### 8. Webhook callback

If `callback_url` was set at submission, the server POSTs this JSON on `done` or `failed` (fire-and-forget, 10 s timeout, failures never affect the job):

```json
{"job_id":"...","status":"done","prompt":"...","output_mp4":"/gpfs/fs1/video/outputs/h3_..._unified.mp4","error":null,"updated_at":"..."}
```

## Complete agent workflow (Python)

```python
import time, requests

BASE = "http://172.21.8.31:8180"

# 1. Verify service
health = requests.get(f"{BASE}/health", timeout=10).json()
assert health["status"] == "healthy", health

# 2. Submit
r = requests.post(f"{BASE}/api/jobs", json={
    "prompt": "A cinematic shot of a red fox running through snow at dawn",
    "frames": 124,   # ~30-60s render; 720 frames ≈ 3.5 min
}, timeout=30).json()
job_id = r["job_id"]

# 3. Poll
while True:
    job = requests.get(f"{BASE}/api/jobs/{job_id}", timeout=10).json()
    if job["status"] in ("done", "failed"):
        break
    time.sleep(5)

if job["status"] == "failed":
    raise RuntimeError(job["error"])

# 4. Download
with open("output.mp4", "wb") as f:
    f.write(requests.get(f"{BASE}/api/jobs/{job_id}/download", timeout=60).content)
```

## Rules & gotchas

1. **Job TTL:** jobs, output MP4s, and reference uploads are auto-deleted after **24 h** (cleanup runs on each `/health` call). Download results promptly.
2. **GPU allocation:** GPUs 0–3 belong to this platform. **GPUs 4–7 run the NIM stack — do not touch.**
3. **Never set `CUDA_VISIBLE_DEVICES` on IBM_Dev** — it breaks CUDA init for GPUs 1–3. Workers use ComfyUI's `--cuda-device` flag instead.
4. **Job store is in-memory** — restarting the GUI process wipes job records (output MP4s on `/gpfs/fs1/video/outputs/` survive). If `/health` fails or port 8180 is dead, the GUI needs a restart (see `launch-unified.sh` / logs at `~/minimax-h3-multigpu-deploy/logs/unified-gui.log`).
5. **Seed is fixed at 42** (deterministic per prompt currently).
6. **One job at a time recommended** — 4 workers are fully consumed by a single job; concurrent jobs will queue on workers.
7. **Weights live on `/gpfs/fs1`** — outputs also land there (`/gpfs/fs1/video/outputs/`), not on root disk.

## Verified live (2026-12-01)

- `GET /health` → healthy, 4/4 workers
- `POST /api/jobs` → 2 test jobs completed (`05aa40b8…`, `c568a6d6…`), MP4s produced
- `POST /api/upload` → returns `reference_id` + `url`
- `GET /api/jobs/<id>`, `GET /api/jobs/<id>/download`, `GET /api/jobs`, `GET /api/workers` → all 200
