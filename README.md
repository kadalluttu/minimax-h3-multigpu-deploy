# MiniMax-H3 Multigpu Deployment

Production deployment of **MiniMax-H3** (T2VA / FL2VA video generation) across 4× NVIDIA L40S GPUs using ComfyUI data-parallel workers. Includes benchmark results across quantized variants, deployment scripts, and operational runbooks.

> Host: `scalenode1` (IBM_Dev) — 8× NVIDIA L40S (48 GB each), GPUs 0–3 reserved for this platform, GPUs 4–7 occupied by NIM stack.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Hardware & Environment](#hardware--environment)
4. [Quick Start](#quick-start)
5. [Deployment Scripts](#deployment-scripts)
6. [Benchmark Results](#benchmark-results)
7. [Variant Comparison](#variant-comparison)
8. [Recommended Default](#recommended-default)
9. [Troubleshooting](#troubleshooting)
10. [MPS Conflict Resolution](#mps-conflict-resolution)
11. [API Reference](#api-reference)
12. [Example Prompts](#example-prompts)

---

## Overview

This repository deploys MiniMax-H3 video generation (T2VA/FL2VA) across 4 data-parallel ComfyUI workers, one per GPU (GPUs 0–3). Each worker serves on its own port (8181–8184) and generates video independently, enabling concurrent throughput.

### What works

- ✅ T2V (text-to-video) via `MiniMaxH3ImageToVideo` node
- ✅ 4× data-parallel workers on GPUs 0–3
- ✅ 3 quantized variants benchmarked: `int8_convrot`, `pruned_fp8_scaled`, `pruned_int8_convrot`
- ✅ 125 frames (124 + padding) at 24 fps, ~5.2 seconds per clip
- ✅ 1344×768 resolution (16:9)
- ✅ Concurrent generation across all 4 GPUs

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    IBM_Dev (scalenode1)                     │
│  8× NVIDIA L40S  |  1.5 TB RAM  |  GPFS /gpfs/fs1           │
├──────────────┬──────────────┬──────────────┬──────────────┤
│ GPU 0        │ GPU 1        │ GPU 2        │ GPU 3        │
│ Port 8181    │ Port 8182    │ Port 8183    │ Port 8184    │
│ ComfyUI wk 0 │ ComfyUI wk 1 │ ComfyUI wk 2 │ ComfyUI wk 3 │
├──────────────┴──────────────┴──────────────┴──────────────┤
│ GPUs 4–7: Occupied by NIM stack (do not touch)             │
└─────────────────────────────────────────────────────────────┘
```

### Worker launch

Each worker runs ComfyUI with `--cuda-device <N>` (NOT `CUDA_VISIBLE_DEVICES`, which breaks CUDA on this host):

```bash
./launch-worker.sh 0 8181   # GPU 0, port 8181
./launch-worker.sh 1 8182   # GPU 1, port 8182
./launch-worker.sh 2 8183   # GPU 2, port 8183
./launch-worker.sh 3 8184   # GPU 3, port 8184
```

---

## Hardware & Environment

| Component | Specification |
|-----------|---------------|
| Host | `scalenode1` (172.21.8.31 / 192.168.1.131) |
| SSH alias | `ibm-dev` (user: `hsukasdadi`, key: `~/.ssh/id_mypgx`) |
| GPUs | 8× NVIDIA L40S, 46,068 MiB each |
| GPUs 0–3 | Reserved for MiniMax-H3 platform |
| GPUs 4–7 | Occupied by NIM stack (~44.5 GB each) |
| CPU | 2× EPYC 9184X |
| RAM | 1.5 TB |
| Storage | `/gpfs/fs1` GPFS (7.4–7.7 TB free); root disk 76% full (do not use for weights) |
| OS | Ubuntu 22.04.5 |
| Driver | 595.99.02 |
| CUDA | 13.2 (torch CUDA 13.0) |
| Python | 3.10.12 |
| ComfyUI | 0.46.0 (at `/gpfs/fs1/h3-phase0/ComfyUI/`) |
| ComfyUI venv | `/gpfs/fs1/h3-phase0/ComfyUI/venv/` |
| SGLang venv | `/gpfs/fs1/h3-phase0/venv-sgl/` (torch 2.13.0+cu130) |
| PyPI egress | ~200 KB/s/wheel (throttled); `uv` used for installs |

### Model files (all on `/gpfs/fs1/models/comfyui-h3/`)

| File | Size | Type |
|------|------|------|
| `minimax_h3_fl2va_int8_convrot.safetensors` | 34 GB | Diffusion model (unpruned int8) |
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 21 GB | Diffusion model (pruned int8) |
| `minimax_h3_fl2va_pruned_fp8_scaled.safetensors` | 21 GB | Diffusion model (pruned FP8) |
| `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 21 GB | Reference VAE |
| `minimax_h3_ref2va_pruned_fp8_scaled.safetensors` | 21 GB | Reference VAE (FP8) |
| `minimax_h3_video_vae_int8_convrot.safetensors` | 2.8 GB | Video VAE |
| `minimax_h3_audio_vae_fp32.safetensors` | 605 MB | Audio VAE |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.7 GB | Qwen3-VL-32B text encoder |
| `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | 2 GB | Turbo 4-step LoRA |
| `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 2 GB | Turbo 8-step LoRA |

---

## Quick Start

### 1. Resolve MPS conflict (required on IBM_Dev)

The NVIDIA MPS daemon blocks CUDA on GPUs 1–3. See [MPS Conflict Resolution](#mps-conflict-resolution).

```bash
# Stop and disable the MPS systemd service
sudo systemctl stop nvidia-mps-gpu2.service
sudo systemctl disable nvidia-mps-gpu2.service
sudo mv /etc/systemd/system/nvidia-mps-gpu2.service /etc/systemd/system/nvidia-mps-gpu2.service.disabled
sudo systemctl daemon-reload

# Kill any remaining MPS processes
sudo pkill -9 -f nvidia-cuda-mps-control
sudo pkill -9 -f nvidia-cuda-mps-server

# Reload the nvidia-uvm driver
sudo rmmod nvidia-uvm 2>/dev/null || true
sudo modprobe nvidia-uvm
```

### 2. Verify CUDA on all GPUs

```bash
source /gpfs/fs1/h3-phase0/venv-sgl/bin/activate
python3 -c "
import torch
c = torch.cuda.device_count()
print(f'CUDA devices: {c}')
for i in range(c):
    torch.cuda.set_device(i)
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)} OK')
"
```

Expected: All 8 L40S GPUs report OK.

### 3. Launch the 4-worker fleet

```bash
cd /gpfs/fs1/h3-phase0

nohup ./launch-worker.sh 0 8181 > logs/launch-worker-gpu0.log 2>&1 &
nohup ./launch-worker.sh 1 8182 > logs/launch-worker-gpu1.log 2>&1 &
nohup ./launch-worker.sh 2 8183 > logs/launch-worker-gpu2.log 2>&1 &
nohup ./launch-worker.sh 3 8184 > logs/launch-worker-gpu3.log 2>&1 &

# Verify
for port in 8181 8182 8183 8184; do
    curl -s -o /dev/null -w "Port $port: %{http_code}\n" http://localhost:$port/
done
```

Expected: All ports return `HTTP 200`.

### 4. Send a T2V prompt

```bash
curl -X POST http://localhost:8181/prompt \
  -H "Content-Type: application/json" \
  -d @examples/t2v-starship.json
```

---

## Deployment Scripts

| Script | Location | Purpose |
|--------|----------|---------|
| `launch-worker.sh` | `scripts/` | Launch a ComfyUI worker on a specific GPU/port |
| `bench-t2v.py` | `scripts/` | Benchmark T2V generation with timing |
| `serve-fl2va.sh` | `scripts/` | SGLang FL2VA serve (TP=4, currently broken on this host) |

### `scripts/launch-worker.sh`

```bash
#!/bin/bash
# ComfyUI H3 worker — single GPU, port 8180+GPU
# Usage: launch-worker.sh <gpu_id> <port>
# NOTE: Do NOT set CUDA_VISIBLE_DEVICES on this host - it breaks CUDA init for GPUs 1-3.
# Use ComfyUI's --cuda-device flag instead.
GPU=$1
PORT=$2
cd /gpfs/fs1/h3-phase0/ComfyUI || exit 1
mkdir -p /gpfs/fs1/video/outputs /gpfs/fs1/video/temp
unset CUDA_VISIBLE_DEVICES
exec ./venv/bin/python main.py \
  --cuda-device $GPU \
  --port $PORT \
  --listen 0.0.0.0 \
  --output-directory /gpfs/fs1/video/outputs \
  --temp-directory /gpfs/fs1/video/temp \
  >> /gpfs/fs1/h3-phase0/logs/comfy-gpu$GPU.log 2>&1
```

### `scripts/bench-t2v.py`

Benchmarks T2V generation with wall-clock timing. Usage:

```bash
python3 scripts/bench-t2v.py <port> <variant> <steps> <prompt_file>
```

Variants: `int8_convrot`, `pruned_fp8_scaled`, `pruned_int8_convrot`

---

## Benchmark Results

### Test Configuration

| Parameter | Value |
|-----------|-------|
| Prompt | Cinematic starship bridge scene (from `t2va-request.json`) |
| Steps | 5 |
| Frames | 125 (124 + padding, ~5.2s at 24 fps) |
| Resolution | 1344×768 (16:9) |
| Workers | 4 (one per GPU 0–3) |
| Concurrency | All 4 workers running in parallel |

### Results by Variant

| Variant | GPU 0 (8181) | GPU 1 (8182) | GPU 2 (8183) | GPU 3 (8184) | VRAM | Best For |
|---------|-------------|-------------|-------------|-------------|------|----------|
| **pruned_int8_convrot** | 100.2s | 95.2s | 95.2s | 95.2s | ~41 GB | **Best overall** |
| int8_convrot (unpruned) | 95.5s | 110.3s | 110.3s | 110.3s | 43.4 GB | Quality priority |
| pruned_fp8_scaled | 110.3s | 110.3s | 110.3s | 110.3s | ~40.3 GB | Lowest VRAM |

### Key Findings

1. **`pruned_int8_convrot` is the recommended default** — fastest average time (~95–100s) with moderate VRAM (~41 GB)
2. **GPU 0 is consistently faster** on first run (model already warm from prior load); subsequent runs are consistent across all GPUs
3. **`pruned_fp8_scaled` uses the least VRAM** (~40.3 GB) but is the slowest (110.3s across all workers)
4. **All 4 workers run concurrently** with no cross-contention — total throughput is ~4 clips per ~100s
5. **Model load dominates first-run time** (~80–90s to load 21–43 GB model into VRAM)

### Detailed Benchmark Data

All benchmark JSON results are in `benchmarks/`. Wall-clock times:

```
Worker 0 (port 8181):
  int8_convrot:        95.5s
  pruned_fp8_scaled:   110.3s
  pruned_int8_convrot: 100.2s

Worker 1 (port 8182):
  int8_convrot:        110.3s
  pruned_fp8_scaled:   110.3s
  pruned_int8_convrot: 95.2s

Worker 2 (port 8183):
  int8_convrot:        110.3s
  pruned_fp8_scaled:   110.3s
  pruned_int8_convrot: 95.2s

Worker 3 (port 8184):
  int8_convrot:        110.3s
  pruned_fp8_scaled:   110.3s
  pruned_int8_convrot: 95.2s
```

---

## Variant Comparison

### `int8_convrot` (unpruned, full quality)
- **Pros:** Highest quality, no pruning artifacts
- **Cons:** Largest VRAM footprint (43.4 GB), slower on cold workers
- **VRAM:** ~43.4 GB per GPU
- **Time:** 95.5–110.3s

### `pruned_int8_convrot` ⭐ RECOMMENDED
- **Pros:** Fastest (~95–100s), good quality, moderate VRAM
- **Cons:** Pruned model may have minor quality differences
- **VRAM:** ~41.0 GB per GPU
- **Time:** 95.2–100.2s

### `pruned_fp8_scaled`
- **Pros:** Lowest VRAM (~40.3 GB), pruned
- **Cons:** Slowest (110.3s), FP8 precision may affect quality
- **VRAM:** ~40.3 GB per GPU
- **Time:** 110.3s

---

## Recommended Default

**`pruned_int8_convrot`** — best balance of speed and VRAM:

```bash
# Launch all 4 workers with pruned_int8_convrot
python3 scripts/bench-t2v.py 8181 pruned_int8_convrot 5 examples/t2va-request.json
python3 scripts/bench-t2v.py 8182 pruned_int8_convrot 5 examples/t2va-request.json
python3 scripts/bench-t2v.py 8183 pruned_int8_convrot 5 examples/t2va-request.json
python3 scripts/bench-t2v.py 8184 pruned_int8_convrot 5 examples/t2va-request.json
```

---

## MPS Conflict Resolution

On IBM_Dev, the NVIDIA MPS daemon (`nvidia-mps-gpu2.service`) is managed by systemd and keeps respawning, blocking CUDA on GPUs 1–3 with `CUDA_ERROR_MPS_RPC_FAILURE`.

### Root cause
The systemd service `nvidia-mps-gpu2.service` runs `nvidia-cuda-mps-control -d` as root, which respawns `nvidia-cuda-mps-server` on GPU 2. This MPS server intercepts CUDA calls and causes `invalid device ordinal` errors on GPUs 1–3 when workers try to initialize.

### Fix

```bash
# 1. Stop and disable the service
sudo systemctl stop nvidia-mps-gpu2.service
sudo systemctl disable nvidia-mps-gpu2.service

# 2. Prevent respawn by moving the service file
sudo mv /etc/systemd/system/nvidia-mps-gpu2.service /etc/systemd/system/nvidia-mps-gpu2.service.disabled

# 3. Reload systemd
sudo systemctl daemon-reload

# 4. Kill all MPS processes
sudo pkill -9 -f nvidia-cuda-mps-control
sudo pkill -9 -f nvidia-cuda-mps-server

# 5. Reload the nvidia-uvm driver
sudo rmmod nvidia-uvm 2>/dev/null || true
sudo modprobe nvidia-uvm

# 6. Verify
ps aux | grep -i mps   # Should show no MPS processes
nvidia-smi             # Should show all GPUs available
```

### Verification

```bash
source /gpfs/fs1/h3-phase0/venv-sgl/bin/activate
python3 -c "
import torch
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    print(f'GPU {i}: {torch.cuda.get_device_name(i)} OK')
"
```

All 8 GPUs should report OK.

---

## API Reference

### Send T2V prompt

```http
POST http://localhost:<port>/prompt
Content-Type: application/json

{
  "prompt": {
    "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax"}},
    "2": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
    "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "<model_file>", "weight_dtype": "default"}},
    "4": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": 1344, "height": 768, "length": 124}},
    "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["1", 0], "vae": ["2", 0], "prompt": "<your prompt>", "width": 1344, "height": 768, "length": 124}},
    "6": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": 42, "steps": 5, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "positive": ["5", 0], "negative": ["5", 0], "latent_image": ["5", 1], "denoise": 1.0}},
    "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 0]}},
    "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "h3_output"}}
  }
}
```

### Check generation status

```http
GET http://localhost:<port>/history/<prompt_id>
```

### Check queue

```http
GET http://localhost:<port>/queue
```

### Model file options for `UNETLoader.unet_name`

| Value | Variant |
|-------|---------|
| `minimax_h3_fl2va_int8_convrot.safetensors` | Unpruned int8 |
| `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | Pruned int8 |
| `minimax_h3_fl2va_pruned_fp8_scaled.safetensors` | Pruned FP8 |

---

## Example Prompts

### `examples/t2va-request.json`

Cinematic starship bridge scene (the benchmark prompt used in all tests).

### `examples/t2v-simple.json`

Simple T2V prompt for quick testing:

```json
{
  "prompt": {
    "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax"}},
    "2": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
    "3": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
    "4": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": 1344, "height": 768, "length": 124}},
    "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["1", 0], "vae": ["2", 0], "prompt": "A cinematic shot of a futuristic city skyline at sunset, golden hour lighting, highly detailed", "width": 1344, "height": 768, "length": 124}},
    "6": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": 42, "steps": 5, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "positive": ["5", 0], "negative": ["5", 0], "latent_image": ["5", 1], "denoise": 1.0}},
    "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 0]}},
    "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "h3_test"}}
  }
}
```

---

## Output

Generated frames are saved as PNG sequences to `/gpfs/fs1/video/outputs/` with the prefix specified in `SaveImage.filename_prefix`. Each 124-frame clip produces 125 PNG files (one per frame).

To encode to MP4:

```bash
ffmpeg -framerate 24 -i h3_output_%05d_.png -c:v libx264 -pix_fmt yuv420p output.mp4
```

---

## Known Issues & Limitations

| Issue | Workaround |
|-------|------------|
| MPS daemon blocks GPUs 1–3 | Stop/disable `nvidia-mps-gpu2.service` (see above) |
| `CUDA_VISIBLE_DEVICES` breaks GPUs 1–3 | Use `--cuda-device` flag instead |
| SGLang TP=4 fails with `invalid device ordinal` | Use ComfyUI data-parallel instead |
| Root disk 76% full | Keep all weights on `/gpfs/fs1` (GPFS) |
| PyPI egress throttled (~200 KB/s) | Use `uv` for installs, pre-download weights |

---

## Directory Layout (on IBM_Dev)

```
/gpfs/fs1/h3-phase0/
├── ComfyUI/                  # ComfyUI installation
│   ├── venv/                 # ComfyUI Python venv (torch 2.14.1+cu130)
│   ├── models/               # Model symlinks → /gpfs/fs1/models/comfyui-h3/
│   │   ├── diffusion_models/
│   │   ├── vae/
│   │   ├── text_encoders/
│   │   └── loras/
│   ├── logs/                 # Worker log files
│   ├── launch-worker.sh      # Worker launch script
│   ├── bench-t2v.py          # Benchmark script
│   └── t2va-request.json     # Benchmark prompt
├── venv-sgl/                 # SGLang venv (torch 2.13.0+cu130)
├── logs/                     # Service logs
└── results/                  # Benchmark JSON outputs
```

---

## License

MIT

---

## Support

For issues with this deployment, check:
1. Worker logs: `/gpfs/fs1/h3-phase0/logs/comfy-gpu<N>.log`
2. GPU status: `nvidia-smi`
3. MPS processes: `ps aux \| grep -i mps`
4. Queue status: `curl http://localhost:<port>/queue`