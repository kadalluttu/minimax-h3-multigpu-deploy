#!/usr/bin/env python3
"""
Unified MiniMax-H3 GUI — single web interface for human creators and agents.

This Flask app presents one form for submitting a video generation job, then
orchestrates the work across 4 ComfyUI workers (GPUs 0-3, ports 8181-8184).
Each worker renders a chunk of frames; the results are stitched into a single MP4.

Usage:
    python3 scripts/unified-gui/app.py

Endpoints:
    GET  /              — unified web form (human creators)
    POST /api/jobs      — submit a generation job (agents or form)
    GET  /api/jobs/<id> — job status and result
    GET  /api/workers   — health of all 4 ComfyUI workers
"""

import json
import os
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

# ── Configuration ────────────────────────────────────────────────────────────

import sys
import os as _os

# Ensure the unified-gui package directory is on the path for stitcher import
_sys_path = _os.path.dirname(_os.path.abspath(__file__))
if _sys_path not in sys.path:
    sys.path.insert(0, _sys_path)

COMFYUI_DIR = "/gpfs/fs1/h3-phase0/ComfyUI"
OUTPUT_DIR = "/gpfs/fs1/video/outputs"
TEMP_DIR = "/gpfs/fs1/video/temp"
LOG_DIR = "/gpfs/fs1/h3-phase0/logs"
JOBS_DIR = "/gpfs/fs1/video/jobs"

# 4 ComfyUI workers: GPU id -> (port, base URL)
WORKERS = {
    0: {"port": 8181, "url": "http://localhost:8181"},
    1: {"port": 8182, "url": "http://localhost:8182"},
    2: {"port": 8183, "url": "http://localhost:8183"},
    3: {"port": 8184, "url": "http://localhost:8184"},
}

DEFAULT_VARIANT = "pruned_int8_convrot"
DEFAULT_STEPS = 5
DEFAULT_WIDTH = 1344
DEFAULT_HEIGHT = 768
DEFAULT_FRAMES = 124
DEFAULT_FPS = 24

# Ensure directories exist
for d in [OUTPUT_DIR, TEMP_DIR, LOG_DIR, JOBS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── In-memory job store ──────────────────────────────────────────────────────

jobs = {}  # job_id -> job dict
jobs_lock = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def create_job(prompt_text, variant=DEFAULT_VARIANT, steps=DEFAULT_STEPS,
               width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
               frames=DEFAULT_FRAMES, fps=DEFAULT_FPS):
    """Create a new job entry and return its id."""
    job_id = str(uuid.uuid4())
    job = {
        "id": job_id,
        "status": "submitted",  # submitted -> rendering -> stitching -> done / failed
        "prompt": prompt_text,
        "variant": variant,
        "steps": steps,
        "width": width,
        "height": height,
        "frames": frames,
        "fps": fps,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "workers": {},  # gpu_id -> worker job info
        "output_mp4": None,
        "error": None,
    }
    with jobs_lock:
        jobs[job_id] = job
    return job_id


def get_job(job_id):
    with jobs_lock:
        return jobs.get(job_id)


def update_job(job_id, **fields):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(fields)
            jobs[job_id]["updated_at"] = now_iso()


# ── Workflow building ────────────────────────────────────────────────────────

VARIANT_MODEL_MAP = {
    "pruned_int8_convrot": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "int8_convrot": "minimax_h3_fl2va_int8_convrot.safetensors",
    "pruned_fp8_scaled": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
}


def build_workflow(prompt_text, variant, steps, width, height, frames,
                   filename_prefix, seed=42):
    """Build a ComfyUI prompt JSON for MiniMax-H3 T2V generation."""
    model_file = VARIANT_MODEL_MAP.get(variant, VARIANT_MODEL_MAP[DEFAULT_VARIANT])

    workflow = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "type": "minimax",
            },
        },
        "2": {
            "class_type": "VAELoader",
            "inputs": {
                "vae_name": "minimax_h3_video_vae_int8_convrot.safetensors",
            },
        },
        "3": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": model_file,
                "weight_dtype": "default",
            },
        },
        "4": {
            "class_type": "EmptyMiniMaxH3LatentAV",
            "inputs": {
                "width": width,
                "height": height,
                "length": frames,
            },
        },
        "5": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["1", 0],
                "vae": ["2", 0],
                "prompt": prompt_text,
                "width": width,
                "height": height,
                "length": frames,
            },
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["3", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "positive": ["5", 0],
                "negative": ["5", 0],
                "latent_image": ["4", 0],
                "denoise": 1.0,
            },
        },
        "7": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["6", 0],
                "vae": ["2", 0],
            },
        },
        "8": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["7", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }
    return workflow


def split_frames(total_frames, num_workers=4):
    """Split total frame count into contiguous chunks for each worker.

    Returns list of (start_frame, end_frame) tuples, 0-indexed, end exclusive.
    """
    chunk = total_frames // num_workers
    remainder = total_frames % num_workers
    chunks = []
    start = 0
    for i in range(num_workers):
        size = chunk + (1 if i < remainder else 0)
        chunks.append((start, start + size))
        start += size
    return chunks


# ── Worker communication ─────────────────────────────────────────────────────

import urllib.request
import urllib.error


def http_post(url, data, timeout=30):
    """POST JSON to a URL, return parsed JSON response."""
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get(url, timeout=30):
    """GET a URL, return parsed JSON response."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_worker_health(gpu_id):
    """Check if a ComfyUI worker is reachable."""
    w = WORKERS.get(gpu_id)
    if not w:
        return False
    try:
        http_get(f"{w['url']}/", timeout=5)
        return True
    except Exception:
        return False


def submit_to_worker(gpu_id, workflow, filename_prefix):
    """Submit a workflow to a specific ComfyUI worker. Returns prompt_id."""
    w = WORKERS[gpu_id]
    resp = http_post(f"{w['url']}/prompt", {"prompt": workflow})
    return resp.get("prompt_id")


def get_worker_history(gpu_id, prompt_id):
    """Get generation history from a worker."""
    w = WORKERS[gpu_id]
    return http_get(f"{w['url']}/history/{prompt_id}")


# ── Job orchestration ────────────────────────────────────────────────────────

def run_job(job_id):
    """Background thread: submit job to all 4 workers, poll, stitch, done."""
    job = get_job(job_id)
    if not job:
        return

    try:
        update_job(job_id, status="rendering")

        # Split frames across 4 workers
        chunks = split_frames(job["frames"], num_workers=4)

        # Submit to each worker
        for gpu_id in range(4):
            start_frame, end_frame = chunks[gpu_id]
            chunk_frames = end_frame - start_frame
            prefix = f"h3_{job_id[:8]}_gpu{gpu_id}"

            workflow = build_workflow(
                prompt_text=job["prompt"],
                variant=job["variant"],
                steps=job["steps"],
                width=job["width"],
                height=job["height"],
                frames=chunk_frames,  # each worker renders its chunk length
                filename_prefix=prefix,
                seed=42,
            )

            prompt_id = submit_to_worker(gpu_id, workflow, prefix)

            with jobs_lock:
                jobs[job_id]["workers"][str(gpu_id)] = {
                    "prompt_id": prompt_id,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "frame_count": chunk_frames,
                    "status": "submitted",
                    "output_files": [],
                }
            update_job(job_id, updated_at=now_iso())

        # Poll until all workers complete
        while True:
            all_done = True
            for gpu_id in range(4):
                winfo = job["workers"].get(str(gpu_id))
                if not winfo:
                    continue
                if winfo["status"] in ("done", "failed"):
                    continue
                all_done = False
                try:
                    hist = get_worker_history(gpu_id, winfo["prompt_id"])
                    # ComfyUI history is keyed by prompt_id
                    if hist and winfo["prompt_id"] in hist:
                        entry = hist[winfo["prompt_id"]]
                        outputs = entry.get("outputs", {})
                        # Collect output images
                        images = []
                        for node_id, node_output in outputs.items():
                            if "images" in node_output:
                                for img in node_output["images"]:
                                    images.append(img)
                        with jobs_lock:
                            jobs[job_id]["workers"][str(gpu_id)][
                                "output_files"
                            ] = images
                            jobs[job_id]["workers"][str(gpu_id)][
                                "status"
                            ] = "done"
                except Exception:
                    # Still rendering
                    pass

            if all_done:
                break

            # Sleep briefly before next poll
            import time
            time.sleep(3)
            # Reload job to get latest state
            job = get_job(job_id)

        update_job(job_id, status="stitching")

        # Stitch all chunks into a single MP4
        from stitcher import stitch_chunks
        mp4_path = stitch_chunks(job)

        update_job(
            job_id,
            status="done",
            output_mp4=mp4_path,
            updated_at=now_iso(),
        )

    except Exception as e:
        update_job(job_id, status="failed", error=str(e), updated_at=now_iso())


# ── Flask app ────────────────────────────────────────────────────────────────

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    """Unified web form for human creators."""
    return render_template("index.html", workers=WORKERS)


@app.route("/api/workers")
def api_workers():
    """Health check for all 4 ComfyUI workers."""
    health = {}
    for gpu_id, w in WORKERS.items():
        health[gpu_id] = {
            "port": w["port"],
            "healthy": check_worker_health(gpu_id),
        }
    return jsonify(health)


@app.route("/health")
def api_health():
    """Simple health check for monitoring."""
    worker_health = {}
    all_healthy = True
    for gpu_id, w in WORKERS.items():
        healthy = check_worker_health(gpu_id)
        worker_health[gpu_id] = {"port": w["port"], "healthy": healthy}
        if not healthy:
            all_healthy = False
    with jobs_lock:
        job_count = len(jobs)
        status_counts = {}
        for job in jobs.values():
            status_counts[job["status"]] = status_counts.get(job["status"], 0) + 1
    return jsonify({
        "status": "healthy" if all_healthy else "degraded",
        "gui": "ok",
        "workers": worker_health,
        "jobs": job_count,
        "status_counts": status_counts,
    })


@app.route("/api/jobs", methods=["POST"])
def api_create_job():
    """Submit a new generation job. Accepts JSON or form data."""
@app.route("/api/jobs", methods=["GET"])
def api_list_jobs():
    """List all jobs (queue visibility for human and agent)."""
    with jobs_lock:
        job_list = []
        for jid, job in jobs.items():
            job_list.append({
                "id": job["id"],
                "status": job["status"],
                "prompt": job["prompt"],
                "variant": job["variant"],
                "frames": job["frames"],
                "created_at": job["created_at"],
                "updated_at": job["updated_at"],
                "output_mp4": job["output_mp4"],
                "error": job["error"],
            })
    # Sort newest first
    job_list.sort(key=lambda j: j["created_at"], reverse=True)
    return jsonify({"jobs": job_list, "count": len(job_list)})


@app.route("/api/jobs", methods=["POST"])
def api_create_job():
    """Submit a new generation job. Accepts JSON or form data."""
    if request.is_json:
        data = request.get_json()
    else:
        data = request.form.to_dict()

    prompt_text = data.get("prompt", "")
    if not prompt_text:
        return jsonify({"error": "prompt is required"}), 400

    job_id = create_job(
        prompt_text=prompt_text,
        variant=data.get("variant", DEFAULT_VARIANT),
        steps=int(data.get("steps", DEFAULT_STEPS)),
        width=int(data.get("width", DEFAULT_WIDTH)),
        height=int(data.get("height", DEFAULT_HEIGHT)),
        frames=int(data.get("frames", DEFAULT_FRAMES)),
        fps=int(data.get("fps", DEFAULT_FPS)),
    )

    # Start orchestration in background thread
    t = threading.Thread(target=run_job, args=(job_id,), daemon=True)
    t.start()

    return jsonify({
        "job_id": job_id,
        "status": "submitted",
        "status_url": f"/api/jobs/{job_id}",
        "download_url": f"/api/jobs/{job_id}/download",
    })


@app.route("/api/jobs/<job_id>")
def api_get_job(job_id):
    """Get job status and results."""
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    return jsonify(job)


@app.route("/api/jobs/<job_id>/download")
def api_download(job_id):
    """Download the final MP4 for a completed job."""
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    if job["status"] != "done" or not job["output_mp4"]:
        return jsonify({"error": "job not complete"}), 400
    mp4_path = job["output_mp4"]
    directory = os.path.dirname(mp4_path)
    filename = os.path.basename(mp4_path)
    return send_from_directory(directory, filename, as_attachment=True)


if __name__ == "__main__":
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    app.run(host="0.0.0.0", port=8180, debug=False, threaded=True)
