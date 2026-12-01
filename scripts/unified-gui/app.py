#!/usr/bin/env python3
"""
Unified MiniMax-H3 GUI — single web interface for human creators and agents.

This Flask app presents one form for submitting a video generation job, then
orchestrates the work across 4 ComfyUI workers (GPUs 0-3, ports 8181-8184).
Each worker renders a chunk of frames; the results are stitched into a single MP4.

Usage:
    python3 scripts/unified-gui/app.py

Endpoints:
    GET  /                    — unified web form (human creators)
    POST /api/jobs            — submit a generation job (agents or form)
    GET  /api/jobs/<id>       — job status and result
    GET  /api/jobs            — list all jobs (queue visibility)
    GET  /api/jobs/<id>/download — download the final MP4
    POST /api/upload          — upload reference assets (Ref2VA)
    GET  /api/uploads/<name>  — serve uploaded reference files
    GET  /health              — health check for monitoring
    GET  /api/workers         — health of all 4 ComfyUI workers
"""

import json
import os
import subprocess
import threading
import uuid
import time
import shutil
import hashlib
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory

# ── Path setup ───────────────────────────────────────────────────────────────

import sys
import os as _os

_sys_path = _os.path.dirname(_os.path.abspath(__file__))
if _sys_path not in sys.path:
    sys.path.insert(0, _sys_path)

# ── Configuration ────────────────────────────────────────────────────────────

COMFYUI_DIR = "/gpfs/fs1/h3-phase0/ComfyUI"
OUTPUT_DIR = "/gpfs/fs1/video/outputs"
TEMP_DIR = "/gpfs/fs1/video/temp"
LOG_DIR = "/gpfs/fs1/h3-phase0/logs"
JOBS_DIR = "/gpfs/fs1/video/jobs"
UPLOAD_DIR = "/gpfs/fs1/video/uploads"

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

# API authentication: set H3_GUI_API_KEY to enable X-API-Key auth on mutating API routes
API_KEY = os.environ.get("H3_GUI_API_KEY", "")

# Job TTL in hours (default 24h). Set to 0 to disable automatic cleanup.
JOB_TTL_HOURS = int(os.environ.get("H3_JOB_TTL_HOURS", "24"))

# Webhook callback timeout in seconds
CALLBACK_TIMEOUT = int(os.environ.get("H3_CALLBACK_TIMEOUT", "10"))

# Ensure directories exist
for d in [OUTPUT_DIR, TEMP_DIR, LOG_DIR, JOBS_DIR, UPLOAD_DIR]:
    os.makedirs(d, exist_ok=True)

# ── In-memory job store ──────────────────────────────────────────────────────

jobs = {}  # job_id -> job dict
jobs_lock = threading.Lock()


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def create_job(prompt_text, variant=DEFAULT_VARIANT, steps=DEFAULT_STEPS,
               width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT,
               frames=DEFAULT_FRAMES, fps=DEFAULT_FPS,
               callback_url=None, reference_ids=None):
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
        "callback_url": callback_url,
        "reference_ids": reference_ids or [],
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


# ── Job TTL / cleanup ────────────────────────────────────────────────────────

def cleanup_old_jobs():
    """Remove job records and output files older than JOB_TTL_HOURS.

    Returns the number of jobs removed. Safe to call periodically.
    """
    if JOB_TTL_HOURS <= 0:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(hours=JOB_TTL_HOURS)
    removed = 0
    with jobs_lock:
        expired = [
            jid for jid, job in jobs.items()
            if datetime.fromisoformat(job["created_at"]) < cutoff
        ]
        for jid in expired:
            job = jobs[jid]
            # Remove output MP4 if it exists on disk
            mp4 = job.get("output_mp4")
            if mp4 and os.path.exists(mp4):
                try:
                    os.remove(mp4)
                except OSError:
                    pass
            # Remove reference uploads tied to this job
            for ref_id in job.get("reference_ids", []):
                meta_path = os.path.join(UPLOAD_DIR, f"{ref_id}.meta.json")
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path) as f:
                            meta = json.load(f)
                        saved = os.path.join(UPLOAD_DIR, meta.get("saved_as", ""))
                        if os.path.exists(saved):
                            os.remove(saved)
                        os.remove(meta_path)
                    except (OSError, json.JSONDecodeError, KeyError):
                        pass
            del jobs[jid]
            removed += 1
    return removed


# ── Webhook / callback ───────────────────────────────────────────────────────

def fire_webhook(job):
    """POST a completion notification to the job's callback_url (fire and forget).

    Runs in a background thread so webhook failures never affect the job.
    """
    callback_url = job.get("callback_url")
    if not callback_url:
        return

    payload = {
        "job_id": job["id"],
        "status": job["status"],
        "prompt": job["prompt"],
        "output_mp4": job.get("output_mp4"),
        "error": job.get("error"),
        "updated_at": job.get("updated_at"),
    }

    def _post():
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                callback_url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=CALLBACK_TIMEOUT) as resp:
                resp.read()
        except Exception:
            # Fire and forget — never let webhook failures affect the job result
            pass

    threading.Thread(target=_post, daemon=True).start()


# ── Worker communication ─────────────────────────────────────────────────────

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
    """Check if a ComfyUI worker is reachable (HTTP status, not JSON parsing)."""
    w = WORKERS.get(gpu_id)
    if not w:
        return False
    try:
        req = urllib.request.Request(f"{w['url']}/", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status == 200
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
                    if hist and winfo["prompt_id"] in hist:
                        entry = hist[winfo["prompt_id"]]
                        outputs = entry.get("outputs", {})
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

            time.sleep(3)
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

        # Fire webhook on completion (done or failed)
        fire_webhook(get_job(job_id))

    except Exception as e:
        update_job(job_id, status="failed", error=str(e), updated_at=now_iso())
        fire_webhook(get_job(job_id))


# ── Flask app ────────────────────────────────────────────────────────────────

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.before_request
def require_api_key():
    """Require X-API-Key header on mutating API routes when H3_GUI_API_KEY is set.

    Exempt: the web form, /health, /api/workers, GET /api/jobs (list),
    and GET /api/uploads/<filename> (serving reference files).
    """
    if not API_KEY:
        return  # auth disabled when no key configured
    path = request.path
    if not path.startswith("/api/"):
        return
    # Exempt read-only health/list/serve endpoints
    if request.method == "GET" and path in ("/api/workers", "/api/jobs"):
        return
    if path.startswith("/api/uploads/"):
        return
    key = request.headers.get("X-API-Key", "")
    if not key or key != API_KEY:
        return jsonify({"error": "unauthorized"}), 401


@app.route("/")
def index():
    """Unified web form for human creators."""
    return render_template("index.html", workers=WORKERS)


@app.route("/health")
def api_health():
    """Simple health check for monitoring. Runs TTL cleanup on each call."""
    cleanup_old_jobs()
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


def _safe_filename(name):
    """Make a filename safe for storage."""
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in name)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Upload a reference asset (image/video/audio) for Ref2VA.

    Accepts multipart/form-data with a ``file`` field. Returns a
    ``reference_id`` and serve ``url`` that can be passed to
    ``POST /api/jobs`` via the ``reference_ids`` field.
    """
    if "file" not in request.files:
        return jsonify({"error": "no file part"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "no selected file"}), 400

    reference_id = str(uuid.uuid4())
    original_name = file.filename
    safe_name = f"{reference_id}_{_safe_filename(original_name)}"
    save_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(save_path)

    # Sidecar metadata for cleanup and reference
    meta = {
        "reference_id": reference_id,
        "original_filename": original_name,
        "saved_as": safe_name,
        "size": os.path.getsize(save_path),
        "uploaded_at": now_iso(),
    }
    meta_path = save_path + ".meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return jsonify({
        "reference_id": reference_id,
        "filename": safe_name,
        "original_filename": original_name,
        "url": f"/api/uploads/{safe_name}",
        "path": save_path,
        "size": meta["size"],
    })


@app.route("/api/uploads/<filename>")
def api_uploaded_file(filename):
    """Serve an uploaded reference file."""
    return send_from_directory(UPLOAD_DIR, filename, as_attachment=False)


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

    callback_url = data.get("callback_url", "") or None
    reference_ids = data.get("reference_ids", [])
    if isinstance(reference_ids, str):
        reference_ids = [reference_ids]

    job_id = create_job(
        prompt_text=prompt_text,
        variant=data.get("variant", DEFAULT_VARIANT),
        steps=int(data.get("steps", DEFAULT_STEPS)),
        width=int(data.get("width", DEFAULT_WIDTH)),
        height=int(data.get("height", DEFAULT_HEIGHT)),
        frames=int(data.get("frames", DEFAULT_FRAMES)),
        fps=int(data.get("fps", DEFAULT_FPS)),
        callback_url=callback_url,
        reference_ids=reference_ids,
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
