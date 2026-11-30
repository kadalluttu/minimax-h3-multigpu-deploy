#!/usr/bin/env python3
"""
Stitch frame chunks from 4 GPU workers into a single MP4 video.

Each worker renders a contiguous chunk of frames as PNG sequences.
This module collects those chunks, orders them by frame number, and
encodes them into a single MP4 using ffmpeg.

Usage:
    from stitcher import stitch_chunks
    mp4_path = stitch_chunks(job_dict)
"""

import os
import subprocess
from pathlib import Path

OUTPUT_DIR = "/gpfs/fs1/video/outputs"
TEMP_DIR = "/gpfs/fs1/video/temp"
DEFAULT_FPS = 24


def _collect_png_files(gpu_output_files, output_dir=OUTPUT_DIR):
    """
    Given a list of output file descriptors from ComfyUI history,
    return the full local paths to the PNG files, sorted by frame index.

    ComfyUI SaveImage output entries look like:
        {"filename": "h3_abc123_gpu0_0001_.png", "subfolder": "", "type": "output"}
    """
    png_paths = []
    for file_info in gpu_output_files:
        filename = file_info.get("filename", "")
        subfolder = file_info.get("subfolder", "")
        ftype = file_info.get("type", "output")

        # ComfyUI saves to output_dir by default
        search_dir = os.path.join(output_dir, subfolder) if subfolder else output_dir

        # Walk the output dir to find matching files
        for root, _dirs, files in os.walk(search_dir):
            for fname in files:
                if fname == filename and fname.endswith(".png"):
                    png_paths.append(os.path.join(root, fname))

    # Sort by filename (which includes frame number)
    png_paths.sort(key=lambda p: os.path.basename(p))
    return png_paths


def stitch_chunks(job, fps=None, output_dir=OUTPUT_DIR, temp_dir=TEMP_DIR):
    """
    Stitch all worker output chunks into a single MP4.

    Args:
        job: job dict with 'workers' field containing per-GPU output files
        fps: frames per second (default from job or 24)
        output_dir: directory for final MP4
        temp_dir: directory for intermediate file list

    Returns:
        Absolute path to the final MP4 file.
    """
    if fps is None:
        fps = job.get("fps", DEFAULT_FPS)

    job_id = job["id"]
    workers = job.get("workers", {})

    # Collect all PNG paths from all workers, preserving chunk order
    all_png_paths = []
    for gpu_id in sorted(workers.keys(), key=int):
        winfo = workers[gpu_id]
        output_files = winfo.get("output_files", [])
        gpu_paths = _collect_png_files(output_files, output_dir)
        all_png_paths.extend(gpu_paths)

    if not all_png_paths:
        raise RuntimeError("No PNG output files found to stitch")

    # Create a file list for ffmpeg concat demuxer
    # We need to copy/rename files to a temp dir with sequential names
    # because ffmpeg concat needs files listed in order
    concat_dir = os.path.join(temp_dir, f"concat_{job_id[:8]}")
    os.makedirs(concat_dir, exist_ok=True)

    list_file = os.path.join(concat_dir, "inputs.txt")
    with open(list_file, "w") as f:
        for idx, png_path in enumerate(all_png_paths):
            # Use absolute path; ffmpeg concat demuxer needs 'file' directives
            f.write(f"file '{png_path}'\n")

    # Output MP4 path
    mp4_filename = f"h3_{job_id[:8]}_unified.mp4"
    mp4_path = os.path.join(output_dir, mp4_filename)

    # Encode with ffmpeg
    cmd = [
        "ffmpeg",
        "-y",  # overwrite
        "-f", "concat",
        "-safe", "0",
        "-i", list_file,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        mp4_path,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed: {result.stderr}"
        )

    return mp4_path


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 stitcher.py <job_json_file>")
        sys.exit(1)

    with open(sys.argv[1]) as f:
        job = json.load(f)

    mp4_path = stitch_chunks(job)
    print(f"Stitched video: {mp4_path}")
