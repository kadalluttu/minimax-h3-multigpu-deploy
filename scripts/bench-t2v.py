#!/usr/bin/env python3
"""
Phase 0 T2V benchmark for MiniMax-H3 on ComfyUI workers.

Benchmarks text-to-video generation with wall-clock timing across
quantized variants and multiple GPUs.

Usage:
    python3 scripts/bench-t2v.py <port> <variant> <steps> <prompt_file>

Variants:
    int8_convrot        - Unpruned int8 diffusion model (full quality)
    pruned_int8_convrot - Pruned int8 diffusion model (RECOMMENDED default)
    pruned_fp8_scaled   - Pruned FP8 scaled diffusion model (lowest VRAM)

Example:
    python3 scripts/bench-t2v.py 8181 pruned_int8_convrot 5 examples/t2va-request.json
"""

import json
import sys
import time
import os
import glob
import subprocess
import argparse

VARIANT_MAP = {
    "int8_convrot": "minimax_h3_fl2va_int8_convrot.safetensors",
    "pruned_int8_convrot": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "pruned_fp8_scaled": "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
}

DEFAULT_PROMPT_FILE = "examples/t2va-request.json"
DEFAULT_OUTPUT_DIR = "/gpfs/fs1/video/outputs"
DEFAULT_RESULTS_DIR = "benchmarks"


def build_workflow(port, model_file, prompt, steps, width, height, length, filename_prefix):
    """Build a ComfyUI prompt workflow for T2V generation."""
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
        "3": {"class_type": "UNETLoader", "inputs": {"unet_name": model_file, "weight_dtype": "default"}},
        "4": {"class_type": "EmptyMiniMaxH3LatentAV", "inputs": {"width": width, "height": height, "length": length}},
        "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["1", 0], "vae": ["2", 0], "prompt": prompt, "width": width, "height": height, "length": length}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["3", 0], "seed": 42, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "normal", "positive": ["5", 0], "negative": ["5", 0], "latent_image": ["5", 1], "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": filename_prefix}},
    }


def run_benchmark(port, variant, steps, prompt_file, output_dir, results_dir, width=1344, height=768, length=124):
    """Run a single T2V benchmark on a ComfyUI worker."""
    model_file = VARIANT_MAP.get(variant)
    if not model_file:
        print(f"ERROR: Unknown variant: {variant}")
        print(f"Available variants: {', '.join(VARIANT_MAP.keys())}")
        sys.exit(1)

    os.makedirs(results_dir, exist_ok=True)

    # Load prompt
    with open(prompt_file) as f:
        req = json.load(f)
    prompt = req.get("prompt", "")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    result_file = os.path.join(results_dir, f"bench-{port}-{variant}-{timestamp}.json")

    print("=" * 60)
    print("T2V Benchmark")
    print("=" * 60)
    print(f"  Worker port:     {port}")
    print(f"  Model variant:   {variant} ({model_file})")
    print(f"  Steps:           {steps}")
    print(f"  Resolution:      {width}x{height}")
    print(f"  Frames:          {length} (~{length/24:.1f}s at 24fps)")
    print(f"  Prompt file:     {prompt_file}")
    print(f"  Result file:     {result_file}")
    print("=" * 60)

    # Build workflow
    filename_prefix = f"h3_bench_{port}_{variant}"
    workflow = build_workflow(port, model_file, prompt, steps, width, height, length, filename_prefix)

    # Send prompt to worker
    resp = subprocess.run(
        ["curl", "-s", "-X", "POST", f"http://localhost:{port}/prompt",
         "-H", "Content-Type: application/json",
         "-d", json.dumps({"prompt": workflow})],
        capture_output=True, text=True
    )

    try:
        resp_json = json.loads(resp.stdout)
        prompt_id = resp_json.get("prompt_id", "")
    except Exception:
        print(f"ERROR: Failed to send prompt. Response: {resp.stdout}")
        sys.exit(1)

    if not prompt_id:
        print(f"ERROR: No prompt ID. Response: {resp.stdout}")
        sys.exit(1)

    print(f"  Prompt ID: {prompt_id}")
    print("")

    T0 = time.time()

    # Poll for completion
    while True:
        time.sleep(5)
        hist_resp = subprocess.run(
            ["curl", "-s", f"http://localhost:{port}/history/{prompt_id}"],
            capture_output=True, text=True
        )
        try:
            hist = json.loads(hist_resp.stdout)
            p = hist.get(prompt_id, {})
            status = p.get("status", {})
            status_str = status.get("status_str", "unknown")
            completed = status.get("completed", False)
        except Exception:
            status_str = "unknown"
            completed = False

        elapsed = time.time() - T0
        print(f"  [{time.strftime('%H:%M:%S')}] status={status_str} completed={completed} elapsed={elapsed:.0f}s")

        if status_str == "success" or completed:
            break
        if status_str == "error":
            print("  GENERATION FAILED")
            error_file = result_file + ".error"
            with open(error_file, "w") as f:
                f.write(hist_resp.stdout)
            print(f"  Error details saved to: {error_file}")
            sys.exit(1)
        if elapsed > 1800:
            print("  TIMEOUT 30m")
            sys.exit(2)

    T1 = time.time()
    wall_seconds = T1 - T0

    # Save full history result
    with open(result_file, "w") as f:
        json.dump(hist, f, indent=2)

    # Count output files
    prefix = f"h3_bench_{port}_{variant}"
    files = glob.glob(os.path.join(output_dir, f"{prefix}_*.png"))
    file_count = len(files)

    # Get GPU memory
    mem_resp = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True
    )

    print("")
    print("=" * 60)
    print("Benchmark Complete")
    print("=" * 60)
    print(f"  Wall seconds:    {wall_seconds:.1f}")
    print(f"  Output files:    {file_count}")
    print(f"  Result file:     {result_file}")
    print("")
    print("GPU memory after generation:")
    print(mem_resp.stdout)

    # Save wall time
    walltime_file = os.path.join(results_dir, f"bench-{port}-{variant}-walltime.txt")
    with open(walltime_file, "w") as f:
        f.write(f"{wall_seconds:.1f}")

    print(f"  Wall time file:  {walltime_file}")
    print("done")
    return wall_seconds


def main():
    parser = argparse.ArgumentParser(description="MiniMax-H3 T2V benchmark")
    parser.add_argument("port", help="ComfyUI worker port (e.g., 8181)")
    parser.add_argument("variant", help=f"Model variant: {', '.join(VARIANT_MAP.keys())}")
    parser.add_argument("steps", type=int, nargs="?", default=5, help="Sampling steps (default: 5)")
    parser.add_argument("prompt_file", nargs="?", default=DEFAULT_PROMPT_FILE, help="Prompt JSON file")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory for generated frames")
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR, help="Directory for benchmark results")
    parser.add_argument("--width", type=int, default=1344, help="Output width")
    parser.add_argument("--height", type=int, default=768, help="Output height")
    parser.add_argument("--length", type=int, default=124, help="Frame count")
    args = parser.parse_args()

    run_benchmark(
        port=args.port,
        variant=args.variant,
        steps=args.steps,
        prompt_file=args.prompt_file,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        width=args.width,
        height=args.height,
        length=args.length,
    )


if __name__ == "__main__":
    main()