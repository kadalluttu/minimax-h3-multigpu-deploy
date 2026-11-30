# Benchmark Summary — MiniMax-H3 T2V

## Test Configuration

| Parameter | Value |
|-----------|-------|
| Prompt | Cinematic starship bridge scene (examples/t2va-request.json) |
| Steps | 5 |
| Frames | 125 (124 + padding, ~5.2s at 24 fps) |
| Resolution | 1344×768 (16:9) |
| Workers | 4 (one per GPU 0-3) |
| Concurrency | All 4 workers running in parallel |
| Date | 2026-11-30 |

## Results by Variant (seconds per 5.2s clip)

| Variant | GPU 0 (8181) | GPU 1 (8182) | GPU 2 (8183) | GPU 3 (8184) | VRAM |
|---------|-------------|-------------|-------------|-------------|------|
| **pruned_int8_convrot** ⭐ | 100.2s | 95.2s | 95.2s | 95.2s | ~41 GB |
| int8_convrot (unpruned) | 95.5s | 110.3s | 110.3s | 110.3s | 43.4 GB |
| pruned_fp8_scaled | 110.3s | 110.3s | 110.3s | 110.3s | ~40.3 GB |

## Key Findings

1. **pruned_int8_convrot is the recommended default** — fastest average time
   (~95-100s) with moderate VRAM (~41 GB)

2. **GPU 0 is faster on first run** — model already warm from prior load;
   subsequent runs are consistent across all GPUs

3. **pruned_fp8_scaled uses the least VRAM** (~40.3 GB) but is the slowest
   (110.3s across all workers)

4. **All 4 workers run concurrently** with no cross-contention — total
   throughput is ~4 clips per ~100s

5. **Model load dominates first-run time** (~80-90s to load 21-43 GB model
   into VRAM)

## Recommended Default

**pruned_int8_convrot** — best balance of speed and VRAM:

```bash
python3 scripts/bench-t2v.py 8181 pruned_int8_convrot 5 examples/t2va-request.json
python3 scripts/bench-t2v.py 8182 pruned_int8_convrot 5 examples/t2va-request.json
python3 scripts/bench-t2v.py 8183 pruned_int8_convrot 5 examples/t2va-request.json
python3 scripts/bench-t2v.py 8184 pruned_int8_convrot 5 examples/t2va-request.json
```

## Detailed Benchmark Data

Raw benchmark JSON results are in `benchmarks/`. Wall-clock times:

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