# MPS Conflict Resolution

On IBM_Dev (scalenode1), the NVIDIA MPS daemon (`nvidia-mps-gpu2.service`) is
managed by systemd and keeps respawning, blocking CUDA on GPUs 1-3 with
`CUDA_ERROR_MPS_RPC_FAILURE` / `invalid device ordinal` errors.

## Root Cause

The systemd service `nvidia-mps-gpu2.service` runs
`nvidia-cuda-mps-control -d` as root, which respawns `nvidia-cuda-mps-server`
on GPU 2. This MPS server intercepts CUDA calls and prevents workers from
initializing CUDA on GPUs 1-3.

## Fix

```bash
# 1. Stop and disable the service
sudo systemctl stop nvidia-mps-gpu2.service
sudo systemctl disable nvidia-mps-gpu2.service

# 2. Prevent respawn by moving the service file
sudo mv /etc/systemd/system/nvidia-mps-gpu2.service \
      /etc/systemd/system/nvidia-mps-gpu2.service.disabled

# 3. Reload systemd
sudo systemctl daemon-reload

# 4. Kill all MPS processes
sudo pkill -9 -f nvidia-cuda-mps-control
sudo pkill -9 -f nvidia-cuda-mps-server

# 5. Reload the nvidia-uvm driver
sudo rmmod nvidia-uvm 2>/dev/null || true
sudo modprobe nvidia-uvm

# 6. Verify
ps aux | grep -i mps      # Should show no MPS processes
nvidia-smi                # Should show all GPUs available
```

## Verify CUDA on all GPUs

```bash
source /gpfs/fs1/h3-phase0/venv-sgl/bin/activate
python3 -c "
import torch
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    print(f'GPU {i}: {torch.cuda.get_device_name(i)} OK')
"
```

Expected: All 8 L40S GPUs report OK.