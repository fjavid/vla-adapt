"""Inventory a login node or GPU job without assuming the ML stack is installed."""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def probe(command, timeout=20):
    if shutil.which(command[0]) is None:
        return {"status": "missing", "command": command}
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "command": command}
    return {
        "status": "ok" if result.returncode == 0 else "failed",
        "command": command,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def inventory(require_gpu=False):
    packages = {}
    for name in ("torch", "mani_skill", "sapien", "rlinf", "rlinf-openpi", "jax", "omegaconf"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "inventory_only",
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "packages": packages,
        "environment": {key: os.environ.get(key) for key in (
            "SLURM_JOB_ID", "SLURM_JOB_ACCOUNT", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES",
            "MS_ASSET_DIR", "PHYSX_DIR", "OPENPI_DATA_HOME", "HF_HOME",
        )},
        "nvidia_smi": probe([
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version,pci.bus_id",
            "--format=csv,noheader",
        ]),
        "vulkaninfo": probe(["vulkaninfo", "--summary"]),
        "gpu_feasibility": "not_tested",
    }
    if require_gpu:
        # Cold imports from the cluster's shared filesystem can exceed 20 seconds.
        report["torch_cuda"] = probe([sys.executable, "-c", (
            "import json, torch; "
            "available = torch.cuda.is_available(); "
            "print(json.dumps({'available': available, 'torch': torch.__version__, "
            "'cuda': torch.version.cuda, 'count': torch.cuda.device_count()})); "
            "raise SystemExit(0 if available else 1)"
        )], timeout=120)
        report["status"] = "gpu_visible" if report["torch_cuda"]["status"] == "ok" else "blocked"
    return report
