"""Hardware audit script for the target GPU training laptop (read-only, installs nothing)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys


def audit_hardware() -> dict:
    disk = shutil.disk_usage(".")
    info = {
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "nvidia_smi": None,
        "torch_installed": False,
        "cuda_available": False,
        "gpu_devices": [],
    }

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        info["nvidia_smi"] = out.strip()
    except Exception as exc:
        info["nvidia_smi"] = f"unavailable ({type(exc).__name__})"

    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3), 2),
                }
                for i in range(torch.cuda.device_count())
            ]
    except ImportError:
        pass

    return info


if __name__ == "__main__":
    print(json.dumps(audit_hardware(), indent=2))
