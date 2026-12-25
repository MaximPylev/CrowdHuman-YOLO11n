import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import psutil

from src.common import dump


def inspect():
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "opencv-python", "pillow", "numpy",
                 "pandas", "matplotlib", "pyyaml", "pytest", "python-docx", "tqdm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    nvidia = shutil.which("nvidia-smi")
    gpu = None
    if nvidia:
        result = subprocess.run([nvidia, "--query-gpu=name,memory.total,driver_version",
                                 "--format=csv,noheader"], capture_output=True, text=True)
        gpu = result.stdout.strip() or None
    cuda = {"available": False}
    try:
        import torch
        cuda.update(build=torch.version.cuda, available=torch.cuda.is_available())
        if cuda["available"]:
            tensor = torch.ones(8, device="cuda")
            cuda.update(name=torch.cuda.get_device_name(), compute_capability=torch.cuda.get_device_capability(),
                        tensor_smoke=float(tensor.sum()))
    except (ImportError, OSError, RuntimeError) as error:
        cuda["error"] = str(error)
    dump(Path("runs/environment.json"), dict(platform=platform.platform(), python=sys.version.split()[0],
         ram_bytes=psutil.virtual_memory().total, ram_available_bytes=psutil.virtual_memory().available,
         disk_free_bytes=shutil.disk_usage(".").free, gpu=gpu, cuda=cuda, packages=packages))


if __name__ == "__main__":
    inspect()

