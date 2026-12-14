import os
import platform
import random
from importlib.metadata import version

import numpy as np
import torch


def available_devices() -> dict[str, bool]:
    return {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }


def resolve_device(requested: str) -> torch.device:
    available = available_devices()
    if requested == "auto":
        requested = next(name for name, ready in available.items() if ready)
    if not available.get(requested):
        raise ValueError(
            f"Device {requested!r} is unavailable in this PyTorch environment. Use cpu."
        )
    return torch.device(requested)


def configure_training(seed: int, cpu_threads: int, deterministic: bool) -> None:
    torch.set_num_threads(cpu_threads)
    random.seed(seed)
    np.random.seed(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic)


def environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_threads": torch.get_num_threads(),
        "device": str(device),
        "available_devices": available_devices(),
        "torch_cuda_build": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "torchvision",
                "numpy",
                "pillow",
                "PyYAML",
                "matplotlib",
            )
        },
    }
