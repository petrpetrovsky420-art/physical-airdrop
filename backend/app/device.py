"""Hardware detection: NVIDIA CUDA -> Apple MPS -> CPU."""
from __future__ import annotations

import importlib.util
import platform
from dataclasses import asdict, dataclass
from functools import lru_cache

from .config import settings


@dataclass(frozen=True)
class DeviceInfo:
    torch_available: bool
    transformers_available: bool
    device: str  # "cuda" | "mps" | "cpu"
    name: str
    torch_version: str | None

    def as_dict(self) -> dict:
        return asdict(self)


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


@lru_cache(maxsize=1)
def detect_device() -> DeviceInfo:
    transformers_ok = _has("transformers")
    if not _has("torch"):
        return DeviceInfo(False, transformers_ok, "cpu", platform.processor() or platform.machine(), None)

    import torch

    requested = settings.device.lower()
    device = "cpu"
    name = platform.processor() or platform.machine()
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        device = "cuda"
        name = torch.cuda.get_device_name(0)
    elif requested in ("auto", "mps") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = "mps"
        name = "Apple Silicon GPU (MPS)"
    return DeviceInfo(True, transformers_ok, device, name, torch.__version__)
