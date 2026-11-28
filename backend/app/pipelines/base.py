from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

ProgressFn = Callable[[float, str], None]
"""progress(percent 0-100, human readable stage message)."""


@dataclass
class ReconstructionResult:
    ply_path: Path
    num_points: int
    # Suggested on-screen point size in metres (roughly the average point spacing).
    point_size: float
    method: str
    warnings: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
