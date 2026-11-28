"""Turn one photo into a walk-around scene with AI-invented views (long run on the PC's GPU).

    .venv\\Scripts\\python scripts\\ai_photo.py PATH\\TO\\photo.jpg [--prompt "..."] [--views 18] [--steps 30]

The result is saved like a normal job (data/outputs/<id>.ply/.splat/.json), so the phone's
"Reopen last PC scene" button opens it. A contact sheet of the AI views is saved as <id>_views.jpg.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--views", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    if a.views:
        os.environ["AIRDROP_AI_VIEWS"] = str(a.views)
    if a.steps:
        os.environ["AIRDROP_AI_STEPS"] = str(a.steps)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from app.config import settings
    from app.pipelines.ai_views import run_ai_photo

    job_id = uuid.uuid4().hex[:12]
    out = settings.outputs_dir / f"{job_id}.ply"
    t0 = time.perf_counter()

    def progress(pct: float, msg: str) -> None:
        print(f"[{time.perf_counter() - t0:7.0f} s] {pct:5.1f}%  {msg}", flush=True)

    r = run_ai_photo(a.image, out, progress, prompt=a.prompt)
    result = {"num_points": r.num_points, "point_size": r.point_size, "method": r.method, "warnings": r.warnings,
              "seconds": round(time.perf_counter() - t0, 2), **r.extra}
    out.with_suffix(".json").write_text(json.dumps({"url": f"/outputs/{out.name}", "result": result}), encoding="utf-8")
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
