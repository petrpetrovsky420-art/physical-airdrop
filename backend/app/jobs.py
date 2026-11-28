"""In-memory job registry with thread-safe progress fan-out to WebSocket subscribers."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from .pipelines.base import ProgressFn, ReconstructionResult

log = logging.getLogger(__name__)

JobStatus = Literal["queued", "running", "done", "error"]


@dataclass
class Job:
    id: str
    mode: str
    status: JobStatus = "queued"
    progress: float = 0.0
    message: str = "Queued"
    result_url: str | None = None
    result: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    subscribers: set[asyncio.Queue] = field(default_factory=set)

    def snapshot(self) -> dict:
        return {
            "job_id": self.id, "mode": self.mode, "status": self.status,
            "progress": round(self.progress, 1), "message": self.message,
            "url": self.result_url, "result": self.result, "error": self.error,
        }


class JobManager:
    def __init__(self, outputs_url_prefix: str = "/outputs") -> None:
        self.jobs: dict[str, Job] = {}
        self.prefix = outputs_url_prefix
        self._loop: asyncio.AbstractEventLoop | None = None
        # Reconstruction is GPU/CPU heavy: run one job at a time, queue the rest.
        self._sem = asyncio.Semaphore(1)

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def create(self, mode: str) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], mode=mode)
        self.jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def _publish(self, job: Job) -> None:
        snap = job.snapshot()
        for q in list(job.subscribers):
            q.put_nowait(snap)

    def subscribe(self, job: Job) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        job.subscribers.add(q)
        q.put_nowait(job.snapshot())
        return q

    def unsubscribe(self, job: Job, q: asyncio.Queue) -> None:
        job.subscribers.discard(q)

    def _progress_fn(self, job: Job) -> ProgressFn:
        loop = self._loop
        assert loop is not None

        def progress(pct: float, msg: str) -> None:
            def apply() -> None:
                job.progress = max(job.progress, min(99.0 if job.status != "done" else 100.0, float(pct)))
                job.message = msg
                self._publish(job)
            loop.call_soon_threadsafe(apply)

        return progress

    async def run(self, job: Job, work: Callable[[ProgressFn], ReconstructionResult]) -> None:
        async with self._sem:
            job.status = "running"
            job.message = "Starting"
            self._publish(job)
            t0 = time.perf_counter()
            try:
                result = await asyncio.to_thread(work, self._progress_fn(job))
                await asyncio.sleep(0)  # let queued progress callbacks flush first
                job.result = {
                    "num_points": result.num_points, "point_size": result.point_size,
                    "method": result.method, "warnings": result.warnings,
                    "seconds": round(time.perf_counter() - t0, 2), **result.extra,
                }
                job.result_url = f"{self.prefix}/{Path(result.ply_path).name}"
                try:  # keep the metadata next to the .ply so the scene can be reopened after a restart
                    Path(result.ply_path).with_suffix(".json").write_text(
                        json.dumps({"url": job.result_url, "result": job.result}), encoding="utf-8")
                except OSError:
                    log.warning("could not save scene metadata for %s", job.id)
                job.status, job.progress, job.message = "done", 100.0, "Ready"
                log.info("job %s done in %.2fs: %s", job.id, job.result["seconds"], result.method)
            except Exception as exc:  # noqa: BLE001 - report every failure to the phone
                log.error("job %s failed:\n%s", job.id, traceback.format_exc())
                job.status, job.error, job.message = "error", f"{exc.__class__.__name__}: {exc}", "Failed"
            self._publish(job)
