"""Render several clips back to back on one ComfyUI: free once, pre-encode each clip's conditioning, then queue every render.
The DiT stays resident between clips (docs/SPEED.md)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import workflow as W
from .comfy import exec_seconds


@dataclass
class Job:
    name: str
    graph: dict
    dest: Path
    raw_dest: Path | None = None
    result: dict = field(default_factory=dict)


def pre_encode(cli, jobs: list[Job], timeout_s: float = 900, settle_s: float = 2.0) -> None:
    for job in jobs:
        cli.unload()
        time.sleep(settle_s)
        job.result["encode_s"] = exec_seconds(cli.wait(cli.queue(W.encode_graph(job.graph)), timeout_s))


def render_all(cli, jobs: list[Job], encode_first: bool = False, free_first: bool = False, timeout_s: float = 3600,
               settle_s: float = 2.0) -> dict:
    t0 = time.monotonic()
    if free_first:
        cli.free()
        time.sleep(settle_s)
    if encode_first:
        pre_encode(cli, jobs, settle_s=settle_s)
    pids = [cli.queue(job.graph) for job in jobs]
    for job, pid in zip(jobs, pids):
        try:
            job.result.update(cli.result(pid, job.graph, job.dest, timeout_s, job.raw_dest))
        except Exception as e:
            job.result["error"] = str(e)[:400]
    wall = round(time.monotonic() - t0, 2)
    ok = [j for j in jobs if "error" not in j.result]
    return {"clips": [{"name": j.name, **j.result} for j in jobs], "wall_s": wall, "ok": len(ok), "failed": len(jobs) - len(ok),
            "wall_per_clip_s": round(wall / len(jobs), 2) if jobs else None}
