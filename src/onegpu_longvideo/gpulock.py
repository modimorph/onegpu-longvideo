"""One GPU job at a time: an exclusive lock file for the driver plus a check that the ComfyUI queue is empty before the first job."""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path


class GPUBusy(RuntimeError):
    pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class GPULock:
    def __init__(self, path: str | Path, owner: str = "olv"):
        self.path = Path(path)
        self.owner = owner
        self.held = False

    def holder(self) -> dict | None:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            return None

    def stale(self, info: dict | None) -> bool:
        return bool(info) and info.get("host") == socket.gethostname() and not _alive(int(info.get("pid", 0)))

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        info = self.holder()
        if self.stale(info):
            self.path.unlink(missing_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise GPUBusy(f"GPU lock {self.path} is held: {self.holder()}") from None
        with os.fdopen(fd, "w") as f:
            json.dump({"owner": self.owner, "pid": os.getpid(), "host": socket.gethostname(), "since": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
        self.held = True

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def require_idle_queue(cli) -> None:
    n = cli.queue_size()
    if n:
        raise GPUBusy(f"ComfyUI already has {n} job(s) running or queued: one GPU job at a time")
