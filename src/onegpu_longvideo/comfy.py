"""Minimal ComfyUI HTTP client: queue a graph, wait, download the output, read ComfyUI's own execution time.

Set the server with --server or the COMFY_URL environment variable (default http://127.0.0.1:8188).
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ASYNC_SAVE = {"OLVSaveVideoAsync", "SaveVideoAsync"}


def default_url() -> str:
    return os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")


class ComfyClient:
    def __init__(self, url: str | None = None, timeout: float = 30.0):
        self.url = (url or default_url()).rstrip("/")
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    def _req(self, path: str, data: dict | None = None):
        body = json.dumps(data).encode() if data is not None else None
        req = urllib.request.Request(self.url + path, data=body, headers={"Content-Type": "application/json"} if body else {})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            raw = r.read()
        return json.loads(raw) if raw else {}

    def queue(self, graph: dict) -> str:
        try:
            r = self._req("/prompt", {"prompt": graph, "client_id": self.client_id})
        except urllib.error.HTTPError as e:  # ComfyUI answers 400 with the reason (missing node class, file not in list...)
            body = e.read().decode("utf-8", "replace")[:1500]
            raise RuntimeError(f"ComfyUI rejected the graph (HTTP {e.code}): {body}") from e
        if r.get("node_errors"):
            raise RuntimeError(f"ComfyUI rejected the graph: {json.dumps(r['node_errors'])[:800]}")
        return r["prompt_id"]

    def history(self, prompt_id: str) -> dict:
        return self._req(f"/history/{prompt_id}").get(prompt_id, {})

    def wait(self, prompt_id: str, timeout_s: float = 3600, poll_s: float = 0.5) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            h = self.history(prompt_id)
            st = h.get("status", {})
            if st.get("completed"):
                return h
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m and m[0] == "execution_error"]
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(msgs)[:800]}")
            time.sleep(poll_s)
        raise TimeoutError(f"prompt {prompt_id} not done after {timeout_s} s")

    def free(self) -> None:
        """Unload models and free VRAM (before an upscale or QA job on the same GPU)."""
        self._req("/free", {"unload_models": True, "free_memory": True})

    def unload(self) -> None:
        self._req("/free", {"unload_models": True})

    def queue_size(self) -> int:
        q = self._req("/queue")
        return len(q.get("queue_running", [])) + len(q.get("queue_pending", []))

    def log_lines(self) -> list[str]:
        try:
            return [e.get("m", "") for e in self._req("/internal/logs/raw").get("entries", [])]
        except (urllib.error.URLError, ValueError):
            return []

    def upload(self, path: str | Path, name: str | None = None, subfolder: str = "", overwrite: bool = True) -> str:
        path = Path(path)
        fields = {"overwrite": "true" if overwrite else "false", "type": "input", "subfolder": subfolder}
        body, ctype = multipart(fields, "image", name or path.name, path.read_bytes())
        req = urllib.request.Request(self.url + "/upload/image", data=body, headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=max(self.timeout, 300)) as r:
            res = json.loads(r.read())
        return f"{res['subfolder']}/{res['name']}" if res.get("subfolder") else res["name"]

    def download(self, item: dict, dest: str | Path) -> Path:
        q = urllib.parse.urlencode({"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": item.get("type", "output")})
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{self.url}/view?{q}", dest)
        return dest

    def wait_async_save(self, item: dict, timeout_s: float = 600, poll_s: float = 0.5) -> float:
        q = urllib.parse.urlencode({"filename": item["filename"] + ".done", "subfolder": item.get("subfolder", ""), "type": item.get("type", "output")})
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            try:
                with urllib.request.urlopen(f"{self.url}/view?{q}", timeout=self.timeout) as r:
                    return float(r.read().decode().split()[0])
            except urllib.error.HTTPError:
                time.sleep(poll_s)
        raise TimeoutError(f"async save of {item['filename']} not done after {timeout_s} s")

    def run(self, graph: dict, dest: str | Path, timeout_s: float = 3600, raw_dest: str | Path | None = None) -> dict:
        if raw_dest is not None and has_async_save(graph):
            raise RuntimeError("raw take requested but the graph has no in-graph upscale node output with a *_raw.mp4")
        return self.result(self.queue(graph), graph, dest, timeout_s, raw_dest)

    def result(self, pid: str, graph: dict, dest: str | Path, timeout_s: float = 3600, raw_dest: str | Path | None = None) -> dict:
        h = self.wait(pid, timeout_s)
        if has_async_save(graph):
            nid = next(k for k, n in graph.items() if n.get("class_type") in ASYNC_SAVE)
            item = async_save_item(h.get("outputs", {}).get(nid, {}))
            save_s = self.wait_async_save(item)
            return {"prompt_id": pid, "file": str(self.download(item, dest)), "exec_s": exec_seconds(h), "remote_file": item["filename"],
                    "remote_subfolder": item.get("subfolder", ""), "save_s": save_s}
        up_ids = [k for k, n in graph.items() if n.get("class_type") == "OLVUpscaleVideoSave"]
        if up_ids:  # in-graph upscale: take the files from that node only (never a preview of another node)
            out = h.get("outputs", {}).get(up_ids[0], {})
            vids = [v for v in out.get("images", []) if str(v.get("filename", "")).endswith(".mp4")]
            main = [v for v in vids if not v["filename"].endswith("_raw.mp4")]
            raws = [v for v in vids if v["filename"].endswith("_raw.mp4")]
            if not main:
                raise RuntimeError("the in-graph upscale node reported no video file")
            item = main[0]
        else:
            item, raws, out = first_output(h), [], {}
        if raw_dest is not None and not raws:  # check before writing anything, so no new main file sits beside an old raw take
            raise RuntimeError("raw take requested but the graph has no in-graph upscale node output with a *_raw.mp4")
        path = self.download(item, dest)
        res = {"prompt_id": pid, "file": str(path), "exec_s": exec_seconds(h), "remote_file": item["filename"]}
        cached = set()
        for m in h.get("status", {}).get("messages", []):
            if isinstance(m, list) and len(m) > 1 and m[0] == "execution_cached" and isinstance(m[1], dict):
                cached.update(m[1].get("nodes", []))
        if out.get("olv_upscale_s") and up_ids[0] not in cached:  # a cached node reports an old run's time
            res["upscale_in_graph_s"] = out["olv_upscale_s"][0]
        if raw_dest is not None:
            res["raw_file"] = str(self.download(raws[0], raw_dest))
        return res


def multipart(fields: dict, file_field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    """multipart/form-data body with text fields and one file (standard library only)."""
    b = uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
                 "Content-Type: application/octet-stream\r\n\r\n".encode() + data + b"\r\n")
    return b"".join(parts) + f"--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def has_async_save(graph: dict) -> bool:
    return any(n.get("class_type") in ASYNC_SAVE for n in graph.values())


def async_save_item(node_out: dict) -> dict:
    items = node_out.get("olv_async_video") or []
    if items:
        return items[0]
    paths = node_out.get("text") or []
    if not paths:
        raise RuntimeError("the async save node reported no video file")
    rel = str(paths[0]).replace("\\", "/").split("/output/", 1)[-1]
    sub, _, name = rel.rpartition("/")
    return {"filename": name, "subfolder": sub, "type": "output"}


def step_times(log_lines: list[str]) -> list[float]:
    out = []
    for line in log_lines:
        m = re.search(r"\|\s*(\d+)/(\d+) \[[^<\]]*<[^,\]]*,\s*([\d.]+)s/it\]", line)
        if m and m.group(1) == m.group(2):
            out.append(float(m.group(3)))
    return out


def first_output(history_entry: dict) -> dict:
    for node_out in history_entry.get("outputs", {}).values():
        for key in ("videos", "gifs", "images", "audio"):
            if node_out.get(key):
                return node_out[key][0]
    raise RuntimeError("no output file in the ComfyUI history entry")


def exec_seconds(history_entry: dict) -> float | None:
    """ComfyUI's own execution_start -> execution_success time (server side, excludes queue and transfer)."""
    ts = {}
    for m in history_entry.get("status", {}).get("messages", []):
        if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict):
            ts[m[0]] = m[1].get("timestamp")
    if ts.get("execution_start") and ts.get("execution_success"):
        return round((ts["execution_success"] - ts["execution_start"]) / 1000.0, 1)
    return None
