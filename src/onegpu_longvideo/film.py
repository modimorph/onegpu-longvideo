"""Render several clips back to back on one ComfyUI (the DiT stays resident, docs/SPEED.md), render film folders with D2 chaining
and restart-safe attempts, and join a film's clips into one final file (plain concat, no crossfade)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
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


def settings_label(rc, d2: bool) -> str:
    guider = "BasicGuider" if abs(rc.guidance - 1.0) < 1e-9 else f"CFG {rc.guidance}"
    loras = [f"{k} {v}" for k, v in (("turbo", rc.turbo), ("realism", rc.realism), ("identity", rc.identity_strength)) if v]
    attn = f"VSA {rc.vsa_keep_percent:g} %" if rc.attention == "vsa" else rc.attention
    return (f"{rc.name}: Omni int8 {rc.steps} steps {rc.sampler} {guider} {attn} {'LoRA ' + ', '.join(loras) if loras else 'no LoRA'} "
            f"{rc.width}x{rc.height} {rc.frames}f {'D2' if d2 else 'no D2'} seed {rc.seed}")


def append_times(path: Path, asset: str, settings: str, seconds: float | None, phase: str = "production") -> None:
    import csv

    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["asset", "job", "settings", "seconds", "phase"])
        w.writerow([asset, "V render", settings, seconds, phase])


def render_chain(cli, clips, base, *, tag: str, input_subfolder: str = "olv", d2: bool = True, frames: int | None = None,
                 times_csv: Path | None = None, phase: str = "production", on_clip=None, timeout_s: float = 3600, settle_s: float = 2.0, retries: int = 3,
                 log=print) -> dict:
    import dataclasses

    from .comfy import step_times
    from .frames import frames_for_seconds

    t_film = time.monotonic()
    uploaded: dict[str, str] = {}

    def put(path: Path, name: str) -> str:
        key = str(path)
        if key not in uploaded:
            uploaded[key] = cli.upload(path, name, input_subfolder)
        return uploaded[key]

    cli.free()
    time.sleep(settle_s)
    done, prev = [], None
    for clip in clips:
        if clip.video.exists() and clip.record.exists():
            log(f"clip{clip.index}: already rendered, skipped")
            done.append({"clip": clip.index, "skipped": True, **json.loads(clip.record.read_text())})
            prev = clip
            continue
        n_frames = frames or frames_for_seconds(clip.seconds)
        rc = dataclasses.replace(base, name=f"{tag}_clip{clip.index}", seconds=clip.seconds, frames=n_frames,
                                 image_refs=[put(p, f"{tag}_{p.name}") for p in clip.pictures],
                                 ref_audios=[put(p, f"{tag}_{p.name}") for p in clip.audios], voice_ref="")
        g = W.build(clip.prompt, rc, output_prefix=f"olv/{tag}_clip{clip.index}")
        use_d2 = d2 and clip.d2
        if use_d2:
            if prev is None or not prev.video.exists():
                raise RuntimeError(f"clip{clip.index} continues the previous clip (<Video 1>) but no previous video exists")
            g = W.add_ref_video(g, put(prev.video, f"{tag}_clip{prev.index}.mp4"))
        errs = W.validate(g)
        if errs:
            raise RuntimeError(f"clip{clip.index}: invalid graph {errs}")
        res: dict = {}
        for attempt in range(1, retries + 1):
            try:
                t0 = time.monotonic()
                cli.unload()
                time.sleep(settle_s)
                res = {"encode_s": exec_seconds(cli.wait(cli.queue(W.encode_graph(g)), timeout_s))}
                part = clip.folder / "video.part.mp4"
                res.update(cli.result(cli.queue(g), g, part, timeout_s))
                part.replace(clip.video)
                res["file"] = str(clip.video)
                res["wall_s"] = round(time.monotonic() - t0, 2)
                break
            except Exception as e:
                log(f"clip{clip.index}: generation error (try {attempt} of {retries}): {str(e)[:300]}")
                if attempt == retries:
                    raise
        steps = step_times(cli.log_lines())
        rec = {"clip": clip.index, "exec_s": res.get("exec_s"), "encode_s": res.get("encode_s"), "save_s": res.get("save_s"),
               "wall_s": res.get("wall_s"), "frames": rc.frames, "video_s": round(rc.frames / 24, 2), "width": rc.width, "height": rc.height,
               "steps": rc.steps, "d2": use_d2, "s_per_it": steps[-1] if steps else None, "prompt_id": res.get("prompt_id"),
               "remote_file": res.get("remote_file"), "settings": settings_label(rc, use_d2), "graph": g}
        if times_csv:
            append_times(times_csv, f"{tag}_clip{clip.index}", rec["settings"], rec["exec_s"], phase)
        size = probe_video(clip.video)
        width, height = (size["width"], size["height"]) if size else (rc.width, rc.height)
        if size:
            rec.update(file_width=width, file_height=height, file_s=size["seconds"])
            if (width, height) != (rc.width, rc.height):
                log(f"clip{clip.index}: file is {width}x{height}, recipe asked {rc.width}x{rc.height}")
        clip.record.write_text(json.dumps(rec, indent=1))
        caption = (f"{tag} clip {clip.index}: {rec['video_s']} s video, generated in {rec['exec_s']} s "
                   f"({width}x{height}, {rc.frames} frames, {base.name}{', D2' if use_d2 else ''})")
        log(caption + f" | encode {rec['encode_s']} s, wall {rec['wall_s']} s")
        if on_clip:
            on_clip(clip.video, caption)
        done.append({k: v for k, v in rec.items() if k != "graph"})
        prev = clip
    return {"clips": done, "wall_s": round(time.monotonic() - t_film, 2)}


def probe_video(path: Path) -> dict | None:
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if r.returncode:
        return None
    d = json.loads(r.stdout or "{}")
    streams = d.get("streams") or [{}]
    if "width" not in streams[0]:
        return None
    return {"width": int(streams[0]["width"]), "height": int(streams[0]["height"]), "seconds": float(d.get("format", {}).get("duration", 0))}


def film_videos(film_dir: Path) -> list[tuple[int, Path]]:
    film_dir = Path(film_dir)
    folders = [(int(m.group(1)), p) for p in film_dir.iterdir() if p.is_dir() and (m := re.fullmatch(r"clip(\d+)", p.name))]
    folders = sorted((n, p) for n, p in folders if (p / "prompt.md").exists() or (p / "video.mp4").exists())
    if not folders:
        raise FileNotFoundError(f"{film_dir}: no clipN folders")
    missing = [p.name for _, p in folders if not (p / "video.mp4").exists()]
    if missing:
        raise FileNotFoundError(f"{film_dir}: clips not rendered yet: {', '.join(missing)}")
    return [(n, p / "video.mp4") for n, p in folders]


def _concat_line(path: Path) -> str:
    return "file '" + str(Path(path).resolve()).replace("'", "'\\''") + "'\n"


def join_film(film_dir: Path, out: Path | None = None, *, tag: str | None = None, crf: int = 17, audio_kbps: int = 160, log=print) -> dict:
    film_dir = Path(film_dir)
    tag = tag or film_dir.resolve().name
    videos = film_videos(film_dir)
    out = Path(out) if out else film_dir / "final" / f"{tag}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.parent / f"{out.stem}.concat.txt"
    listing.write_text("".join(_concat_line(v) for _, v in videos))
    part = out.with_name(f"{out.stem}.part{out.suffix}")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c:v", "libx264", "-crf", str(crf),
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", f"{audio_kbps}k", str(part)], check=True)
    part.replace(out)
    listing.unlink()
    size = probe_video(out) or {}
    records = [v.parent / "render.json" for _, v in videos]
    times = [json.loads(r.read_text()).get("exec_s") if r.exists() else None for r in records]
    render_s = round(sum(times), 1) if times and all(t is not None for t in times) else None
    gen = f"generated in {render_s} s" if render_s is not None else "generation time not recorded for every clip"
    seconds = round(size.get("seconds", 0.0), 2)
    caption = f"{tag}: {seconds} s video from {len(videos)} clips, {gen} ({size.get('width')}x{size.get('height')}, plain concat, crf {crf})"
    res = {"file": str(out), "clips": [n for n, _ in videos], "seconds": seconds, "width": size.get("width"), "height": size.get("height"),
           "render_s": render_s, "caption": caption}
    (out.parent / f"{out.stem}.json").write_text(json.dumps(res, indent=1))
    log(caption)
    return res


def with_attempts(fn, attempts: int = 1, wait_s: float = 20.0, *, what: str = "job", log=print, sleep=time.sleep):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            log(f"{what}: failed (attempt {attempt} of {attempts}): {str(e)[:300]}")
            if attempt == attempts:
                raise
            sleep(wait_s)
