"""Vertical 9:16 history Shorts: one Omni clip per scene, then a narrated, reframed join.

Flow and measured numbers: docs/SHORTS.md. A Short is one YAML spec (examples in configs/shorts/examples/):

    slug: dancing-plague
    title: The Town That Could Not Stop Dancing
    hero: a medieval woman, red dress, white cap, braided hair   # cel mode: named in the reference line
    prompt_mode: cel            # cel = build the prompt from the scene text; full = use prompt_file as written
    anchor: stills/hero.png     # cel mode, optional: character anchor, sent as <Picture 2> in every scene
    scenes:
      - seconds: 10
        still: stills/scene01.png        # cel mode: <Picture 1>, the start frame and look of the scene
        narration: [first sentence, second sentence]
        prompt: what happens, time-coded beats
        camera: slow push-in             # optional; default = the rotation below
      - seconds: 14
        refs: [refs/a.png, refs/b.png]   # full mode: <Picture 1>, <Picture 2>, ... in this order
        prompt_file: scene02.txt
        narration: One string is split into sentences.

Pure logic stays importable without torch, OpenCV or ComfyUI; ffmpeg and OpenCV are used only inside the functions that need them.
"""
from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
from pathlib import Path

from .recipe import Recipe

# Look and acting clauses of the measured run (docs/SHORTS.md "Recipe"). Positive wording only.
CEL = ("Old hand-inked 1990s cartoon cel, completely flat 2D drawing, never 3D, never glossy, never photographic. Thin dip-pen ink outlines in warm "
       "sepia-black that swell and taper and wobble slightly, never thick even sticker outlines. Flat colour fills with no gradients on the "
       "characters, four or five locked colours, one warm skin tone for everyone, one darker tone only where shade falls. Light is two flat tones "
       "split by hard diagonal edges: warm lit side, cool blue-violet shade. Big lumpy caricature heads with small features crowded in the middle, "
       "hooded small eyes, fully drawn open mouths with teeth and tongue, short ink ticks and dots for texture. Soft background, faint paper grain, "
       "slightly lifted brown blacks.")
ACT = ("Something new moves about every second and something moves in every part of the frame. Acting is big and snappy: poses snap in a few frames "
       "and overshoot like a spring, faces change expression every half second (blink, smirk, shock with big round eyes, worry), mouths open and "
       "close with the jaw dropping, hands gesture widely. Behind the action something always moves: smoke, dust, steam, birds, flags, a crowd, "
       "drifting light. The camera is never still and keeps the same drawn look while it moves.")
FIX = ("Keep the same main character face, hair and costume in every moment (the reference picture). Name and keep fixed: the number of people stays"
       " exactly the same for the whole clip, each prop keeps its shape and material, background extras are few and simple.")
# One named move per scene, a different one in the next scene, varied angles (review finding: most shots were static eye level).
CAMERA_ROTATION = [
    "slow push-in on the face while the line is spoken, then a pan to reveal a second character",
    "dolly-in from over the shoulder of one character to a medium close-up of the other, then a slow tilt up from chest to face",
    "high-angle shot looking down, slowly descending, then a pan following the main character's walk",
    "slow zoom out from a close-up to reveal the whole place, then a push-in on the new action",
    "tracking move that follows the main character sideways with parallax, then a tilt down to a prop",
    "low-angle push-in, then a fast whip-pan to leave the scene",
]
TAIL = "No text, no subtitles, no captions."
NARRATOR_WPS = 160 / 60  # planning rate for one narrator; the measured rate is in voice timing.json
MAX_STRETCH = 1.15       # join slows a clip by at most this factor to cover a longer narration slot


# ---------- spec ----------


def file_size_label(path: Path, rc) -> str:
    from .film import probe_video

    size = probe_video(path)
    return f"{size['width']}x{size['height']}" if size else f"{rc.width}x{rc.height}"

def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def load_spec(path: str | Path) -> dict:
    import yaml

    path = Path(path)
    spec = yaml.safe_load(path.read_text()) or {}
    spec["_dir"] = str(path.parent)
    spec.setdefault("prompt_mode", "cel")
    for sc in spec.get("scenes", []):
        n = sc.get("narration", [])
        sc["narration"] = split_sentences(n) if isinstance(n, str) else list(n)
    return spec


def _path(spec: dict, p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else Path(spec.get("_dir", ".")) / q


def scene_images(spec: dict, i: int) -> list[Path]:
    """Local images of scene i (0-based), in <Picture N> order."""
    sc = spec["scenes"][i]
    if spec["prompt_mode"] == "full":
        return [_path(spec, p) for p in sc.get("refs", [])]
    imgs = [_path(spec, sc["still"])] if sc.get("still") else []
    if spec.get("anchor") and _path(spec, spec["anchor"]) not in imgs:
        imgs.append(_path(spec, spec["anchor"]))
    return imgs


def camera_for(spec: dict, i: int) -> str:
    return spec["scenes"][i].get("camera") or CAMERA_ROTATION[i % len(CAMERA_ROTATION)]


def build_prompt(spec: dict, i: int) -> str:
    """Prompt of scene i (0-based). cel: reference line + look + fixed counts + scene text + camera + acting. full: the prompt file as written."""
    sc = spec["scenes"][i]
    if spec["prompt_mode"] == "full":
        return _path(spec, sc["prompt_file"]).read_text().strip()
    hero = spec.get("hero", "the main character")
    n_img = len(scene_images(spec, i))
    refs = "<Picture 1> is the first frame and the look of this scene." if sc.get("still") else ""
    if n_img > 1:
        refs += f" <Picture {n_img}> is the main character ({hero}): keep the face and costume exactly."
    else:
        refs += f" Keep the main character ({hero}) exactly the same."
    return f"{refs.strip()} {CEL} {FIX} {sc['prompt'].strip()} Camera: {camera_for(spec, i)}. {ACT} {TAIL}"


def check_spec(spec: dict, max_words: int = 600, min_s: float = 5.0, max_s: float = 15.0) -> list[str]:
    """Cheap gates before any GPU work. Empty list = clean. Lines that start with "warning:" are estimates and do not block a render."""
    problems = []
    if not spec.get("slug"):
        problems.append("spec has no slug")
    if spec["prompt_mode"] not in ("cel", "full"):
        problems.append(f"prompt_mode must be cel or full, not {spec['prompt_mode']!r}")
        return problems
    scenes = spec.get("scenes") or []
    if not scenes:
        problems.append("spec has no scenes")
    for i, sc in enumerate(scenes):
        tag = f"scene {i + 1}"
        s = float(sc.get("seconds", 0))
        if not min_s <= s <= max_s:
            problems.append(f"{tag}: {s} s is outside {min_s}-{max_s} s")
        if not sc.get("narration"):
            problems.append(f"{tag}: no narration")
        else:
            est = sum(len(x.split()) for x in sc["narration"]) / NARRATOR_WPS
            if est > MAX_STRETCH * s:
                problems.append(f"warning: {tag}: narration needs about {est:.1f} s at 160 wpm; the clip covers at most {MAX_STRETCH * s:.1f} s "
                                "(estimate; the join holds the last frame if the real voice is longer)")
        if spec["prompt_mode"] == "cel" and not sc.get("prompt"):
            problems.append(f"{tag}: no prompt")
        if spec["prompt_mode"] == "full" and not sc.get("prompt_file"):
            problems.append(f"{tag}: no prompt_file")
        if i and camera_for(spec, i) == camera_for(spec, i - 1):
            problems.append(f"{tag}: same camera move as the scene before")
        try:
            w = len(build_prompt(spec, i).split())
            if w > max_words:
                problems.append(f"{tag}: prompt has {w} words (> {max_words})")
        except (OSError, KeyError) as e:
            problems.append(f"{tag}: prompt cannot be built ({e})")
    return problems


def scene_recipe(base: Recipe, spec: dict, i: int, image_names: list[str]) -> Recipe:
    sc = spec["scenes"][i]
    return dataclasses.replace(base, name=f"{spec['slug']}_scene{i + 1:02d}", seconds=float(sc["seconds"]), frames=0, image_refs=list(image_names))


def blocking(problems: list[str]) -> list[str]:
    return [p for p in problems if not p.startswith("warning:")]


# ---------- render ----------

def probe_duration(path: str | Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.strip() or 0)


def has_audio(path: str | Path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout
    return bool(out.strip())


def render_short(spec: dict, base: Recipe, out_dir: str | Path, client, only: set[int] | None = None, timeout_s: float = 2400,
                 attempts: int = 2, log=print) -> dict:
    """Render every missing scene (1-based numbers in `only`, or all). Finished scenes are skipped, so a rerun resumes.
    Writes out_dir/sceneNN.mp4 and out_dir/times.json (ComfyUI's own execution time per scene)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tp = out / "times.json"
    times = json.loads(tp.read_text()) if tp.exists() else {}
    from . import workflow as W

    for i, sc in enumerate(spec["scenes"]):
        if only and i + 1 not in only:
            continue
        dest = out / f"scene{i + 1:02d}.mp4"
        if dest.exists():
            continue
        names = [client.upload(p, name=f"{spec['slug']}_{p.name}") for p in scene_images(spec, i)]
        rc = scene_recipe(base, spec, i, names)
        g = W.build(build_prompt(spec, i), rc, output_prefix=f"shorts/{spec['slug']}/scene{i + 1:02d}")
        errs = W.validate(g)
        if errs:
            log(f"scene {i + 1}: graph errors {errs}")
            continue
        for attempt in range(attempts):
            try:
                tmp = out / f".scene{i + 1:02d}.part.mp4"
                res = client.run(g, tmp, timeout_s=timeout_s)
                if shutil.which("ffprobe"):  # a truncated file once passed silently; check the length before accepting it
                    d = probe_duration(tmp)
                    if d < 0.95 * float(sc["seconds"]):
                        raise RuntimeError(f"downloaded clip is {d:.2f} s, expected {sc['seconds']} s")
                tmp.rename(dest)
                size = file_size_label(dest, rc)
                times[str(i + 1)] = {"render_s": res.get("exec_s"), "seconds": sc["seconds"], "frames": rc.frames, "size": size}
                tp.write_text(json.dumps(times, indent=1))
                log(f"scene {i + 1}: {sc['seconds']} s clip rendered in {res.get('exec_s')} s, {rc.frames} frames, {size}")
                break
            except Exception as e:  # noqa: BLE001 - generation errors are retried, quality is not
                log(f"scene {i + 1}: attempt {attempt + 1} failed: {str(e)[:600]}")
    return times


# ---------- narration timing ----------

def voice_timing(durations: list[float], gap: float) -> dict:
    t0, t = [], 0.0
    for d in durations:
        t0.append(round(t, 3))
        t += d + gap
    return {"t0": t0, "durations": [round(d, 3) for d in durations], "gap": gap, "total": round(t, 3)}


def build_voice(wavs: list[str | Path], out_dir: str | Path, gap: float = 0.12, rate: int = 44100) -> dict:
    """Join one wav per sentence into voice.wav with a fixed gap; write timing.json (sentence start times)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    durs = [probe_duration(w) for w in wavs]
    ins = sum((["-i", str(w)] for w in wavs), [])
    chain = "".join(f"[{k}:a]aresample={rate},aformat=channel_layouts=mono,apad=pad_dur={gap}[a{k}];" for k in range(len(wavs)))
    chain += "".join(f"[a{k}]" for k in range(len(wavs))) + f"concat=n={len(wavs)}:v=0:a=1[o]"
    subprocess.run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", chain, "-map", "[o]", str(out / "voice.wav")], check=True)
    timing = voice_timing(durs, gap)
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    return timing


# ---------- join ----------

def scene_slots(spec: dict, timing: dict) -> list[tuple[float, float]]:
    """(start, end) of each scene on the narration clock. A scene starts with its first sentence; scene 1 starts at 0."""
    n = sum(len(sc["narration"]) for sc in spec["scenes"])
    if len(timing["t0"]) != n:
        raise ValueError(f"timing has {len(timing['t0'])} sentences, the spec has {n}")
    starts, k = [], 0
    for i, sc in enumerate(spec["scenes"]):
        starts.append(0.0 if i == 0 else float(timing["t0"][k]))
        k += len(sc["narration"])
    ends = starts[1:] + [float(timing["total"])]
    return list(zip(starts, ends))


def cut_plan(slot: float, piece_s: float = 3.3) -> list[tuple[float, float, bool]]:
    """Reframe cuts inside one continuous clip: (offset, length, punch_in), alternating full frame and punch-in."""
    n = max(1, round(slot / piece_s))
    L = slot / n
    return [(k * L, L, k % 2 == 1) for k in range(n)]


def punch_crop(w: int, h: int, zoom: float = 1.3, top: float = 0.0625) -> str:
    """ffmpeg crop for a punch-in on the upper centre (faces), scaled back to w x h."""
    cw, ch = int(w / zoom) // 2 * 2, int(h / zoom) // 2 * 2
    return f"crop={cw}:{ch}:{(w - cw) // 2}:{int(h * top)},scale={w}:{h}:flags=lanczos"


def join_short(spec: dict, clips_dir: str | Path, voice_dir: str | Path, out_path: str | Path, size: tuple[int, int] = (1080, 1920), fps: int = 30,
               bed: str | Path | None = None, captions: str | Path | None = None, piece_s: float = 3.3, clip_audio_gain: float = 0.3,
               lufs: float = -14.0, work_dir: str | Path | None = None) -> dict:
    """Join sceneNN.mp4 on the narration clock: each clip fills its slot (slowed up to 1.15x, else trimmed), reframe cuts every ~piece_s,
    narrator on top, the clip's own audio ducked under it, optional bed and ASS captions, loudness normalised."""
    W, H = size
    clips, voice = Path(clips_dir), Path(voice_dir)
    timing = json.loads((voice / "timing.json").read_text())
    work = Path(work_dir) if work_dir else Path(out_path).parent / f"{Path(out_path).stem}_work"
    work.mkdir(parents=True, exist_ok=True)

    def ff(*a):
        subprocess.run(["ffmpeg", "-y", "-v", "error", *a], check=True)

    pieces, auds, held = [], [], {}
    for i, (t_a, t_b) in enumerate(scene_slots(spec, timing)):
        slot, src = t_b - t_a, clips / f"scene{i + 1:02d}.mp4"
        dur = probe_duration(src)
        sp = min(MAX_STRETCH, max(1.0, slot / dur))
        hold = max(0.0, slot - dur * sp)
        if hold > 0.05:
            held[i + 1] = round(hold, 2)  # narration longer than the stretched clip: last frame held (reported, check_spec warns before rendering)
        full = work / f"sc{i + 1:02d}_full.mp4"
        over = int(round(H * 1.023 / 2)) * 2  # small overscan hides edge artefacts of the upscaled clip
        ff("-i", str(src), "-an", "-vf", f"setpts={sp:.4f}*PTS,scale={W}:{over}:flags=lanczos,crop={W}:{H},fps={fps},"
           f"tpad=stop_mode=clone:stop_duration={hold:.3f},"
           "format=yuv420p", "-t", f"{slot:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", str(full))
        wav = work / f"sc{i + 1:02d}.wav"
        if has_audio(src):
            ff("-i", str(src), "-vn", "-af", f"atempo={1 / sp:.4f},apad", "-t", f"{slot:.3f}", "-ar", "44100", "-ac", "1", str(wav))
        else:
            ff("-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", f"{slot:.3f}", str(wav))
        auds.append(wav)
        for k, (off, L, punch) in enumerate(cut_plan(slot, piece_s)):
            p = work / f"pc{i + 1:02d}_{k}.mp4"
            ff("-ss", f"{off:.3f}", "-i", str(full), "-t", f"{L:.3f}", "-vf", punch_crop(W, H) if punch else "null",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", str(p))
            pieces.append(p)
    (work / "list.txt").write_text("".join(f"file '{p.resolve()}'\n" for p in pieces))
    ff(*sum((["-i", str(a)] for a in auds), []), "-filter_complex", "".join(f"[{j}:a]" for j in range(len(auds))) + f"concat=n={len(auds)}:v=0:a=1[o]",
       "-map", "[o]", str(work / "clipaudio.wav"))
    ins = ["-i", str(voice / "voice.wav"), "-i", str(work / "clipaudio.wav")]
    duck = f"[1:a]volume={clip_audio_gain}[ca];[ca][v2]sidechaincompress=threshold=0.02:ratio=6:attack=15:release=300[cd]"
    if bed:
        ins += ["-i", str(bed)]
        fc = (f"[0:a]asplit=3[v][v2][v3];{duck};[2:a][v3]sidechaincompress=threshold=0.03:ratio=3:attack=20:release=400[bd];"
              "[v][bd][cd]amix=inputs=3:normalize=0:weights=1 0.55 1[o]")
    else:
        fc = f"[0:a]asplit[v][v2];{duck};[v][cd]amix=inputs=2:normalize=0[o]"
    ff(*ins, "-filter_complex", fc, "-map", "[o]", str(work / "mix.wav"))
    vf = ["-vf", f"ass={captions}"] if captions else []
    ff("-f", "concat", "-safe", "0", "-i", str(work / "list.txt"), "-i", str(work / "mix.wav"), *vf, "-af", f"loudnorm=I={lufs}:TP=-1.5:LRA=11",
       "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path))
    total = float(timing["total"])
    return {"out": str(out_path), "pieces": len(pieces), "cuts_per_min": round(len(pieces) / total * 60, 1), "seconds": round(probe_duration(out_path), 2),
            "held_last_frame_s": held}


# ---------- motion ----------

def motion(path: str | Path, fps: float = 8.0, size: tuple[int, int] = (144, 256), level: int = 20) -> dict:
    """Camera-removed motion: align each frame to the previous one with a similarity transform (RANSAC on tracked corners),
    then mean absolute difference and the share of pixels that change by more than `level`. Needs opencv."""
    import cv2
    import numpy as np

    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    md, pc = [], []
    for a, b in zip(F[:-1], F[1:]):
        pts = cv2.goodFeaturesToTrack(a, 200, 0.01, 5)
        if pts is None:
            continue
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
        ok = st.ravel() == 1
        if ok.sum() <= 6:
            continue
        M, _ = cv2.estimateAffinePartial2D(q[ok], pts[ok])
        if M is None:
            continue
        d = np.abs(cv2.warpAffine(b, M, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(int) - a.astype(int))
        md.append(d.mean())
        pc.append((d > level).mean() * 100)
    return {"video": str(path), "frames": int(len(F)), "meanabs": round(float(np.mean(md)), 2) if md else None,
            "pct_px_over": round(float(np.mean(pc)), 2) if pc else None, "level": level}
