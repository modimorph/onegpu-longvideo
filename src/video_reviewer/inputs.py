"""Stage-2 inputs: per window a low-fps low-res MP4 (true video input), a timestamped frame grid (any image VLM) and a motion grid
(flow-warp residual heatmaps); plus a sparse sweep (first and last frame of every shot) as timestamped grids."""
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .media import frames


def tile_dims(cfg, src_wh, short):
    W0, H0 = src_wh
    if H0 >= W0:
        return short, int(round(short * H0 / W0 / cfg.px_per_token)) * cfg.px_per_token
    return int(round(short * W0 / H0 / cfg.px_per_token)) * cfg.px_per_token, short


def toks(cfg, wpx, hpx):
    return math.ceil(wpx / cfg.px_per_token) * math.ceil(hpx / cfg.px_per_token)


def grid(imgs, labels, cols, path, q=85):
    th_, tw_ = imgs[0].shape[:2]
    rows = int(math.ceil(len(imgs) / cols))
    canvas = np.full((rows * th_, cols * tw_, 3), 16, np.uint8)
    for k, (im, lab) in enumerate(zip(imgs, labels)):
        r, c = divmod(k, cols)
        y, x = r * th_, c * tw_
        canvas[y:y + th_, x:x + tw_] = im
        fs = max(0.45, tw_ / 400)
        cv2.rectangle(canvas, (x, y), (x + int(tw_ * 0.62), y + int(26 * fs / 0.45 * 0.9)), (0, 0, 0), -1)
        cv2.putText(canvas, lab, (x + 4, y + int(19 * fs / 0.45 * 0.9)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return canvas.shape[1], canvas.shape[0]


def write_inputs(video, s1, cfg, out):
    """Write window and sweep files under `out`; fill each window dict with id, files and token estimates. Returns the sweep dict."""
    video, out = Path(video), Path(out)
    W0, H0 = s1.src[0], s1.src[1]
    tw, thh = tile_dims(cfg, (W0, H0), cfg.tile)
    wdir = out / "windows"
    wdir.mkdir(parents=True, exist_ok=True)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    for k, wd in enumerate(s1.windows, 1):
        stem = f"w{k:02d}_{wd['start']:06.2f}-{wd['end']:06.2f}"
        dur = wd["end"] - wd["start"]
        fr = frames(video, cfg.dense_fps, tw, thh, ss=wd["start"], t=dur)
        if len(fr) == 0:
            continue
        labs = [f"{wd['start'] + j / cfg.dense_fps:5.2f}s" for j in range(len(fr))]
        cols = 5 if len(fr) > 16 else 4
        gw, gh = grid(list(fr), labs, cols, wdir / f"{stem}_grid.jpg")
        gg = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in fr]
        heat = []
        mx, my = np.meshgrid(np.arange(tw, dtype=np.float32), np.arange(thh, dtype=np.float32))
        for j in range(1, len(gg)):
            fl = dis.calc(gg[j - 1], gg[j], None)
            pred = cv2.remap(gg[j], mx + fl[..., 0], my + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            r = np.clip(cv2.absdiff(gg[j - 1], pred).astype(np.float32) * 4, 0, 255).astype(np.uint8)
            hm = cv2.cvtColor(cv2.applyColorMap(r, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            heat.append(cv2.resize(hm, (tw // 2, thh // 2), interpolation=cv2.INTER_AREA))
        hlabs = [f"{wd['start'] + (j + 0.5) / cfg.dense_fps:5.2f}s" for j in range(len(heat))]
        mw, mh = grid(heat, hlabs, cols, wdir / f"{stem}_motion.jpg", 80) if heat else (0, 0)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{wd['start']:.3f}", "-i", str(video), "-t", f"{dur:.3f}",
                        "-vf", f"fps={cfg.dense_fps},scale={tw}:{thh}:flags=area", "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                        str(wdir / f"{stem}.mp4")], check=True)
        n = len(fr)
        wd.update({"id": stem, "frames": n, "tile": [tw, thh], "shots": sorted({s1.shot_of(wd["start"] + j / cfg.dense_fps) for j in range(n)}),
                   "files": {"mp4": f"windows/{stem}.mp4", "grid": f"windows/{stem}_grid.jpg", "motion": f"windows/{stem}_motion.jpg"},
                   "tokens_est": {"video_temporal_merge2": math.ceil(n / 2) * toks(cfg, tw, thh), "frames_as_images": n * toks(cfg, tw, thh),
                                  "grid": toks(cfg, gw, gh), "motion_grid": toks(cfg, mw, mh) if heat else 0}})
    s1.windows = [w for w in s1.windows if "id" in w]
    return _sweep(video, s1, cfg, out, (W0, H0))


def _sweep(video, s1, cfg, out, src_wh):
    sw, sh = tile_dims(cfg, src_wh, cfg.sweep_tile)
    ts = []
    for s in s1.shots:
        a, b = s["start"], s["end"]
        ts += [min(b, a + 0.1), max(a, b - 0.1)]
        k = int((b - a) // cfg.sweep_every)
        ts += [a + (b - a) * (j + 1) / (k + 1) for j in range(k)]
    ts = sorted({round(t, 2) for t in ts if 0 <= t < s1.duration - 0.03})
    imgs = []
    for t in ts:
        o = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale={sw}:{sh}:flags=area",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        if len(o) == sw * sh * 3:
            imgs.append((t, np.frombuffer(o, np.uint8).reshape(sh, sw, 3)))
    sdir = Path(out) / "sweep"
    sdir.mkdir(parents=True, exist_ok=True)
    files, tok, per = [], 0, 24
    for g in range(0, len(imgs), per):
        chunk = imgs[g:g + per]
        p = sdir / f"sweep{g // per + 1:02d}.jpg"
        gw, gh = grid([im for _, im in chunk], [f"{t:5.2f}s S{s1.shot_of(t)}" for t, _ in chunk], 6, p)
        files.append(f"sweep/{p.name}")
        tok += toks(cfg, gw, gh)
    return {"frames": len(imgs), "tile": [sw, sh], "files": files, "tokens_est": tok}
