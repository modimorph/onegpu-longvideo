"""ffmpeg / OpenCV helpers shared by the stages."""
import json
import subprocess

import numpy as np


def probe(path):
    """(width, height, fps, duration_s) of the first video stream"""
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    j = json.loads(o.stdout)
    s = j["streams"][0]
    n, d = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(n) / float(d), float(j["format"]["duration"])


def even(x):
    return max(2, int(round(x / 2.0)) * 2)


def frames(path, fps, w, h, ss=None, t=None):
    """decode to an (N, h, w, 3) uint8 RGB array with ffmpeg"""
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", f"{ss:.3f}"] if ss is not None else []) + ["-i", str(path)]
    cmd += (["-t", f"{t:.3f}"] if t is not None else []) + ["-vf", f"fps={fps},scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def rz(x):
    """robust z-score against the whole video (median / MAD)"""
    x = np.asarray(x, float)
    m = np.median(x)
    mad = np.median(np.abs(x - m)) * 1.4826
    return (x - m) / (mad + 1e-6 + 0.02 * abs(m))


def spike(x, k=9):
    """value minus its rolling median, scaled by the global MAD: one-frame events"""
    x = np.asarray(x, float)
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    med = np.array([np.median(xp[i:i + k]) for i in range(len(x))])
    d = x - med
    mad = np.median(np.abs(d)) * 1.4826
    return d / (mad + 1e-6 + 0.02 * abs(np.median(x)))


def local_dev(x, k=9):
    x = np.asarray(x, float)
    xp = np.pad(x, k // 2, mode="edge")
    return x - np.array([np.median(xp[i:i + k]) for i in range(len(x))])
