"""QA stage 1 as one command: per-frame features in, flags and stage-2 windows out (flow step 7, CPU only).

Two parts:
- `extract_cheap(video)`: OpenCV only. Per-frame mean luma and frame-to-frame difference (feeds the seam and light-step detectors).
- `run(features, fps)`: the detectors from `detectors.py` on whatever series you have. Optional series: `cos_to_ref` (face embedding
  similarity to the reference, from your own face model), `pose_desc` (n x d pose descriptor), `mouth_open` with `audio_rms`
  (AV offset, report only). `extract_with_embedder` builds `cos_to_ref` from an embedding function you pass in.
No face or pose model ships here (see docs/LIMITATIONS.md, licences). Missing series are listed under `skipped`, never faked.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import detectors as D


def _frames(video: str):
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield fps, f
    finally:
        cap.release()


def extract_cheap(video: str) -> dict:
    import cv2

    luma, diff, prev, fps = [], [], None, 24.0
    for fps, f in _frames(video):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        luma.append(float(g.mean()))
        diff.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    return {"fps": fps, "luma": luma, "frame_diff": diff}


def extract_with_embedder(video: str, embed, ref_embedding, every: int = 1) -> list[float]:
    """Cosine similarity to `ref_embedding` per frame. `embed(frame_bgr) -> vector or None` is your face model.
    Frames with no face repeat the previous value (or 0 before the first face)."""
    ref = np.asarray(ref_embedding, float)
    ref = ref / (np.linalg.norm(ref) + 1e-12)
    out, last = [], 0.0
    for i, (_, f) in enumerate(_frames(video)):
        if i % every == 0:
            e = embed(f)
            if e is not None:
                e = np.asarray(e, float)
                last = float(np.dot(e / (np.linalg.norm(e) + 1e-12), ref))
        out.append(last)
    return out


def run(features: dict, fps: float | None = None) -> dict:
    fps = float(fps or features.get("fps") or 24.0)
    flags: list[dict] = []
    skipped: list[str] = []
    if features.get("frame_diff"):
        for f in D.seam_flags(features["frame_diff"], fps):
            flags.append({"kind": "seam", **f})
    else:
        skipped.append("seam (frame_diff)")
    if features.get("luma"):
        step = D.stepdet(features["luma"], k=int(max(4, fps // 2)))
        for a, b in D.runs(step > float(features.get("luma_step", 6.0)), gap=int(fps // 4)):
            flags.append({"kind": "light_step", "t_start": round(a / fps, 2), "t_end": round(b / fps, 2), "size": round(float(step[a:b + 1].max()), 2)})
    else:
        skipped.append("light step (luma)")
    if features.get("cos_to_ref"):
        for f in D.identity_flags(features["cos_to_ref"], fps):
            flags.append({"kind": "identity", **f})
    else:
        skipped.append("identity (cos_to_ref)")
    if features.get("pose_desc"):
        for f in D.gesture_repeats(np.asarray(features["pose_desc"], float), fps):
            flags.append({"kind": "gesture_repeat", **f})
    else:
        skipped.append("gesture repeat (pose_desc)")
    av = None
    if features.get("mouth_open") and features.get("audio_rms"):
        lag, c = D.av_offset_ms(features["mouth_open"], features["audio_rms"], fps)
        av = {"offset_ms": round(float(lag), 1), "corr": round(float(c), 3), "note": "report only (failed calibration, docs/QA.md)"}
    else:
        skipped.append("AV offset (mouth_open + audio_rms)")
    n = len(features.get("frame_diff") or features.get("luma") or features.get("cos_to_ref") or [])
    return {"fps": fps, "frames": n, "flags": flags, "windows": D.merge_windows(flags) if flags else [],
            "av_offset": av, "skipped": skipped, "stage1_pass": not flags}


def run_video(video: str, features_json: str | None = None) -> dict:
    feats = extract_cheap(video)
    if features_json:
        feats.update(json.loads(Path(features_json).read_text()))
    return run(feats)
