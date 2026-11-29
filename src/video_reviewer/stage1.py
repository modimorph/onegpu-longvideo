"""Stage 1 (CPU, no model): per-frame-pair signals, shots, deterministic checks, flagged windows.

Measured limit (see docs/VIDEO-REVIEWER.md): in a fast-cut style the motion statistics say "a lot happens here",
not "an error happens here". So stage 1 is used as a shot splitter, a caption masker, a review ranker and a
deterministic checker (cuts, freezes, flicker, replays). It does not decide where the VLM looks when cover='all'.
"""
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .media import even, frames, local_dev, probe, rz, spike


@dataclass
class Stage1:
    video: str
    duration: float
    src: tuple
    size: tuple
    n_frames: int
    cpu_s: float
    mask_band: object
    cuts: list
    shots: list
    freezes: list
    replays: list
    face_rate: object
    face_blips: list
    bins: list
    flagged_bins: list
    windows: list                # chosen windows (dicts: start, end, score, why, kind)
    dropped: list
    seconds_watched: float
    calib: object
    signals: dict = field(repr=False, default_factory=dict)

    def shot_of(self, t):
        for s in self.shots:
            if s["start"] <= t < s["end"]:
                return s["shot"]
        return self.shots[-1]["shot"]

    def summary(self):
        d = self.duration
        return {
            "video": Path(self.video).name, "duration_s": round(d, 2), "src": list(self.src),
            "stage1": {"fps": self._fps, "size": list(self.size), "mask_band": self.mask_band, "frames": self.n_frames, "cpu_s": round(self.cpu_s, 1),
                       "cuts": self.cuts, "shots": len(self.shots),
                       "freezes": [[round(a, 2), round(b, 2)] for a, b in self.freezes],
                       "replays": [{"t": a, "matches_t": b} for a, b in self.replays],
                       "face_detect_rate": self.face_rate, "face_blips": self.face_blips,
                       "flagged_bins": [{"t": b["t0"], "score": round(b["score"], 1), "why": {k: v[1] for k, v in b["why"].items()}}
                                        for b in self.flagged_bins]},
            "windows": [{"start": w["start"], "end": w["end"], "score": w["score"], "kind": w["kind"], "why": w["why"]} for w in self.windows],
        }


def _caption_band(G, dis, gx, gy, h, N, mode):
    """Burned-in captions swap every ~1 s and fake flicker / pop-in. auto = rows whose flow-warp residual is far above
    the frame's typical row (text edges change, motion cannot explain them), in one band < 25% of the height."""
    if mode == "none":
        return None
    if mode != "auto":
        y0, y1 = [float(v) for v in mode.split(",")]
        return (y0, y1)
    prof = np.zeros(h)
    cnt = 0
    for i in range(1, N, max(1, N // 150)):
        fl = dis.calc(G[i - 1], G[i], None)
        pr = cv2.remap(G[i], gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        prof += cv2.absdiff(G[i - 1], pr).mean(1)
        cnt += 1
    prof = np.convolve(prof / max(cnt, 1), np.ones(5) / 5, mode="same")
    hot = prof > 1.8 * np.median(prof)
    if not hot.any():
        return None
    ys = np.where(hot)[0]
    best, cur = (0, 0), [ys[0], ys[0]]
    for y in ys[1:]:
        cur = [cur[0], y] if y - cur[1] <= 3 else [y, y]
        if cur[1] - cur[0] > best[1] - best[0]:
            best = tuple(cur)
    if 0.03 * h < best[1] - best[0] < 0.25 * h:
        return (round(best[0] / h - 0.02, 3), round(best[1] / h + 0.02, 3))
    return None


def analyze(video, cfg: Config = None) -> Stage1:
    cfg = cfg or Config()
    t0 = time.time()
    video = Path(video).resolve()
    W0, H0, FPS0, DUR = probe(video)
    w, h = cfg.width, even(cfg.width * H0 / W0)
    F = frames(video, cfg.fps, w, h)
    N = len(F)
    if N < 8:
        raise ValueError(f"video too short for analysis ({N} frames at {cfg.fps:g} fps)")
    dt = 1.0 / cfg.fps
    G = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def hsv_hist(f):
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        hh = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
        return cv2.normalize(hh, hh).flatten()

    HI = [hsv_hist(f) for f in F]
    band = _caption_band(G, dis, gx, gy, h, N, cfg.mask)
    keep = np.ones(h, bool)
    if band:
        keep[int(band[0] * h):int(math.ceil(band[1] * h))] = False
    mad_, hist_, flow_m, flow_p95, resid, luma, ssim_ = [], [], [], [], [], [], []
    try:
        from skimage.metrics import structural_similarity as SSIM
    except Exception:
        SSIM = None
    for i in range(1, N):
        a, b = G[i - 1], G[i]
        mad_.append(float(np.mean(cv2.absdiff(a, b)[keep])))
        hist_.append(float(cv2.compareHist(HI[i - 1], HI[i], cv2.HISTCMP_BHATTACHARYYA)))
        fl = dis.calc(a, b, None)                       # flow a -> b
        mag = np.hypot(fl[..., 0], fl[..., 1])
        flow_m.append(float(mag[keep].mean()))
        flow_p95.append(float(np.percentile(mag[keep], 95)))
        # backward warp: sample b at (x + flow) to predict a; residual = change the motion cannot explain
        pred = cv2.remap(b, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        resid.append(float(np.mean(cv2.absdiff(a, pred)[keep])))
        luma.append(float(b[keep].mean()) - float(a[keep].mean()))
        ssim_.append(float(SSIM(a, b)) if SSIM else float("nan"))
    t_pair = (np.arange(1, N) - 0.5) * dt                # time of each pair (between frames)

    # cuts: Bhattacharyya histogram distance spike + frame-difference spike, min shot 0.3 s
    hz, mz = rz(hist_), rz(mad_)
    cand = [i for i in range(len(hist_)) if (hist_[i] > 0.35 and hz[i] > 6) or (hist_[i] > 0.2 and hz[i] > 8 and mz[i] > 6)]
    cuts_i = []
    for i in cand:
        if cuts_i and (i - cuts_i[-1]) * dt < 0.3:
            if hist_[i] > hist_[cuts_i[-1]]:
                cuts_i[-1] = i
            continue
        cuts_i.append(i)
    cuts_t = [round(float(t_pair[i]), 2) for i in cuts_i]
    near_cut = np.zeros(len(t_pair), bool)
    for i in cuts_i:
        near_cut[max(0, i - 1):i + 2] = True
    bounds = [0.0] + cuts_t + [DUR]
    shots = [{"shot": k + 1, "start": round(bounds[k], 2), "end": round(bounds[k + 1], 2)} for k in range(len(bounds) - 1)]

    def shot_of(t):
        for s in shots:
            if s["start"] <= t < s["end"]:
                return s["shot"]
        return shots[-1]["shot"]

    # cut type: same scene (continuity matters) vs scene change, from the histogram distance 0.5 s either side
    cut_info = []
    for i in cuts_i:
        a, b = max(0, i - int(0.5 * cfg.fps)), min(N - 1, i + 1 + int(0.5 * cfg.fps))
        d = float(cv2.compareHist(HI[a], HI[b], cv2.HISTCMP_BHATTACHARYYA))
        cut_info.append({"t": round(float(t_pair[i]), 2), "hist_dist": round(d, 3), "type": "same-scene" if d < 0.45 else "scene-change"})

    # within-shot event scores (pairs touching a cut are masked)
    inside = ~near_cut

    def masked(z):
        z = np.array(z, float)
        z[~inside] = 0
        return z

    # each signal needs a robust z AND an absolute size (gray levels 0-255, flow px at --width), so quiet videos with a tiny MAD do not flag noise
    px = cfg.width / 160.0
    sig = {
        "unexplained_change": masked(np.minimum(rz(resid), spike(resid) + 2) * (local_dev(resid) > 2.0)),   # morph / pop-in / melt
        "flicker": masked(np.abs(spike(luma)) * (np.abs(luma) > 2.0)),                                       # brightness jump
        "motion_jerk": masked(spike(flow_p95) * (local_dev(flow_p95) > 2.0 * px)),                           # sudden motion change
        "diff_spike": masked(spike(mad_) * (local_dev(mad_) > 3.0) * (np.array(flow_m) < np.median(flow_m) * 1.5)),  # change without motion
    }
    lowflow = np.array(flow_m) < np.median(flow_m) * 1.5
    raw = {"unexplained_change": local_dev(resid), "flicker": np.abs(luma), "motion_jerk": local_dev(flow_p95) / px, "diff_spike": local_dev(mad_) * lowflow}
    calib = None
    if cfg.ref_signals:
        pool = {k: [] for k in raw}
        for f in cfg.ref_signals:
            r = np.load(f)
            ins = r["inside"].astype(bool)
            for k in raw:
                pool[k].append(np.asarray(r["raw_" + k])[ins])
        calib = {k: float(np.percentile(np.concatenate(v), cfg.ref_q)) for k, v in pool.items()}
        sig = {k: masked(np.asarray(raw[k]) / (calib[k] + 1e-6) * cfg.z) for k in raw}

    # freezes: frame difference near 0 for >= 0.75 s inside a shot
    freezes, run = [], []
    for i, v in enumerate(mad_):
        if v < 0.25 and inside[i]:
            run.append(i)
        else:
            if len(run) * dt >= 0.75:
                freezes.append((float(t_pair[run[0]]), float(t_pair[run[-1]])))
            run = []
    if len(run) * dt >= 0.75:
        freezes.append((float(t_pair[run[0]]), float(t_pair[run[-1]])))

    # replays: a 1-s run of near-identical thumbnails that already appeared >= 3 s earlier (generator loops)
    th = np.stack([cv2.resize(g, (16, 28) if h > w else (28, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for g in G])
    th = th - th.mean(1, keepdims=True)
    th /= (np.linalg.norm(th, axis=1, keepdims=True) + 1e-6)
    step = max(1, int(cfg.fps / 4))
    idx = np.arange(0, N, step)
    S = th[idx] @ th[idx].T
    replays = []
    L = 4  # 4 samples at 4/s = 1 s
    for i in range(L, len(idx)):
        for j in range(0, i - L):
            if (idx[i] - idx[j]) * dt < 3.0:
                break
            if all(S[i - k, j - k] > 0.985 for k in range(L)) and np.std(th[idx[i - L:i]]) > 0:
                moving = np.mean(mad_[max(0, idx[i - L]):idx[i]]) > 1.0     # a static shot repeating is not a replay
                if moving:
                    replays.append((round(float(idx[i - L] * dt), 2), round(float(idx[j - L] * dt), 2)))
                break
    replays = [r for k, r in enumerate(replays) if k == 0 or r[0] - replays[k - 1][0] > 1.0]

    # optional face-count blips inside a shot (Haar, frontal; weak on stylised faces: logged as a rate)
    face_events, face_rate = [], None
    if cfg.faces:
        cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        fw = 360
        fh = even(fw * H0 / W0)
        FF = frames(video, 3, fw, fh)
        counts = [len(cas.detectMultiScale(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 1.15, 5, minSize=(28, 28))) for f in FF]
        face_rate = round(float(np.mean(np.array(counts) > 0)), 3)
        for k in range(2, len(counts)):
            t = k / 3.0
            if counts[k] != counts[k - 1] and counts[k] == counts[k - 2] and shot_of(t) == shot_of((k - 2) / 3.0):
                face_events.append(round((k - 1) / 3.0, 2))

    # 1-s bins -> flagged windows
    nb = int(math.ceil(DUR))
    bins = [{"t0": b, "score": 0.0, "why": {}} for b in range(nb)]
    for name, z in sig.items():
        for i, v in enumerate(z):
            b = min(nb - 1, int(t_pair[i]))
            if v >= cfg.z and v > bins[b]["why"].get(name, (0, 0))[0]:
                bins[b]["why"][name] = (round(float(v), 1), round(float(t_pair[i]), 2))
    for a, b_ in freezes:
        for b in range(int(a), min(nb, int(b_) + 1)):
            bins[b]["why"]["freeze"] = (cfg.z + 2, round(a, 2))
    for t, _src in replays:
        bins[min(nb - 1, int(t))]["why"]["replay"] = (cfg.z + 3, t)
    for t in face_events:
        bins[min(nb - 1, int(t))]["why"]["face_count_blip"] = (cfg.z, t)
    for bn in bins:
        bn["score"] = max([v[0] for v in bn["why"].values()], default=0.0)
    flag_b = [bn for bn in bins if bn["score"] >= cfg.z]

    chosen, used, dropped = _choose(cfg, flag_b, bins, cut_info, shots, DUR)
    s1 = Stage1(video=str(video), duration=DUR, src=(W0, H0, round(FPS0, 3)), size=(w, h), n_frames=N, cpu_s=time.time() - t0, mask_band=band,
                cuts=cut_info, shots=shots, freezes=freezes, replays=replays, face_rate=face_rate, face_blips=face_events, bins=bins,
                flagged_bins=flag_b, windows=chosen, dropped=dropped, seconds_watched=used, calib=calib,
                signals={"t": t_pair, "mad": mad_, "hist": hist_, "flow_mean": flow_m, "flow_p95": flow_p95, "resid": resid, "luma": luma,
                         "ssim": ssim_, "inside": inside, **{"raw_" + k: np.asarray(v) for k, v in raw.items()}})
    s1._fps = cfg.fps
    return s1


def _merge_why(bins, lo, hi):
    why = {}
    for bn in bins:
        if lo <= bn["t0"] < hi:
            for n_, v in bn["why"].items():
                if v[0] > why.get(n_, (0,))[0]:
                    why[n_] = v
    return why


def _choose(cfg, flag_b, bins, cut_info, shots, DUR):
    wins = []
    for bn in flag_b:                                     # merge flagged bins that are <= 1 s apart
        if wins and bn["t0"] - wins[-1]["end"] <= 1.0:
            wins[-1]["end"] = bn["t0"] + 1
            wins[-1]["bins"].append(bn)
        else:
            wins.append({"start": bn["t0"], "end": bn["t0"] + 1, "bins": [bn]})
    final = []
    for wd in wins:                                       # pad to win_min, split above win_max
        s, e = wd["start"], wd["end"]
        if e - s < cfg.win_min:
            c = (s + e) / 2
            s, e = max(0.0, c - cfg.win_min / 2), min(DUR, c + cfg.win_min / 2)
        k = max(1, int(math.ceil((e - s) / cfg.win_max)))
        for j in range(k):
            ss, ee = s + (e - s) * j / k, s + (e - s) * (j + 1) / k
            why = _merge_why([bn for bn in wd["bins"]], ss - 1 + 1e-9, ee)
            final.append({"start": round(ss, 2), "end": round(ee, 2), "score": max([v[0] for v in why.values()], default=0),
                          "why": {n_: {"z": v[0], "t": v[1]} for n_, v in why.items()}, "kind": "flagged"})
    for c in cut_info:                                    # same-scene cuts get a hand-over window
        if c["type"] == "same-scene":
            final.append({"start": round(max(0, c["t"] - 1.5), 2), "end": round(min(DUR, c["t"] + 1.5), 2), "score": cfg.z + 0.5,
                          "why": {"same_scene_cut": {"z": None, "t": c["t"]}}, "kind": "handover"})
    final.sort(key=lambda x: -x["score"])
    chosen, used = [], 0.0
    for wd in final:                                      # dense budget, best first, no overlap
        if any(not (wd["end"] <= c["start"] or wd["start"] >= c["end"]) for c in chosen):
            continue
        if used + (wd["end"] - wd["start"]) > cfg.budget * DUR:
            continue
        chosen.append(wd)
        used += wd["end"] - wd["start"]
    if cfg.cover == "all":
        # shot-aligned windows: pack whole consecutive shots up to win_max (so cuts sit INSIDE a window and the VLM sees the
        # hand-over); split longer shots. Score = strongest stage-1 flag inside (review order, not a filter).
        pieces = []
        for sh_ in shots:
            k = max(1, int(math.ceil((sh_["end"] - sh_["start"]) / cfg.win_max)))
            pieces += [(sh_["start"] + (sh_["end"] - sh_["start"]) * j / k, sh_["start"] + (sh_["end"] - sh_["start"]) * (j + 1) / k) for j in range(k)]
        packed, cur = [], None
        for a_, b_ in pieces:
            if cur and b_ - cur[0] <= cfg.win_max:
                cur[1] = b_
            else:
                if cur:
                    packed.append(cur)
                cur = [a_, b_]
        packed.append(cur)
        chosen = []
        for a_, b_ in packed:
            why = _merge_why(bins, a_ - 0.5, b_ - 0.5)
            chosen.append({"start": round(a_, 2), "end": round(b_, 2), "score": max([v[0] for v in why.values()], default=0),
                           "why": {n_: {"z": v[0], "t": v[1]} for n_, v in why.items()}, "kind": "cover"})
        used = DUR
        dropped = []
    else:
        dropped = [{"start": d["start"], "end": d["end"], "score": d["score"], "kind": d["kind"]} for d in final if d not in chosen]
    chosen.sort(key=lambda x: x["start"])
    return chosen, used, dropped
