"""olv-review VIDEO [options]   (or: python -m video_reviewer VIDEO)"""
import argparse
import json
import sys
from pathlib import Path

from . import report
from .config import Config
from .inputs import write_inputs
from .stage1 import analyze


def build_parser():
    c = Config()
    ap = argparse.ArgumentParser(prog="olv-review", description="Motion-aware multi-frame review of a generated video. CPU stage 1 always runs; "
                                 "VLM stages run when a server URL is given (--url or OLV_REVIEW_URL).")
    ap.add_argument("video")
    ap.add_argument("--out", help="output folder (default: ./video_review/<video name>)")
    ap.add_argument("--stage1-only", action="store_true", help="signals, shots and deterministic checks only; no window files")
    ap.add_argument("--no-inputs", action="store_true", help="skip writing window/sweep files (implies no VLM)")
    g = ap.add_argument_group("stage 1")
    g.add_argument("--fps", type=float, default=c.fps)
    g.add_argument("--width", type=int, default=c.width)
    g.add_argument("--z", type=float, default=c.z)
    g.add_argument("--mask", default=c.mask, help="'auto', 'none' or y0,y1 (shares of height)")
    g.add_argument("--faces", action="store_true")
    g.add_argument("--ref-signals", nargs="*", default=[], help="signals.npz files of reference videos")
    g.add_argument("--ref-q", type=float, default=c.ref_q)
    g = ap.add_argument_group("windows")
    g.add_argument("--cover", choices=["all", "flagged"], default=c.cover)
    g.add_argument("--budget", type=float, default=c.budget)
    g.add_argument("--win-min", type=float, default=c.win_min)
    g.add_argument("--win-max", type=float, default=c.win_max)
    g.add_argument("--dense-fps", type=float, default=c.dense_fps)
    g.add_argument("--tile", type=int, default=c.tile)
    g.add_argument("--sweep-every", type=float, default=c.sweep_every)
    g.add_argument("--px-per-token", type=int, default=c.px_per_token)
    g = ap.add_argument_group("VLM (any OpenAI-compatible server)")
    g.add_argument("--url", default=c.url, help="server base URL, e.g. http://localhost:8080 [env OLV_REVIEW_URL]")
    g.add_argument("--model", default=c.model, help="dense (small) model name [env OLV_REVIEW_MODEL]")
    g.add_argument("--confirm-url", default=c.confirm_url, help="big-model server, default = --url [env OLV_REVIEW_CONFIRM_URL]")
    g.add_argument("--confirm-model", default=c.confirm_model, help="big model for the confirm pass; empty = no confirm [env OLV_REVIEW_CONFIRM_MODEL]")
    g.add_argument("--mode", choices=["auto", "video", "grid"], default=c.mode, help="auto = try video, fall back to grids on the first error")
    g.add_argument("--audit-share", type=float, default=c.audit_share)
    g.add_argument("--hints", action="store_true", help="tell the VLM what stage 1 measured (risk: anchoring)")
    g.add_argument("--timeout", type=float, default=c.timeout)
    g.add_argument("--seed", type=int, default=c.seed)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = Config(fps=a.fps, width=a.width, z=a.z, mask=a.mask, faces=a.faces, ref_signals=a.ref_signals, ref_q=a.ref_q, cover=a.cover, budget=a.budget,
                 win_min=a.win_min, win_max=a.win_max, dense_fps=a.dense_fps, tile=a.tile, sweep_every=a.sweep_every, px_per_token=a.px_per_token,
                 url=a.url, model=a.model, confirm_url=a.confirm_url, confirm_model=a.confirm_model, mode=a.mode, audit_share=a.audit_share,
                 hints=a.hints, timeout=a.timeout, seed=a.seed)
    video = Path(a.video)
    out = Path(a.out) if a.out else Path("video_review") / video.stem
    out.mkdir(parents=True, exist_ok=True)
    s1 = analyze(video, cfg)
    import numpy as np
    np.savez_compressed(out / "signals.npz", **{k: np.asarray(v) for k, v in s1.signals.items()})
    print(f"{video.name}: {s1.duration:.1f} s, stage 1 {s1.n_frames} frames at {cfg.fps:g} fps, CPU {s1.cpu_s:.1f} s, caption mask {s1.mask_band}, "
          f"shots {len(s1.shots)}, freezes {len(s1.freezes)}, replays {len(s1.replays)}, flagged bins {len(s1.flagged_bins)}")
    if a.stage1_only or a.no_inputs:
        sweep = {"frames": 0, "files": [], "tokens_est": 0}
        rep = report.build(s1, sweep)
        (out / "stage1.json").write_text(json.dumps(s1.summary(), indent=1))
        report.write(out, rep)
        print(f"out: {out}")
        return 0
    sweep = write_inputs(video, s1, cfg, out)
    tokens = {"video_mode": sum(w["tokens_est"]["video_temporal_merge2"] for w in s1.windows) + sweep["tokens_est"],
              "grid_mode": sum(w["tokens_est"]["grid"] for w in s1.windows) + sweep["tokens_est"],
              "calls": len(s1.windows) + len(sweep["files"])}
    man = {**s1.summary(), "windows": s1.windows, "dropped_for_budget": s1.dropped, "sweep": sweep, "tokens_est_total": tokens}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    vlm = None
    if cfg.url:
        from . import vlm as V
        vlm = V.run(out, s1, sweep, cfg, log=lambda m: print(m, file=sys.stderr))
    rep = report.build(s1, sweep, vlm, tokens)
    report.write(out, rep)
    print(f"windows {len(s1.windows)}, sweep frames {sweep['frames']}, est. tokens video {tokens['video_mode']} / grid {tokens['grid_mode']}, "
          f"calls {tokens['calls']}")
    if vlm:
        print(f"VLM: {vlm['calls']} calls, {vlm['errors']} errors, {len(vlm['findings'])} findings")
    print(f"out: {out}  (report.md, report.json, manifest.json)")
    return 0
