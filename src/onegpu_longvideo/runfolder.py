"""Flow step 12 helper: build `flow_run.json` for a run folder from the files already there (CPU only).

It fills the facts a program can know: timings, file sizes and codecs from ffprobe, WER file names, the stage-1 result, the voice block.
It never sets a human gate. `contact_sheet_reviewed`, `listening_approved`, `flagged_reviewed` and `lip_sync_ok` stay False until a person edits them.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def probe(path: str | Path) -> dict:
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found")
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), {})
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), {})
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    r = {"width": v.get("width"), "height": v.get("height"), "vcodec": v.get("codec_name"), "acodec": a.get("codec_name"),
         "fps": round(float(num) / float(den or 1), 3) if float(den or 1) else None}
    if v.get("nb_frames", "").isdigit():
        r["frames"] = int(v["nb_frames"])
    if a.get("bit_rate", "").isdigit():
        r["audio_kbps"] = round(int(a["bit_rate"]) / 1000)
    return r


def _sum_stage(timings: Path, names: tuple[str, ...]) -> float | None:
    if not timings.exists():
        return None
    t = [json.loads(x) for x in timings.read_text().splitlines() if x.strip()]
    s = [r["seconds"] for r in t if r.get("ok", True) and any(n in r.get("stage", "") for n in names)]
    return round(sum(s), 2) if s else None


def build(run_dir: str | Path, raw: str | None = None, final: str | None = None, crf: int = 18, seconds: float | None = None, film: bool = False) -> dict:
    d = Path(run_dir)
    m: dict = {"film": film} if film else {}
    if seconds:
        m["seconds"] = seconds
    m["render_s"] = _sum_stage(d / "timings.jsonl", ("render", "generate"))
    m["upscale_s"] = _sum_stage(d / "timings.jsonl", ("upscale",))
    for key, fn in (("wer_raw", "wer_raw.json"), ("wer_final", "wer_final.json"), ("plan", "plan.json"), ("edit_qa", "edit_qa.json")):
        if (d / fn).exists():
            m[key] = fn
    if raw:
        m["raw"] = {k: v for k, v in probe(raw).items() if k in ("width", "height", "frames")}
    if final:
        f = probe(final)
        m["final"] = {"width": f["width"], "height": f["height"], "vcodec": f["vcodec"], "crf": crf, "acodec": f["acodec"], "audio_kbps": f.get("audio_kbps")}
    eq = json.loads((d / "edit_qa.json").read_text()) if (d / "edit_qa.json").exists() else {}
    m["grade"] = bool(eq.get("gates_pass")) if eq else False
    s1 = json.loads((d / "stage1.json").read_text()) if (d / "stage1.json").exists() else {}
    m["qa"] = {"stage1_pass": s1.get("stage1_pass") is True, "flagged_reviewed": False, "speaker_match": None,
               "lip_sync_ok": False, "contact_sheet_reviewed": False}
    m["edit"] = {"repeats_cut": False}
    v = json.loads((d / "voice.json").read_text()) if (d / "voice.json").exists() else None
    m["voice"] = {"used": True, "len_diff": v.get("len_diff"), "wer_guard": v.get("wer_guard"), "listening_approved": False} if v else {"used": False}
    return m


def write(run_dir: str | Path, **kw) -> Path:
    p = Path(run_dir) / "flow_run.json"
    if p.exists():
        raise FileExistsError(f"{p} exists; edit it by hand (it may hold human approvals)")
    p.write_text(json.dumps(build(run_dir, **kw), indent=1))
    return p
